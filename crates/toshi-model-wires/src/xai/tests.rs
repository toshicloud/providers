//! xAI target recognition, routing key precedence and UUIDv5 vectors.

use super::*;
use serde_json::json;

const BASE: &str = "https://api.x.ai/v1";

#[test]
fn uuid_v5_matches_dns_vectors_across_sha1_block_boundaries() {
    for (name, expected) in [
        (
            "python.org".to_owned(),
            "886313e1-3b8a-5372-9b90-0c9aee199e5d",
        ),
        ("a".repeat(40), "39f39c20-db47-5131-8879-62f8f67f9014"),
        ("a".repeat(64), "efd9d9de-780b-5e83-a3e7-30a408967cf8"),
    ] {
        assert_eq!(uuid_v5(NAMESPACE_DNS, &name), expected);
    }
}

#[test]
fn target_uses_the_provider_or_parsed_host_not_a_substring() {
    assert!(is_xai_target("XaI", "https://proxy.example/v1"));
    for url in [
        BASE,
        "https://API.X.AI:443",
        "http://eu.api.x.ai:8000",
        "https://region.x.ai/v1",
    ] {
        assert!(is_xai_target("alias", url), "{url}");
    }
    for url in [
        "https://evilapi.x.ai",
        "https://api.x.ai.evil.com",
        "https://notx.ai",
        "https://x.ai",
        "https://.x.ai",
        "https://other.invalid/?host=api.x.ai",
        "https://api.x.ai@other.invalid",
        "https://other.invalid@api.x.ai",
        "https://other.invalid\\@api.x.ai",
        "https://api.x.ai:99999",
        "ftp://api.x.ai",
        "api.x.ai",
    ] {
        assert!(!is_xai_target("alias", url), "{url}");
    }
}

fn headers(settings: Value) -> Vec<Header> {
    let mut result = Vec::new();
    append_headers(&mut result, "xai", BASE, &settings);
    result
}

#[test]
fn explicit_headers_take_precedence_and_existing_names_are_not_duplicated() {
    let settings = json!({
        "session_id":"fallback", "root_session_id":"root", "prompt_cache_key":"key",
        "x_grok_conv_id":" explicit ", "x_grok_conv_group_id":"group",
        "x_grok_turn_idx":0, "turn_idx":7, "x_grok_req_id":"req", "compaction":true,
        "x_compaction_at":"now", "compaction_at":8, "x_compactions_remaining":2, "compactions_remaining":3
    });
    let mut result = headers(settings.clone());
    assert_eq!(
        result,
        [
            header("x-grok-conv-id", "explicit"),
            header("x-grok-conv-group-id", "group"),
            header("x-grok-turn-idx", "0"),
            header("x-grok-req-id", "req"),
            header("x-compaction-at", "now"),
            header("x-compactions-remaining", "2"),
        ]
    );
    result[0] = header("X-GROK-Conv-ID", "existing");
    let original = result.clone();
    append_headers(&mut result, "xai", BASE, &settings);
    assert_eq!(result, original);
}

#[test]
fn bad_values_are_skipped_before_trimming_clamping_or_falling_back() {
    assert!(
        headers(json!({
            "x_grok_conv_id":" \t ", "session_id":"s\r", "root_session_id":"\nr",
            "prompt_cache_key":format!("{}\n", "a".repeat(65)), "x_grok_conv_group_id":"x\ry",
            "x_grok_req_id":"id\r\nextra: 1", "x_compaction_at":"\nnow", "compaction_at":-2,
            "turn_idx":-1, "compactions_remaining":0.5
        }))
        .is_empty()
    );
    assert_eq!(
        headers(json!({
            "x_grok_conv_id":"bad\nid", "session_id":"s", "cache_retention":"none",
            "x_grok_conv_group_id":"g", "x_grok_turn_idx":1.5, "turn_idx":3.0,
            "x_grok_req_id":"\n", "request_purpose":"compaction", "compaction_request_id":"abc",
            "x_compaction_at":"\r", "compaction_at":0, "x_compactions_remaining":-1, "compactions_remaining":0
        })),
        [
            header("x-grok-conv-id", "s"),
            header("x-grok-turn-idx", "3"),
            header("x-grok-req-id", "xai-compact-abc"),
            header("x-compaction-at", "0"),
            header("x-compactions-remaining", "0"),
        ]
    );
}

#[test]
fn cache_key_fallback_is_clamped_and_obeys_retention() {
    let mut settings = json!({"prompt_cache_key":"a".repeat(80)});
    assert_eq!(
        headers(settings.clone()),
        [
            header("x-grok-conv-id", &"a".repeat(64)),
            header(
                "x-grok-conv-group-id",
                "efd9d9de-780b-5e83-a3e7-30a408967cf8"
            ),
        ]
    );
    settings["cache_retention"] = json!("none");
    assert!(headers(settings).is_empty());
}
