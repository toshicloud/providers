//! Exercise Grok routing, encrypted replay and cache controls through the public wires.

use super::{Encode, WIRES};
use serde_json::{Value, json};
use toshi_model_wires::types::HttpRequest;
use toshi_model_wires::{openai_chat, openai_responses};

const BASE: &str = "https://api.x.ai/v1";
const MODEL: &str = "xai/grok-4.7";

fn encode(wire: Encode, model: &str, base: &str, settings: Value) -> HttpRequest {
    let request = serde_json::from_value(json!({
        "modelRef":model, "settings":settings,
        "steps":[{"kind":"STEP_KIND_USER","parts":[{"text":"hi"}]}],
    }))
    .unwrap();
    let encoded = wire(&request, base);
    encoded
        .request
        .unwrap_or_else(|| panic!("{:?}", encoded.error))
}

fn get<'a>(http: &'a HttpRequest, name: &str) -> Option<&'a str> {
    http.headers
        .iter()
        .find(|h| h.name.eq_ignore_ascii_case(name))
        .map(|h| h.value.as_str())
}

fn body(http: &HttpRequest) -> Value {
    serde_json::from_slice(&http.body).unwrap()
}

#[test]
fn responses_keeps_compactions_deterministic_and_groups_related_sessions() {
    let send = |session: &str, turn: u64| {
        encode(
            openai_responses::encode,
            MODEL,
            BASE,
            json!({
                "session_id":session, "root_session_id":"root", "turn_idx":turn,
                "prompt_cache_key":format!("{session}-key"), "compaction":true,
                "compaction_at":456, "compactions_remaining":2, "reasoning_effort":"high",
            }),
        )
    };
    let parent = send("parent", 3);
    let child = send("child", 3);
    assert_eq!(child, send("child", 3));
    assert_eq!(child.url, "https://api.x.ai/v1/responses");
    assert_eq!(body(&child)["prompt_cache_key"], "child-key");
    assert_eq!(
        body(&child)["include"],
        json!(["reasoning.encrypted_content"])
    );
    assert_eq!(get(&parent, "x-grok-conv-id"), Some("parent"));
    assert_eq!(get(&child, "x-grok-conv-id"), Some("child"));
    for request in [&parent, &child] {
        assert_eq!(
            get(request, "x-grok-conv-group-id"),
            Some("f06ee470-9f17-566f-acbe-e938112d46d9")
        );
    }
    assert_eq!(get(&child, "x-grok-turn-idx"), Some("3"));
    assert_eq!(
        get(&child, "x-grok-req-id"),
        Some("xai-compact-5a772556-93f8-5ab0-aed1-257c8c260814")
    );
    assert_ne!(
        get(&child, "x-grok-req-id"),
        get(&send("child", 4), "x-grok-req-id")
    );
    assert_ne!(get(&child, "x-grok-req-id"), get(&parent, "x-grok-req-id"));
    assert_eq!(get(&child, "x-compaction-at"), Some("456"));
    assert_eq!(get(&child, "x-compactions-remaining"), Some("2"));
}

#[test]
fn responses_replays_only_same_realm_encrypted_reasoning() {
    let realm = openai_responses::realm(BASE).unwrap();
    let step = json!({"kind":"STEP_KIND_AGENT","parts":[
        {"reasoning":{"realm":realm,"opaque":"+/8=","summary":"kept"}},
        {"reasoning":{"realm":"openai-responses@https://other.invalid","opaque":"AQI="}},
        {"text":"answer"}
    ]});
    let send = |settings: Value| {
        let request = serde_json::from_value(json!({
            "modelRef":"alias/grok-4.7", "settings":settings, "steps":[step],
        }))
        .unwrap();
        body(&openai_responses::encode(&request, BASE).request.unwrap())
    };
    let sent = send(json!({}));
    assert_eq!(sent["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(
        sent["input"][0],
        json!({
            "type":"reasoning","encrypted_content":"-_8=",
            "summary":[{"type":"summary_text","text":"kept"}]
        })
    );
    assert_eq!(sent["input"].as_array().unwrap().len(), 2);
    assert_eq!(
        sent["input"].as_array().unwrap(),
        &openai_responses::encode_assistant_step_items(&step, &json!({}), &realm, false).unwrap()
    );
    let off = send(json!({"preserve_reasoning":false}));
    assert!(off.get("include").is_none());
    assert_eq!(off["input"].as_array().unwrap().len(), 1);
}

#[test]
fn chat_accepts_provider_or_host_and_groups_by_the_inherited_key() {
    for (model, base, session) in [
        ("XaI/grok-4.7", "https://proxy.example/v1", "parent"),
        ("alias/grok-4.7", BASE, "child"),
    ] {
        let http = encode(
            openai_chat::encode,
            model,
            base,
            json!({
                "session_id":session, "prompt_cache_key":"root", "turn_idx":0,
                "disable_prompt_cache_writes":true,
            }),
        );
        assert_eq!(body(&http)["prompt_cache_key"], "root");
        assert_eq!(get(&http, "x-session-id"), Some("root"));
        assert_eq!(get(&http, "x-grok-conv-id"), Some(session));
        assert_eq!(
            get(&http, "x-grok-conv-group-id"),
            Some("f06ee470-9f17-566f-acbe-e938112d46d9")
        );
        assert_eq!(get(&http, "x-grok-turn-idx"), Some("0"));
        assert_eq!(get(&http, "x-grok-req-id"), None);
    }
}

#[test]
fn both_wires_honor_cache_opt_outs_and_skip_injected_values() {
    for wire in [openai_chat::encode as Encode, openai_responses::encode] {
        let http = encode(
            wire,
            MODEL,
            BASE,
            json!({
                "cache_retention":"none", "prompt_cache_key":"key", "x_grok_conv_group_id":"group",
                "x_grok_conv_id":"bad\r\nHost: injected", "x_grok_req_id":"bad\nid", "compaction_at":"bad\rtime"
            }),
        );
        assert!(body(&http).get("prompt_cache_key").is_none());
        assert_no_xai_headers(&http);
        for mut settings in [
            json!({"supports_prompt_cache_key":false}),
            json!({"compatibility":{"prompt_cache_key":false}}),
        ] {
            settings["prompt_cache_key"] = json!("key");
            let http = encode(wire, MODEL, BASE, settings);
            assert!(body(&http).get("prompt_cache_key").is_none());
            assert_eq!(get(&http, "x-grok-conv-id"), Some("key"));
        }
    }
}

fn assert_no_xai_headers(http: &HttpRequest) {
    for header in &http.headers {
        let name = header.name.to_ascii_lowercase();
        assert!(
            !name.starts_with("x-grok-") && !name.starts_with("x-compaction"),
            "{name}"
        );
    }
}

#[test]
fn routing_metadata_does_not_change_other_targets() {
    let settings = json!({"prompt_cache_key":"root","session_id":"id"});
    let extra = json!({
        "prompt_cache_key":"root","session_id":"id","x_grok_conv_id":"conv",
        "x_grok_conv_group_id":"group","turn_idx":1,"compaction":true,
        "compaction_at":"now","compactions_remaining":3
    });
    for (_, wire, model) in WIRES {
        let base = "https://example.com/v1";
        let sent = encode(wire, model, base, extra.clone());
        assert_no_xai_headers(&sent);
        assert_eq!(sent, encode(wire, model, base, settings.clone()));
    }
    for (model, base) in [
        ("openai/gpt-5.4", "https://api.openai.com/v1"),
        ("deepseek/deepseek-chat", "https://api.deepseek.com/v1"),
        ("local/grok-4.7", "http://localhost:8000/v1"),
        ("custom/grok-4.7", "https://evilapi.x.ai/v1"),
        ("custom/grok-4.7", "https://api.x.ai.evil.com/v1"),
        ("custom/grok-4.7", "https://user@api.x.ai/v1"),
    ] {
        let chat = encode(openai_chat::encode, model, base, extra.clone());
        assert_no_xai_headers(&chat);
        assert_eq!(
            body(&chat).get("prompt_cache_key").is_some(),
            model.starts_with("openai/")
        );
        let mut reasoning = extra.clone();
        reasoning["reasoning_effort"] = json!("high");
        let responses = encode(openai_responses::encode, model, base, reasoning);
        assert_no_xai_headers(&responses);
        assert!(body(&responses).get("include").is_none());
        assert_eq!(body(&responses)["prompt_cache_key"], "root");
    }
}
