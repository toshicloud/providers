use serde_json::{Value, json};

use super::super::siwc::{DISALLOWED_PARAMS, sanitize_http_body};
use super::super::*;
use crate::types;

fn encoded(settings: Value) -> (Value, Vec<(String, String)>) {
    crate::test_support::encoded_body_and_headers(
        json!({
            "modelRef": "openai/gpt-5",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": settings,
        }),
        "https://api.openai.com/v1",
        encode,
    )
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

#[test]
fn siwc_preserves_freeform_run_code_through_http_sanitizing() {
    let encoded = crate::test_support::encoded_with(
        json!({
            "modelRef":"openai/gpt-5.4",
            "tools":[{"name":"run_code"}],
            "settings":{"siwc":true,"parallel_tool_calls":true},
        }),
        "https://chatgpt.com/backend-api/codex",
        encode,
    );
    let mut request = crate::test_support::http(&encoded).clone();
    let mut body: Value = serde_json::from_slice(&request.body).unwrap();
    assert_eq!(body["tools"][0]["type"], "custom");
    assert_eq!(body["parallel_tool_calls"], false);
    body["store"] = json!(true);
    request.body = serde_json::to_vec(&body).unwrap();
    sanitize_http_body(&mut request);
    let clean: Value = serde_json::from_slice(&request.body).unwrap();
    assert_eq!(clean["store"], false);
    assert_eq!(clean["tools"], body["tools"]);
    assert_eq!(clean["parallel_tool_calls"], false);
}

#[test]
fn siwc_summary_delivery_survives_http_and_websocket_sanitizing() {
    for (transport, scheme) in [("http", "https"), ("websocket", "wss")] {
        let (mut body, _) = encoded(json!({
            "siwc": true,
            "transport": transport,
            "reasoning_summary": true,
            "reasoning_summary_delivery": "sequential_cutoff"
        }));
        assert_eq!(body["type"] == "response.create", transport == "websocket");
        assert_eq!(body["stream"] == true, transport == "http");
        assert_eq!(
            body["stream_options"]["reasoning_summary_delivery"],
            "sequential_cutoff"
        );
        // A provider overlay adds a sibling and forces a sanitizer rewrite.
        body["stream_options"]["include_obfuscation"] = json!(false);
        body["store"] = json!(true);
        let mut request = types::HttpRequest {
            url: format!("{scheme}://api.openai.com/v1/responses"),
            body: serde_json::to_vec(&body).unwrap(),
            ..Default::default()
        };
        sanitize_http_body(&mut request);
        let clean: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(clean["store"], false);
        assert_eq!(clean["stream_options"], body["stream_options"]);
    }
}

#[test]
fn siwc_default_encode_omits_stream_options() {
    let (body, _) = encoded(json!({"siwc": true}));
    assert!(body.get("stream_options").is_none(), "{body}");
}

#[test]
fn siwc_stream_options_preserve_siblings_when_delivery_is_set_or_omitted() {
    let options = |delivery: Value| {
        let (body, _) = encoded(json!({
            "siwc": true,
            "stream_options": {
                "reasoning_summary_delivery": delivery,
                "include_obfuscation": false
            }
        }));
        body["stream_options"].clone()
    };
    assert_eq!(
        options(json!("sequential_cutoff")),
        json!({"reasoning_summary_delivery":"sequential_cutoff","include_obfuscation":false})
    );
    for delivery in [Value::Null, json!("")] {
        assert_eq!(options(delivery), json!({"include_obfuscation":false}));
    }
}

#[test]
fn siwc_session_id_emits_thread_id_and_client_request_id_headers() {
    let mut expected = crate::test_support::json_header_pairs("text/event-stream");
    expected.push(("session-id".to_string(), "sess-1".to_string()));
    expected.push(("session_id".to_string(), "sess-1".to_string()));
    expected.push(("thread-id".to_string(), "sess-1".to_string()));
    expected.push(("x-client-request-id".to_string(), "sess-1".to_string()));
    for flag in [
        json!({"auth_type": "chatgpt", "session_id": "sess-1"}),
        json!({"plan": "subscription", "session_id": "sess-1"}),
        json!({"siwc": true, "session_id": "sess-1"}),
    ] {
        assert_eq!(encoded(flag).1, expected);
    }
    // A prompt cache key resolves the same id when no session id is set.
    let (_, headers) = encoded(json!({"siwc": true, "prompt_cache_key": "key-1"}));
    assert_eq!(header_value(&headers, "session-id"), Some("key-1"));
    assert_eq!(header_value(&headers, "session_id"), Some("key-1"));
    assert_eq!(header_value(&headers, "thread-id"), Some("key-1"));
    assert_eq!(header_value(&headers, "x-client-request-id"), Some("key-1"));
}

#[test]
fn siwc_without_a_usable_session_id_emits_none_of_the_session_headers() {
    for settings in [
        json!({"siwc": true}),
        json!({"siwc": true, "session_id": "  "}),
        json!({"siwc": true, "session_id": "a\r\nx-evil: 1"}),
        json!({"siwc": true, "session_id": "bad\nid"}),
        json!({"siwc": true, "prompt_cache_key": "bad\nkey"}),
    ] {
        let (_, headers) = encoded(settings.clone());
        assert_eq!(
            header_value(&headers, "session-id"),
            None,
            "{settings} {headers:?}"
        );
        assert_eq!(
            header_value(&headers, "session_id"),
            None,
            "{settings} {headers:?}"
        );
        assert_eq!(
            header_value(&headers, "thread-id"),
            None,
            "{settings} {headers:?}"
        );
        assert_eq!(
            header_value(&headers, "x-client-request-id"),
            None,
            "{settings} {headers:?}"
        );
    }
}

#[test]
fn a_non_siwc_session_id_emits_only_the_session_id_header() {
    for settings in [
        json!({"session_id": "sess-1"}),
        json!({"auth_type": "api_key", "session_id": "sess-1"}),
        json!({"auth_type": "api_key", "prompt_cache_key": "sess-1"}),
    ] {
        let (_, headers) = encoded(settings.clone());
        assert_eq!(
            header_value(&headers, "session-id"),
            Some("sess-1"),
            "{settings}"
        );
        assert_eq!(header_value(&headers, "session_id"), None, "{settings}");
        assert_eq!(header_value(&headers, "thread-id"), None, "{settings}");
        assert_eq!(
            header_value(&headers, "x-client-request-id"),
            None,
            "{settings}"
        );
    }
}

#[test]
fn siwc_websocket_continues_with_only_the_new_input() {
    for (base, transport) in [
        ("https://api.openai.com/v1", Some("websocket")),
        ("wss://api.openai.com/v1", None),
    ] {
        let body = crate::test_support::encoded_body(
            json!({
                "modelRef": "openai/gpt-5",
                "blocks": [{"order": 1, "content": "be brief"}],
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "next"}]}],
                "settings": {
                    "siwc": true, "transport": transport, "store": true,
                    "previous_response_id": "resp_0", "previous_response_input_offset": 1,
                    "comparison_response_id": "resp_c", "temperature": 0.3, "top_p": 0.8,
                    "max_output_tokens": 99, "prompt_cache_retention": "24h",
                    "prompt_cache_ttl": "1h", "prompt_cache_prewarm": true,
                },
            }),
            base,
            encode,
        );
        assert_eq!(body["type"], "response.create");
        assert_eq!(body["store"], false);
        assert_eq!(body["previous_response_id"], "resp_0");
        assert_eq!(body["input"].as_array().unwrap().len(), 1);
        assert_eq!(body["input"][0]["content"][0]["text"], "next");
        assert_eq!(body["prompt_cache_options"], json!({"prewarm": true}));
        for key in DISALLOWED_PARAMS
            .iter()
            .copied()
            .chain(["stream", "comparison_response_id"])
        {
            assert!(body.get(key).is_none(), "{key} is sent: {body}");
        }
    }
}

#[test]
fn siwc_websocket_sanitizing_keeps_the_continuation_and_schema_order() {
    let disallowed = DISALLOWED_PARAMS
        .iter()
        .map(|key| format!(r#""{key}":1"#))
        .collect::<Vec<_>>()
        .join(",");
    let tools = r#""tools":[{"parameters":{"zeta":1, "alpha":2}}]"#;
    let mut request = types::HttpRequest {
        body: format!(
            r#"{{"previous_response_id":"r",{tools},"store":true,"stream":true,{disallowed},
            "prompt_cache_options":{{"ttl":"1h","retention":"24h","prompt_cache_retention":"24h","prewarm":true}},
            "comparison_response_id":"c","type":"response.create"}}"#
        )
        .into_bytes(),
        ..Default::default()
    };
    sanitize_http_body(&mut request);
    assert_eq!(
        String::from_utf8(request.body).unwrap(),
        format!(
            r#"{{"previous_response_id":"r",{tools},"prompt_cache_options":{{"prewarm":true}},"type":"response.create","store":false}}"#
        )
    );
}

#[test]
fn siwc_websocket_sanitizing_leaves_a_compliant_frame_untouched() {
    let compliant =
        br#"{ "store": false, "previous_response_id": "r", "type": "response.create" }"#;
    let mut request = types::HttpRequest {
        body: compliant.to_vec(),
        ..Default::default()
    };
    sanitize_http_body(&mut request);
    assert_eq!(request.body, compliant);
}

#[test]
fn siwc_http_sanitizing_strips_response_create_overlay_spoofing() {
    let overlay = br#"{"type":"response.create","previous_response_id":"resp_0","stream_id":"ws-1","model":"m","store":true,"stream":false}"#;
    let mut request = types::HttpRequest {
        url: "https://api.openai.com/v1/responses".into(),
        body: overlay.to_vec(),
        ..Default::default()
    };
    sanitize_http_body(&mut request);
    let body: Value = serde_json::from_slice(&request.body).unwrap();
    assert!(body.get("type").is_none(), "{body}");
    assert!(body.get("previous_response_id").is_none(), "{body}");
    assert!(body.get("stream_id").is_none(), "{body}");
    assert_eq!(body["store"], false, "{body}");
    assert_eq!(body["stream"], true, "{body}");
    assert_eq!(body["model"], "m", "{body}");
    let mut ws_request = types::HttpRequest {
        url: "wss://api.openai.com/v1/responses".into(),
        body: overlay.to_vec(),
        ..Default::default()
    };
    sanitize_http_body(&mut ws_request);
    let ws_body: Value = serde_json::from_slice(&ws_request.body).unwrap();
    assert_eq!(ws_body["type"], "response.create", "{ws_body}");
    assert_eq!(ws_body["previous_response_id"], "resp_0", "{ws_body}");
    assert_eq!(ws_body["stream_id"], "ws-1", "{ws_body}");
    assert_eq!(ws_body["store"], false, "{ws_body}");
    assert!(ws_body.get("stream").is_none(), "{ws_body}");
}

#[test]
fn text_verbosity_prefers_the_flat_setting_and_survives_siwc_sanitizing() {
    assert!(encoded(json!({})).0.get("text").is_none());
    for (flat, expected) in [("low", "low"), (" ", "medium")] {
        let (mut body, _) = encoded(json!({
            "siwc": true, "text_verbosity": flat, "text": {"verbosity": "medium"},
        }));
        assert_eq!(body["text"], json!({"verbosity": expected}));
        body["text"]["format"] = json!({"type": "text"});
        body["store"] = json!(true);
        let mut request = types::HttpRequest {
            body: serde_json::to_vec(&body).unwrap(),
            ..Default::default()
        };
        sanitize_http_body(&mut request);
        let sanitized: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(sanitized["text"], body["text"]);
    }
}

#[test]
fn siwc_preserves_service_tier_in_the_body_and_through_sanitizing() {
    assert!(!DISALLOWED_PARAMS.contains(&"service_tier"));
    for tier in ["priority", "flex"] {
        let (body, _) = encoded(json!({"siwc": true, "service_tier": tier}));
        assert_eq!(body["service_tier"], tier, "{body}");
        let mut request = types::HttpRequest {
            body: format!(r#"{{"model":"m","service_tier":"{tier}","store":true,"stream":false}}"#)
                .into_bytes(),
            ..Default::default()
        };
        sanitize_http_body(&mut request);
        let out = String::from_utf8(request.body).unwrap();
        let sanitized: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(sanitized["service_tier"], tier, "{out}");
    }
}

#[test]
fn chatgpt_token_sharing_codes_classify_before_any_status_check() {
    use types::ErrorKind as Kind;
    let groups: [(&[&str], &str, _); 3] = [
        (
            &[
                "subscription_sharing_usage_limit_exceeded",
                "subscription_sharing_workplace_individual_usage_limit_exceeded",
            ],
            "quota",
            Kind::QuotaExhausted,
        ),
        (
            &[
                "chatpass_v2_scope_not_authorized",
                "chatpass_v2_invalid_authorization_context",
            ],
            "auth",
            Kind::Unauthenticated,
        ),
        (
            &[
                "subscription_sharing_user_not_eligible",
                "subscription_sharing_unsupported_capability",
                "subscription_sharing_route_not_supported",
                "subscription_sharing_invalid_user",
            ],
            "terminal",
            Kind::ClientError,
        ),
    ];
    for (codes, class, kind) in groups {
        for code in codes {
            let bodies = [
                json!({"error": {"code": code, "message": "m"}}),
                json!({"error": {"type": code, "message": "m"}}),
                json!({"code": code, "message": "m"}),
                json!({"detail": {"code": code}}),
                json!({"detail": code}),
            ];
            for body in &bodies {
                for status in [200, 400, 401, 403, 429, 500, 503] {
                    let failure = classify(status, &[], body.to_string().as_bytes());
                    assert_eq!(
                        (failure.class.as_str(), failure.kind),
                        (class, kind),
                        "{code} status {status} body {body}"
                    );
                }
            }
        }
    }
}

fn encoded_tool(tool: Value, settings: Value) -> Value {
    crate::test_support::encoded_body(
        json!({
            "modelRef": "openai/gpt-5",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "tools": [tool],
            "settings": settings,
        }),
        "https://api.openai.com/v1",
        encode,
    )
}

#[test]
fn responses_tool_defaults_to_strict_false() {
    let tool = json!({"name": "read", "description": "Read.", "inputSchema": "{}"});
    let body = encoded_tool(tool.clone(), json!({}));
    assert_eq!(body["tools"][0]["strict"], json!(false), "{body}");
    let direct: Value = serde_json::from_str(&tool_spec(&tool, &json!({})).unwrap()).unwrap();
    assert_eq!(direct["strict"], json!(false), "{direct}");
}

#[test]
fn responses_tool_explicit_strict_true_encodes_true() {
    let base = json!({"name": "read", "description": "Read.", "inputSchema": "{}"});
    let mut tool_strict = base.clone();
    tool_strict["strict"] = json!(true);
    // A `ToolDef` drops unknown fields, so tool-level strict is proved at tool_spec.
    let direct_tool: Value =
        serde_json::from_str(&tool_spec(&tool_strict, &json!({})).unwrap()).unwrap();
    assert_eq!(direct_tool["strict"], json!(true), "{direct_tool}");
    assert_eq!(
        encoded_tool(base.clone(), json!({"strict": true}))["tools"][0]["strict"],
        json!(true)
    );
    assert_eq!(
        encoded_tool(base.clone(), json!({"strict_tools": true}))["tools"][0]["strict"],
        json!(true)
    );
    let direct: Value =
        serde_json::from_str(&tool_spec(&base, &json!({"strict_tools": true})).unwrap()).unwrap();
    assert_eq!(direct["strict"], json!(true), "{direct}");
}

#[test]
fn responses_tool_explicit_false_overrides_settings_true() {
    let mut tool = json!({"name": "read", "description": "Read.", "inputSchema": "{}"});
    tool["strict"] = json!(false);
    // Tool-level strict is proved at tool_spec (see above); settings ride the encode path.
    assert_eq!(
        encoded_tool(
            json!({"name": "read", "description": "Read.", "inputSchema": "{}"}),
            json!({"strict": true})
        )["tools"][0]["strict"],
        json!(true)
    );
    let direct: Value =
        serde_json::from_str(&tool_spec(&tool, &json!({"strict": true})).unwrap()).unwrap();
    assert_eq!(direct["strict"], json!(false), "{direct}");
}

fn push_frames(decoder: &mut Decoder, frames: &[Value]) -> Vec<types::ModelEvent> {
    let mut events = Vec::new();
    for frame in frames {
        let response = decoder.push(format!("{frame}\n").as_bytes());
        assert!(response.error.as_ref().is_none(), "{:?}", response.error);
        events.extend(response.events);
    }
    events
}

fn thinking_deltas(events: &[types::ModelEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match &e {
            types::ModelEvent::ThinkingDelta(text) => Some(text.clone()),
            _ => None,
        })
        .collect()
}

fn summary_delta(text: &str) -> Value {
    json!({"type": "response.reasoning_summary_text.delta", "delta": text, "item_id": "rs_1", "summary_index": 0})
}

fn part_added() -> Value {
    json!({"type": "response.reasoning_summary_part.added", "item_id": "rs_1", "summary_index": 1,
        "part": {"type": "summary_text", "text": ""}})
}

#[test]
fn reasoning_output_item_added_emits_thinking_progress_start() {
    let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
    let events = push_frames(
        &mut decoder,
        &[
            json!({"type": "response.output_item.added", "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1"}}),
        ],
    );
    assert_eq!(events.len(), 1, "{events:?}");
    match &events[0] {
        types::ModelEvent::ThinkingProgress(progress) => {
            assert_eq!(progress.phase, "start");
            assert_eq!(progress.estimated_tokens, 0);
            assert_eq!(progress.thinking_ms, 0);
        }
        other => panic!("expected ThinkingProgress start, got {other:?}"),
    }
}

#[test]
fn reasoning_summary_second_part_gets_a_paragraph_separator() {
    let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
    let events = push_frames(
        &mut decoder,
        &[summary_delta("**A**"), part_added(), summary_delta("**B**")],
    );
    assert_eq!(thinking_deltas(&events), ["**A**", "\n\n**B**"]);
}

#[test]
fn reasoning_summary_part_ending_in_newline_gets_a_single_newline_separator() {
    let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
    let events = push_frames(
        &mut decoder,
        &[
            summary_delta("**A**\n"),
            part_added(),
            summary_delta("**B**"),
        ],
    );
    assert_eq!(thinking_deltas(&events), ["**A**\n", "\n**B**"]);
}

#[test]
fn reasoning_summary_part_starting_with_newline_gets_no_extra_separator() {
    let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
    let events = push_frames(
        &mut decoder,
        &[
            summary_delta("**A**"),
            part_added(),
            summary_delta("\n**B**"),
        ],
    );
    assert_eq!(thinking_deltas(&events), ["**A**", "\n**B**"]);
}

#[test]
fn reasoning_summary_first_part_added_before_any_text_prepends_nothing() {
    let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
    let events = push_frames(&mut decoder, &[part_added(), summary_delta("**A**")]);
    assert_eq!(thinking_deltas(&events), ["**A**"]);
}

#[test]
fn reasoning_summary_single_part_without_part_added_is_unchanged() {
    let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
    let events = push_frames(
        &mut decoder,
        &[summary_delta("**A**"), summary_delta("**B**")],
    );
    assert_eq!(thinking_deltas(&events), ["**A**", "**B**"]);
    let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
    let events = push_frames(
        &mut decoder,
        &[
            summary_delta("**A**"),
            part_added(),
            json!({"type": "response.reasoning_text.delta", "delta": "**B**", "item_id": "rs_1", "content_index": 0}),
        ],
    );
    assert_eq!(thinking_deltas(&events), ["**A**", "**B**"]);
}
fn encoded_with_blocks(blocks: Value, settings: Value) -> Value {
    let resp = crate::test_support::encoded_with(
        json!({
            "modelRef": "openai/gpt-5",
            "blocks": blocks,
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "prompt"}]}],
            "settings": settings,
        }),
        "https://api.openai.com/v1",
        encode,
    );
    assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
    crate::test_support::body_of(&resp)
}

fn session_notes_blocks(session_notes: Option<&str>, volatile: bool) -> Value {
    let mut blocks = vec![
        json!({"id": "base", "order": 0, "content": "base"}),
        json!({"id": "toshi.rules", "order": 1, "content": "Use tabs."}),
    ];
    if let Some(notes) = session_notes {
        blocks.push(json!({"id": "toshi.context.session_notes", "order": 2, "content": notes}));
    }
    if volatile {
        blocks.push(json!({"id": "toshi.context.notes", "order": 8, "content": "volatile note", "cache": "CACHE_CLASS_VOLATILE"}));
    }
    json!(blocks)
}

#[test]
fn durable_session_notes_ride_after_project_rules_before_the_prompt() {
    let body = encoded_with_blocks(
        session_notes_blocks(Some("session notes"), false),
        json!({}),
    );
    assert!(body.get("instructions").is_none(), "{body}");
    let input = body["input"].as_array().expect("input");
    assert_eq!(input.len(), 4, "{body}");
    assert_eq!(input[0]["role"], "developer");
    assert_eq!(
        input[0]["content"],
        json!([{"type": "input_text", "text": "base"}])
    );
    assert_eq!(input[1]["role"], "user");
    assert_eq!(
        input[1]["content"][0]["text"],
        "<project_rules>\nUse tabs.\n</project_rules>"
    );
    assert_eq!(input[2]["role"], "user");
    assert_eq!(
        input[2]["content"],
        json!([{"type": "input_text", "text": "session notes"}])
    );
    assert_eq!(input[3]["role"], "user");
    assert_eq!(input[3]["content"][0]["text"], "prompt");
}

#[test]
fn volatile_notes_trail_the_durable_session_notes_prefix_behind_the_breakpoint() {
    let settings = json!({"prompt_cache_breakpoint_before_block": 8});
    let plain = encoded_with_blocks(
        session_notes_blocks(Some("session notes"), false),
        settings.clone(),
    );
    let leading = plain["input"].as_array().expect("input").clone();
    assert_eq!(leading.len(), 4, "{plain}");
    assert_eq!(
        leading[3]["content"][0]["prompt_cache_breakpoint"],
        json!({"mode": "explicit"}),
        "{plain}"
    );
    let with_volatile =
        encoded_with_blocks(session_notes_blocks(Some("session notes"), true), settings);
    let input = with_volatile["input"].as_array().expect("input");
    assert_eq!(input.len(), 5, "{with_volatile}");
    assert_eq!(
        input[..4],
        leading[..],
        "the durable prefix stays byte-identical"
    );
    assert_eq!(input[4]["role"], "user");
    assert_eq!(
        input[4]["content"],
        json!([{"type": "input_text", "text": "volatile note"}])
    );
    assert!(
        input[4]["content"][0]
            .get("prompt_cache_breakpoint")
            .is_none(),
        "{with_volatile}"
    );
}

#[test]
fn blank_or_absent_session_notes_emit_no_extra_user_message() {
    let without = encoded_with_blocks(session_notes_blocks(None, false), json!({}));
    let blank = encoded_with_blocks(session_notes_blocks(Some("  \n\t "), false), json!({}));
    assert_eq!(
        blank["input"], without["input"],
        "whitespace-only session notes add nothing"
    );
    let input = without["input"].as_array().expect("input");
    assert_eq!(input.len(), 3, "{without}");
    assert_eq!(input[0]["role"], "developer");
    assert_eq!(
        input[1]["content"][0]["text"],
        "<project_rules>\nUse tabs.\n</project_rules>"
    );
    assert_eq!(input[2]["content"][0]["text"], "prompt");
}

#[test]
fn siwc_http_encode_omits_image_context_compression() {
    let (body, _) = encoded(json!({
        "siwc": true,
        "transport": "http",
        "image_context_compression": "high"
    }));
    assert!(body.get("image").is_none(), "{body}");
}

#[test]
fn siwc_omits_and_strips_nested_prompt_cache_breakpoint() {
    let (body, _) = encoded(json!({
        "siwc": true,
        "transport": "http",
        "prompt_cache_breakpoint_before_block": 8
    }));
    assert!(
        !body.to_string().contains("prompt_cache_breakpoint"),
        "SIWC requests must never emit prompt_cache_breakpoint anywhere in input: {body}"
    );

    let mut manual = json!({
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi", "prompt_cache_breakpoint": {"mode": "explicit"}}]},
            {"type": "function_call_output", "call_id": "c1", "output": "ok", "prompt_cache_breakpoint": {"mode": "explicit"}}
        ]
    });
    crate::openai_responses::siwc::enforce(&mut manual);
    assert!(
        !manual.to_string().contains("prompt_cache_breakpoint"),
        "siwc::enforce must strip nested prompt_cache_breakpoint fields: {manual}"
    );

    // Body-overlaid HttpRequest passed through sanitize_http_body must also strip nested breakpoints.
    let overlaid_body = json!({
        "model": "gpt-5",
        "store": false,
        "stream": true,
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello", "prompt_cache_breakpoint": {"mode": "explicit"}}]},
            {"type": "function_call_output", "call_id": "c1", "output": "ok", "prompt_cache_breakpoint": {"mode": "explicit"}}
        ]
    });
    let mut http_req = crate::types::HttpRequest {
        url: "https://chatgpt.com/backend-api/codex/responses".into(),
        body: overlaid_body.to_string().into_bytes(),
        ..Default::default()
    };
    crate::openai_responses::siwc::sanitize_http_body(&mut http_req);
    let sanitized: Value = serde_json::from_slice(&http_req.body).expect("valid JSON");
    assert!(
        !sanitized.to_string().contains("prompt_cache_breakpoint"),
        "sanitize_http_body must strip overlaid prompt_cache_breakpoint keys: {sanitized}"
    );
    assert_eq!(sanitized["input"][0]["content"][0]["text"], "hello");
    assert_eq!(sanitized["store"], json!(false));
    assert_eq!(sanitized["stream"], json!(true));

    // Twin: user text merely mentioning "prompt_cache_breakpoint" stays untouched and byte-identical.
    let raw_mention = r#"{"model":"gpt-5","store":false,"stream":true,"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"explain prompt_cache_breakpoint"}]}]}"#;
    let mut mention_req = crate::types::HttpRequest {
        url: "https://chatgpt.com/backend-api/codex/responses".into(),
        body: raw_mention.as_bytes().to_vec(),
        ..Default::default()
    };
    crate::openai_responses::siwc::sanitize_http_body(&mut mention_req);
    assert_eq!(mention_req.body, raw_mention.as_bytes());
}

#[test]
fn siwc_sanitize_http_body_strips_overlay_image_and_keeps_valid_keys() {
    let mut request = types::HttpRequest {
        url: "https://chatgpt.com/backend-api/codex/responses".into(),
        body: serde_json::to_vec(&json!({
            "model": "gpt-5",
            "input": [],
            "image": {"context_compression": "high"},
            "store": true,
            "stream": true
        }))
        .unwrap(),
        ..Default::default()
    };
    sanitize_http_body(&mut request);
    let clean: Value = serde_json::from_slice(&request.body).unwrap();
    assert!(clean.get("image").is_none(), "{clean}");
    assert_eq!(clean["model"], "gpt-5");
    assert_eq!(clean["input"], json!([]));
    assert_eq!(clean["store"], false);
    assert_eq!(clean["stream"], true);
}

#[test]
fn non_siwc_http_encode_keeps_image_context_compression() {
    for settings in [
        json!({"transport": "http", "image_context_compression": "high"}),
        json!({"siwc": false, "transport": "http", "image_context_compression": "high"}),
    ] {
        let (body, _) = encoded(settings);
        assert_eq!(body["image"]["context_compression"], "high", "{body}");
    }
}

#[test]
fn siwc_native_web_search_emits_ga_tool_type_without_allowed_domains() {
    for settings in [
        json!({"siwc": true, "transport": "http", "web_search": {"enabled": true}}),
        json!({"siwc": true, "web_search": {"enabled": true}}),
    ] {
        let (body, _) = encoded(settings);
        assert_eq!(body["tools"], json!([{"type": "web_search"}]), "{body}");
        assert!(!body.to_string().contains("web_search_preview"), "{body}");
    }
}
