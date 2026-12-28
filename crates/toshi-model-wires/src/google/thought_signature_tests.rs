use super::super::*;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

const MIB: usize = 1024 * 1024;
const BASE: &str = "https://generativelanguage.googleapis.com/v1beta";
const REALM: &str = "google@https://generativelanguage.googleapis.com";

fn decode_stream(stream: &str) -> (Vec<Value>, Value) {
    let mut decoder = Decoder::new(REALM, "s");
    let pushed = serde_json::to_value(decoder.push(stream.as_bytes())).unwrap();
    let finished = serde_json::to_value(decoder.finish()).unwrap();
    let mut events = pushed["events"].as_array().cloned().unwrap_or_default();
    events.extend(finished["events"].as_array().cloned().unwrap_or_default());
    let error = pushed
        .get("error")
        .or_else(|| finished.get("error"))
        .cloned()
        .unwrap_or(Value::Null);
    (events, error)
}

fn generate_stream(frames: &[Value]) -> String {
    frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect::<String>()
}

fn reasoning_event(events: &[Value]) -> &Value {
    events
        .iter()
        .find(|event| event.get("reasoning").is_some_and(Value::is_object))
        .unwrap_or_else(|| panic!("no reasoning event in {events:?}"))
}

#[test]
fn thought_part_without_text_or_with_null_text_captures_signature() {
    for part in [
        json!({"thought": true, "thoughtSignature": "sig-1"}),
        json!({"thought": true, "text": null, "thoughtSignature": "sig-1"}),
    ] {
        let stream = generate_stream(&[json!({
            "candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}]
        })]);
        let (events, error) = decode_stream(&stream);
        assert!(error.is_null(), "{error}");
        let reasoning = reasoning_event(&events);
        assert_eq!(reasoning["reasoning"]["opaque"], "c2lnLTE=", "{events:?}");
    }
}

#[test]
fn trailing_text_signature_overwrites_earlier_thought_signature() {
    for text in ["", "Answer"] {
        let stream = generate_stream(&[
            json!({"candidates": [{"content": {"parts": [{
                "thought": true, "text": "Thinking.", "thoughtSignature": "sig-1"
            }]}}]}),
            json!({"candidates": [{"content": {"parts": [{
                "text": text, "thoughtSignature": "sig-2"
            }]}, "finishReason": "STOP"}]}),
        ]);
        let (events, error) = decode_stream(&stream);
        assert!(error.is_null(), "{error}");
        let reasoning = reasoning_event(&events);
        assert_eq!(reasoning["reasoning"]["opaque"], "c2lnLTI=", "{events:?}");
        assert_eq!(reasoning["reasoning"]["text"], "Thinking.", "{events:?}");
    }
}

#[test]
fn bare_trailing_signature_part_is_captured() {
    let stream = generate_stream(&[
        json!({"candidates": [{"content": {"parts": [{
            "thought": true, "text": "Thinking."
        }]}}]}),
        json!({"candidates": [{"content": {"parts": [{
            "thoughtSignature": "sig-2"
        }]}, "finishReason": "STOP"}]}),
    ]);
    let (events, error) = decode_stream(&stream);
    assert!(error.is_null(), "{error}");
    assert_eq!(
        reasoning_event(&events)["reasoning"]["opaque"],
        "c2lnLTI=",
        "{events:?}"
    );

    // With no thought at all, the bare signature becomes a stray reasoning event.
    let stream = generate_stream(&[json!({"candidates": [{
        "content": {"parts": [{"thoughtSignature": "sig-1"}]},
        "finishReason": "STOP"
    }]})]);
    let (events, error) = decode_stream(&stream);
    assert!(error.is_null(), "{error}");
    let reasoning = reasoning_event(&events);
    assert_eq!(reasoning["reasoning"]["opaque"], "c2lnLTE=", "{events:?}");
    assert!(reasoning["reasoning"].get("text").is_none(), "{events:?}");
}

#[test]
fn interaction_text_delta_captures_signature() {
    for key in ["signature", "thought_signature"] {
        for prior_thought in [false, true] {
            let mut stream = String::new();
            if prior_thought {
                stream.push_str("data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"thought_summary\",\"content\":{\"type\":\"text\",\"text\":\"Thinking.\"}}}\n\n");
            }
            let mut delta = json!({"type": "text", "text": "Hi"});
            delta[key] = json!("sig-2");
            stream.push_str(&format!(
                "data: {}\n\n",
                json!({"event_type": "step.delta", "index": 0, "delta": delta})
            ));
            stream.push_str("data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"completed\"}}\n\n");
            let (events, error) = decode_stream(&stream);
            assert!(error.is_null(), "{error}");
            let reasoning = reasoning_event(&events);
            assert_eq!(
                reasoning["reasoning"]["opaque"], "c2lnLTI=",
                "{key} {prior_thought}: {events:?}"
            );
        }
    }
}

fn check_signed_events(stream: &str, expected: &str) {
    let (events, error) = decode_stream(stream);
    assert!(error.is_null(), "{error}");
    let thought = &reasoning_event(&events)["reasoning"];
    assert_eq!(thought["text"], "Thinking.");
    let call = events.iter().find_map(|e| e.get("toolCall")).unwrap();
    assert_eq!(call["name"], "weather");
    for item in [thought, call] {
        let encoded = item["opaque"].as_str().unwrap_or_default();
        assert!(STANDARD.decode(encoded).unwrap() == expected.as_bytes());
    }
    assert!(events.last().unwrap()["done"].is_object());
}

#[test]
fn generate_content_limits_thought_and_call_signatures_without_losing_text_or_calls() {
    for size in [MIB, MIB + 1] {
        let signature = "s".repeat(size);
        let stream = generate_stream(&[json!({"candidates": [{
            "content": {"parts": [
                {"thought": true, "text": "Thinking.", "thoughtSignature": signature},
                {"functionCall": {"name": "weather"}, "thoughtSignature": signature}
            ]},
            "finishReason": "STOP"
        }]})]);
        check_signed_events(&stream, if size == MIB { &signature } else { "" });
    }
}

#[test]
fn oversized_trailing_signatures_do_not_emit_empty_reasoning_or_stale_opaque() {
    let signature = "s".repeat(MIB + 1);
    for parts in [
        json!([{"thoughtSignature": signature}]),
        json!([{"thought": true, "thoughtSignature": signature}]),
        json!([{"thought": true, "thoughtSignature": "old"},
               {"text": "Answer", "thoughtSignature": signature}]),
    ] {
        let stream = generate_stream(&[json!({"candidates": [{
            "content": {"parts": parts}, "finishReason": "STOP"
        }]})]);
        let (events, error) = decode_stream(&stream);
        assert!(error.is_null(), "{error}");
        assert!(events.iter().all(|e| e.get("reasoning").is_none()));
        assert!(events.last().unwrap()["done"].is_object());
    }
}

#[test]
fn interactions_limit_accumulated_signatures_and_discard_later_fragments() {
    let prefix = "s".repeat(MIB - 1);
    for suffix in ["x", "xy"] {
        let mut frames = vec![];
        for kind in ["thought", "function_call"] {
            let fragment_kind = if kind == "thought" {
                "thought_signature"
            } else {
                kind
            };
            for delta in [
                json!({"type": kind, "name": "weather", "text": "Thinking.", "signature": prefix}),
                json!({"type": fragment_kind, "signature": suffix}),
                json!({"type": fragment_kind, "signature": if suffix == "x" { "" } else { "tail" }}),
            ] {
                frames.push(json!({"event_type": "step.delta", "delta": delta}));
            }
        }
        frames.push(json!({"event_type": "interaction.completed"}));
        let expected = if suffix == "x" {
            format!("{prefix}x")
        } else {
            String::new()
        };
        check_signed_events(&generate_stream(&frames), &expected);
    }
}

fn check_opaque_history(interactions: bool, active: bool) {
    let user = json!({"kind": "STEP_KIND_USER", "parts": [{"text": "weather?"}]});
    let mut steps = vec![user.clone()];
    // Two one-byte thought signatures and a call make exactly one MiB per step.
    let opaque = STANDARD.encode(vec![b's'; MIB - 2]);
    for index in 0..6 {
        let id = format!("call_{index}");
        steps.push(json!({
            "kind": "STEP_KIND_AGENT",
            "parts": [
                {"reasoning": {"realm": REALM, "text": "Thinking.", "opaque": "YQ=="}},
                {"reasoning": {"realm": REALM, "opaque": "Yg=="}}
            ],
            "toolCalls": [{"id": id, "name": "weather", "arguments": "{}", "realm": REALM, "opaque": opaque}]
        }));
        steps.push(
            json!({"kind": "STEP_KIND_TOOL", "toolCallId": id, "parts": [{"text": "sunny"}]}),
        );
    }
    if !active {
        steps.push(user);
    }
    let (settings, turns, parts, signature) = if interactions {
        (
            json!({"api_mode": "interactions"}),
            "input",
            "content",
            "signature",
        )
    } else {
        (json!({}), "contents", "parts", "thoughtSignature")
    };
    let body = crate::test_support::encoded_body(
        json!({"modelRef": "google/gemini-3-pro", "settings": settings, "steps": steps}),
        BASE,
        encode,
    );
    for index in 0..6 {
        let items = body[turns][2 * index + 1][parts].as_array().unwrap();
        let text = if interactions {
            &items[0]["summary"][0]["text"]
        } else {
            &items[0]["text"]
        };
        assert_eq!(text, "Thinking.");
        if active || index >= 2 {
            assert_eq!(items.len(), 3);
            assert_eq!(items[0][signature], "a");
            assert_eq!(items[1][signature], "b");
            assert_eq!(items[2][signature].as_str().unwrap().len(), MIB - 2);
        } else {
            assert_eq!(items.len(), 2);
            assert!(items[0].get(signature).is_none());
            assert_eq!(items[1][signature], "skip_thought_signature_validator");
        }
    }
}

#[test]
fn generate_content_keeps_newest_four_mib_of_history() {
    check_opaque_history(false, false);
}

#[test]
fn interactions_keep_newest_four_mib_of_history() {
    check_opaque_history(true, false);
}

#[test]
fn generate_content_keeps_the_active_tool_loop() {
    check_opaque_history(false, true);
}

#[test]
fn interactions_keep_the_active_tool_loop() {
    check_opaque_history(true, true);
}

fn call_request(model: &str, call_b: Value, interactions: bool) -> Value {
    let mut settings = json!({});
    if interactions {
        settings = json!({"api_mode": "interactions"});
    }
    json!({
        "modelRef": model,
        "settings": settings,
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"kind": "TEXT", "text": "weather?"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [], "toolCalls": [
                {
                    "id": "call_a",
                    "name": "weather",
                    "arguments": "{}",
                    "realm": REALM,
                    "opaque": "c2lnLTE="
                },
                call_b
            ]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "call_b", "parts": [{"text": "sunny"}]}
        ]
    })
}

#[test]
fn pruned_parallel_batch_injects_literal_skip_signature_on_gemini_3_and_4() {
    let surviving = json!({
        "id": "call_b",
        "name": "weather",
        "arguments": "{}",
        "realm": REALM,
        "opaque": ""
    });
    for model in ["google/gemini-3-pro", "google/gemini-4-pro"] {
        let body = crate::test_support::encoded_body(
            call_request(model, surviving.clone(), false),
            BASE,
            encode,
        );
        let parts = body["contents"][1]["parts"].as_array().unwrap();
        assert_eq!(
            parts[0]["thoughtSignature"], "skip_thought_signature_validator",
            "{model}: {body}"
        );

        let body = crate::test_support::encoded_body(
            call_request(model, surviving.clone(), true),
            BASE,
            encode,
        );
        assert_eq!(
            body["input"][1]["content"][0]["signature"], "skip_thought_signature_validator",
            "{model}: {body}"
        );
    }

    // The same-realm opaque signature replays verbatim instead of the sentinel.
    let signed = json!({
        "id": "call_b",
        "name": "weather",
        "arguments": "{}",
        "realm": REALM,
        "opaque": "c2lnLTE="
    });
    let body = crate::test_support::encoded_body(
        call_request("google/gemini-3-pro", signed.clone(), false),
        BASE,
        encode,
    );
    assert_eq!(
        body["contents"][1]["parts"][0]["thoughtSignature"], "sig-1",
        "{body}"
    );
    let body = crate::test_support::encoded_body(
        call_request("google/gemini-3-pro", signed, true),
        BASE,
        encode,
    );
    assert_eq!(
        body["input"][1]["content"][0]["signature"], "sig-1",
        "{body}"
    );

    // Gemini 2.5 keeps emitting no sentinel for an unsigned same-realm call that was not compacted.
    let body = crate::test_support::encoded_body(
        call_request("google/gemini-2.5-pro", surviving, false),
        BASE,
        encode,
    );
    assert!(
        body["contents"][1]["parts"][0]
            .get("thoughtSignature")
            .is_none(),
        "{body}"
    );
}
