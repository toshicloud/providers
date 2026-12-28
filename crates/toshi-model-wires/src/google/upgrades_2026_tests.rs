use super::{Decoder, encode};
use crate::openai_chat::MAX_TOOL_CALL_ID_BYTES;
use crate::test_support::encoded_body;
use serde_json::{Value, json};

fn body(settings: Value, steps: Value, tools: Value) -> Value {
    encoded_body(
        json!({
            "modelRef": "google/gemini-3-pro",
            "settings": settings,
            "steps": steps,
            "tools": tools,
        }),
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        encode,
    )
}

fn history() -> Value {
    json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "Read"}]},
        {"kind": "STEP_KIND_AGENT", "toolCalls": [{"id": "c", "name": "read", "arguments": "{}"}]},
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c", "parts": [{"text": "done"}]}
    ])
}

#[test]
fn delta_resolves_a_function_result_from_the_previous_interaction() {
    for mut settings in [
        json!({"previous_interaction_step_offset": 2, "continuation_from_step": 1}),
        json!({"continuation_from_step": 2.0}),
    ] {
        settings["previous_interaction_id"] = json!(" prior ");
        let request = body(settings, history(), json!([]));
        assert_eq!(request["previous_interaction_id"], "prior");
        assert_eq!(
            request["input"],
            json!([{"role": "user", "content": [{
                "type": "function_result", "call_id": "c", "name": "read", "result": "done"
            }]}])
        );
    }
}

#[test]
fn missing_cursor_keeps_the_id_but_invalid_cursors_force_full_replay() {
    let full = body(json!({}), history(), json!([]));
    assert_eq!(full["input"].as_array().unwrap().len(), 3);
    let unsliced = body(
        json!({"previous_interaction_id": "prior"}),
        history(),
        json!([]),
    );
    assert_eq!(unsliced["input"], full["input"]);
    assert_eq!(unsliced["previous_interaction_id"], "prior");

    for offset in [
        json!(0),
        json!(3),
        json!(4),
        json!(-1),
        json!(1.5),
        json!("2"),
        Value::Null,
    ] {
        let settings = json!({
            "previous_interaction_id": "prior",
            "previous_interaction_step_offset": offset,
            "continuation_from_step": 2
        });
        assert_eq!(body(settings, history(), json!([])), full, "{offset}");
    }
    for settings in [
        json!({"continuation_from_step": 1}),
        json!({"continuation_from_step": 1, "previous_interaction_id": " "}),
    ] {
        assert_eq!(body(settings, history(), json!([])), full);
    }
}

#[test]
fn an_empty_delta_drops_the_id_and_replays_from_the_start() {
    let steps = json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "Hello"}]},
        {"kind": "STEP_KIND_AGENT", "parts": [{"reasoning": {"realm": "other", "text": "skip"}}]}
    ]);
    let settings = json!({"previous_interaction_id": "prior", "continuation_from_step": 1});
    let request = body(settings, steps, json!([]));
    assert!(request.get("previous_interaction_id").is_none());
    assert_eq!(request["input"][0]["content"][0]["text"], "Hello");
}

#[test]
fn native_search_is_opt_in_and_follows_function_tools() {
    let enabled = json!({"web_search": true});
    let search = json!({"type": "google_search"});
    let read = json!({"name": "read", "inputSchema": "{}"});
    let standalone = body(enabled.clone(), history(), json!([]));
    assert_eq!(standalone["tools"], json!([search]));
    let combined = body(enabled.clone(), history(), json!([read]));
    assert_eq!(
        combined["tools"],
        json!([{"type": "function", "name": "read", "description": "", "parameters": {}}, search])
    );

    let local = json!([{"name": "web_search", "inputSchema": "{}"}]);
    let suppressed = body(enabled, history(), local);
    assert_eq!(suppressed["tools"].as_array().unwrap().len(), 1);
    assert_eq!(suppressed["tools"][0]["type"], "function");
    assert_eq!(suppressed["tools"][0]["name"], "web_search");
    assert!(body(json!({}), history(), json!([])).get("tools").is_none());
    for key in ["allowed_domains", "blocked_domains"] {
        let settings = json!({"web_search": {"enabled": true, (key): ["docs.rs"]}});
        let filtered = body(settings, history(), json!([read]));
        assert_eq!(filtered["tools"], json!([combined["tools"][0]]));
    }
}

#[test]
fn lifecycle_events_accept_valid_interaction_ids_in_priority_order() {
    for (event, payload, expected) in [
        (
            "interaction.start",
            json!({"interaction": {"id": " nested "}, "interaction_id": "other", "id": "root"}),
            Some("nested"),
        ),
        (
            "interaction.start",
            json!({"interaction_id": "direct", "id": "root"}),
            Some("direct"),
        ),
        ("interaction.start", json!({"id": " root "}), Some("root")),
        (
            "interaction.complete",
            json!({"id": "final"}),
            Some("final"),
        ),
        ("interaction.created", json!({"id": " "}), None),
        (
            "interaction.completed",
            json!({"id": "x".repeat(MAX_TOOL_CALL_ID_BYTES + 1)}),
            None,
        ),
    ] {
        let mut decoder =
            Decoder::new("google@https://generativelanguage.googleapis.com", "stream");
        let frame = format!("event: {event}\ndata: {payload}\n\n");
        let response = decoder.push(frame.as_bytes());
        assert!(response.error.as_ref().is_none(), "{event}");
        assert_eq!(decoder.interaction_id(), expected, "{event}");
    }
}

#[path = "thought_signature_tests.rs"]
mod thought_signature_tests;
