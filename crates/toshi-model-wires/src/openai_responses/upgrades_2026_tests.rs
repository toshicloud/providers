use serde_json::{Value, json};

use super::{Decoder, context_mgmt, encode, encode_steer_frame};
use crate::opaque_budget::MAX_OPAQUE_ITEM_BYTES;
use crate::test_support::{
    body_text, calls, done_of, encoded_body, reasonings, request, sse, texts, thinking_text,
};

const API: &str = "https://api.openai.com/v1";

fn tool_body(tools: &Value, settings: Value) -> String {
    let request = request(json!({"modelRef":"openai/gpt-5.4", "tools":tools, "settings":settings}));
    body_text(&encode(&request, API))
}

#[test]
fn deferred_loading_is_opt_in_for_functions_only() {
    let tools = json!([
        {"name":"read","exposure":"EXPOSURE_DEFERRED","inputSchema":r#"{"z":2,"a":1}"#},
        {"name":"list"},
        {"name":"run_code","exposure":"EXPOSURE_DEFERRED"},
        {"name":"write","exposure":"EXPOSURE_DEFERRED"}
    ]);
    let default = tool_body(&tools, json!({}));
    assert_eq!(default, tool_body(&tools, json!({"defer_loading":false})));
    assert!(!default.contains("defer_loading") && !default.contains("tool_search"));

    let body = tool_body(&tools, json!({"defer_loading":true}));
    assert!(body.contains(r#""parameters":{"z":2,"a":1}"#));
    let body: Value = serde_json::from_str(&body).unwrap();
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 5);
    for index in [0, 3] {
        assert_eq!(tools[index]["type"], "function");
        assert_eq!(tools[index]["defer_loading"], true);
    }
    assert!(tools[1].get("defer_loading").is_none());
    assert_eq!(tools[2]["type"], "custom");
    assert!(tools[2].get("defer_loading").is_none());
    assert_eq!(tools[4], json!({"type":"tool_search"}));
}

#[test]
fn tool_search_requires_a_deferred_function_and_is_never_duplicated() {
    let enabled = json!({"defer_loading":true});
    let custom_only = json!([{"name":"run_code","exposure":"EXPOSURE_DEFERRED"},{"name":"list"}]);
    let body = tool_body(&custom_only, enabled.clone());
    assert!(!body.contains("tool_search") && !body.contains("defer_loading"));

    let declared = json!([{"name":"tool_search"},{"name":"read","exposure":"EXPOSURE_DEFERRED"}]);
    let body: Value = serde_json::from_str(&tool_body(&declared, enabled)).unwrap();
    assert_eq!(body["tools"].as_array().unwrap().len(), 2);
    assert_eq!(body["tools"][0]["name"], "tool_search");
    assert_eq!(body["tools"][1]["defer_loading"], true);
    assert!(context_mgmt::has_tool_search_declared(&[
        json!({"type":"tool_search"})
    ]));
    for key in ["deferred", "defer_loading", "deferLoading"] {
        assert!(context_mgmt::is_deferred_tool(&json!({key:true})));
        assert!(!context_mgmt::is_deferred_tool(&json!({key:"true"})));
    }
}

#[test]
fn context_management_is_forwarded_only_as_a_complete_valid_array() {
    let body = |entries: Value| {
        encoded_body(
            json!({"modelRef":"openai/gpt-5.4","settings":{"siwc":true,"context_management":entries}}),
            API,
            encode,
        )
    };
    let valid = json!([{"type":"compaction","compact_threshold":150000}]);
    assert_eq!(
        context_mgmt::parse_context_management(&json!({"context_management":valid})),
        Some(valid.clone())
    );
    let forwarded = body(json!([{"type":"compaction","compact_threshold":150000.0}]));
    assert_eq!(forwarded["context_management"], valid);
    let multiple = json!([{"type":"compaction"},{"type":"compaction","option":true}]);
    assert_eq!(body(multiple.clone())["context_management"], multiple);
    for invalid in [
        json!([]),
        json!({"type":"compaction"}),
        json!([{"type":"other"}]),
        json!([{"type":"compaction"},{"type":"other","option":true}]),
        json!([{"type":"compaction"},null]),
        json!([{}]),
        json!([{"type":"  "}]),
        json!([{"type":3}]),
        json!([{"type":"compaction","compact_threshold":0}]),
        json!([{"type":"compaction","compact_threshold":-1}]),
        json!([{"type":"compaction","compact_threshold":1.5}]),
        json!([{"type":"compaction","compact_threshold":"5"}]),
        json!([{"type":"compaction","compact_threshold":null}]),
    ] {
        assert!(
            body(invalid.clone()).get("context_management").is_none(),
            "{invalid}"
        );
    }
}

#[test]
fn compaction_preserves_metadata_without_disrupting_streamed_items() {
    let mut decoder = Decoder::new(API);
    let call = json!({"type":"function_call","name":"read","call_id":"c"});
    let mut events = Vec::new();
    for frame in [
        json!({"type":"response.output_text.delta","delta":"before"}),
        json!({"type":"response.output_item.added","output_index":1,"item":call}),
        json!({"type":"response.function_call_arguments.delta","output_index":1,"delta":"{"}),
        json!({"type":"response.reasoning_summary_text.delta","delta":"first"}),
        json!({"type":"response.reasoning_summary_part.added"}),
        json!({"type":"response.output_item.added","output_index":2,"item":{"type":"compaction","summary":"partial"}}),
        json!({"type":"response.output_item.done","output_index":2,"item":{"type":"compaction","encrypted_content":"AQI=","summary":"short"}}),
        json!({"type":"response.reasoning_summary_text.delta","delta":"second"}),
        json!({"type":"response.function_call_arguments.delta","output_index":1,"delta":"}"}),
        json!({"type":"response.output_item.done","output_index":1,"item":call}),
        json!({"type":"response.output_item.done","item":{"type":"compaction","encrypted_content":"raw!"}}),
        json!({"type":"response.output_item.done","item":{"type":"compaction","summary":"only"}}),
        json!({"type":"response.output_item.done","item":{"type":"compaction","summary":"","encrypted_content":""}}),
        json!({"type":"response.output_text.delta","delta":"after"}),
        json!({"type":"response.completed","response":{}}),
    ] {
        let response = decoder.push(&sse(frame));
        assert!(response.error.as_ref().is_none(), "{:?}", response.error);
        events.extend(response.events);
    }
    assert!(done_of(&events).is_some());
    assert_eq!(texts(&events), "beforeafter");
    assert_eq!(thinking_text(&events), "first\n\nsecond");
    let calls = calls(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].id, "c");
    assert_eq!(calls[0].arguments, "{}");
    let parts = reasonings(&events);
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[0].realm, API);
    assert_eq!(
        context_mgmt::replay_compaction_item(&parts[0].opaque),
        Some(json!({"type":"compaction","encrypted_content":"AQI="}))
    );
    assert_eq!(parts[0].summary, "short");
    assert_eq!(parts[0].text, "short");
    assert_eq!(
        context_mgmt::replay_compaction_item(&parts[1].opaque),
        Some(json!({"type":"compaction","encrypted_content":"raw!"}))
    );
    assert_eq!(parts[2].summary, "only");
    assert!(parts[2].opaque.is_empty());
}

#[test]
fn compaction_replays_verbatim_in_full_history() {
    let item = json!({"type":"compaction","encrypted_content":"enc_payload_123"});
    let mut decoder = Decoder::new(&super::realm(API).unwrap());
    let response = decoder.push(&sse(
        json!({"type":"response.output_item.done","item":item}),
    ));
    assert!(response.error.as_ref().is_none(), "{:?}", response.error);
    let parts = reasonings(&response.events);
    assert_eq!(parts.len(), 1);
    let body = encoded_body(
        json!({
            "modelRef":"openai/gpt-5.4",
            "settings":{"preserve_reasoning":true},
            "steps":[{"kind":"STEP_KIND_AGENT","parts":[{"reasoning":parts[0]}]}]
        }),
        API,
        encode,
    );
    assert_eq!(body["input"], json!([item]));
}

#[test]
fn steer_frame_requires_a_response_and_input() {
    let input = [json!({"role":"user","content":"change direction"})];
    assert_eq!(
        encode_steer_frame(" resp_1 ", &input).unwrap(),
        json!({"type":"response.steer","response_id":"resp_1","input":input})
    );
    assert!(encode_steer_frame("", &input).is_err());
    assert!(encode_steer_frame(" \t", &input).is_err());
    assert!(encode_steer_frame("resp_1", &[]).is_err());
}

fn replay_input(parts: Value, settings: Value) -> Value {
    let body = encoded_body(
        json!({
            "modelRef":"openai/gpt-5.4", "settings":settings,
            "steps":[{"kind":"STEP_KIND_AGENT","parts":parts}]
        }),
        API,
        encode,
    );
    body["input"].clone()
}

#[test]
fn encrypted_reasoning_round_trips_exact_spelling_and_reserved_prefixes() {
    let realm = super::realm(API).unwrap();
    let prefix = b"\0toshi:responses:encrypted:v1\0";
    for raw in [
        "gAAAAAB.dot.delimited.jwe~!",
        "+/8=",
        "-_8",
        "-_8=",
        &encode::base64_url(b"\0toshi:responses:encrypted:v1\0data"),
        &encode::base64_url(b"\0toshi:responses:compaction:v1\0data"),
    ] {
        let response = Decoder::new(&realm).push(&sse(json!({
            "type":"response.output_item.done",
            "item":{"type":"reasoning","encrypted_content":raw,"summary":[{"text":"a"},{"text":"b"}]}
        })));
        assert!(response.error.as_ref().is_none(), "{:?}", response.error);
        let parts = reasonings(&response.events);
        assert_eq!(parts.len(), 1);
        let part = parts[0];
        assert_eq!(part.text, "a\nb");
        assert_eq!(part.summary, part.text);
        let history = json!([{"reasoning":part}]);
        if raw == "-_8=" {
            assert_eq!(history[0]["reasoning"]["opaque"], "+/8=");
        } else {
            assert_eq!(part.opaque, [prefix.as_slice(), raw.as_bytes()].concat());
        }
        let input = replay_input(history, json!({"preserve_reasoning":true}));
        assert_eq!(
            input,
            json!([{
                "type":"reasoning","encrypted_content":raw,"summary":[{"type":"summary_text","text":"a\nb"}]
            }])
        );
    }
}

#[test]
fn malformed_opaque_envelopes_are_skipped_without_splitting_assistant_text() {
    use base64::Engine;

    let realm = super::realm(API).unwrap();
    let settings = json!({"preserve_reasoning":true});
    let text = json!({"text":"ok"});
    let expected = replay_input(json!([text, text]), settings.clone());
    for bytes in [
        b"\0toshi:responses:encrypted:v1\0\xff\xfe".as_slice(),
        b"\0toshi:responses:encrypted:v1\0",
        b"\0toshi:responses:compaction:v1\0",
        b"",
    ] {
        let opaque = base64::engine::general_purpose::STANDARD.encode(bytes);
        let parts = json!([text, {"reasoning":{"realm":realm,"opaque":opaque}}, text]);
        assert_eq!(replay_input(parts, settings.clone()), expected);
    }
}

#[test]
fn oversized_reasoning_keeps_summary_without_backfill_or_stream_failure() {
    let mut decoder = Decoder::new(API);
    let oversized = json!({
        "type":"reasoning","id":"large","summary":[{"text":"still visible"}],
        "encrypted_content":"!".repeat(MAX_OPAQUE_ITEM_BYTES + 1)
    });
    let first = decoder.push(&sse(json!({
        "type":"response.output_item.done","output_index":0,"item":oversized
    })));
    assert!(first.error.as_ref().is_none());
    let parts = reasonings(&first.events);
    assert_eq!(parts.len(), 1);
    assert!(parts[0].opaque.is_empty());
    assert_eq!(parts[0].summary, "still visible");
    assert_eq!(parts[0].text, "still visible");

    let exact = "!".repeat(MAX_OPAQUE_ITEM_BYTES);
    let response = decoder.push(&sse(json!({
        "type":"response.completed","response":{"output":[
            oversized, {"type":"reasoning","id":"exact","encrypted_content":exact}
        ]}
    })));
    assert!(done_of(&response.events).is_some());
    let parts = reasonings(&response.events);
    assert_eq!(parts.len(), 1);
    let replayed = context_mgmt::decode_opaque_encrypted_content(&parts[0].opaque);
    assert_eq!(replayed.as_deref(), Some(exact.as_str()));
}

#[test]
fn oversized_server_compaction_decodes_verbatim() {
    let item =
        json!({"type":"compaction","encrypted_content":"!".repeat(MAX_OPAQUE_ITEM_BYTES + 1)});
    let response = Decoder::new(API).push(&sse(
        json!({"type":"response.output_item.done","item":item}),
    ));
    assert!(response.error.as_ref().is_none());
    let parts = reasonings(&response.events);
    assert_eq!(parts.len(), 1);
    assert_eq!(
        context_mgmt::replay_compaction_item(&parts[0].opaque),
        Some(item)
    );
}

#[test]
fn historical_reasoning_keeps_newest_four_mib_and_compaction_from_pruned_step() {
    let realm = super::realm(API).unwrap();
    let compaction = json!({"type":"compaction","encrypted_content":"compact!"});
    let events = [context_mgmt::compaction_event(&compaction, &realm).unwrap()];
    let mut steps = Vec::new();
    for marker in ["a", "b", "c", "d", "e", "f"] {
        // Non-base64 spelling keeps the provider payload exactly one MiB inside the wrapper.
        let encrypted = format!("!{}", marker.repeat(MAX_OPAQUE_ITEM_BYTES - 1));
        let item = json!({"encrypted_content":encrypted});
        let reasoning = [context_mgmt::reasoning_item_event(&item, &realm)];
        let mut parts = vec![json!({"reasoning":reasonings(&reasoning)[0]})];
        if steps.is_empty() {
            parts.push(json!({"reasoning":reasonings(&events)[0]}));
        }
        steps.push(json!({"kind":"STEP_KIND_AGENT","parts":parts}));
    }
    steps.push(json!({"kind":"STEP_KIND_USER","parts":[{"text":"next"}]}));
    let body = encoded_body(
        json!({"modelRef":"openai/gpt-5.4","settings":{"preserve_reasoning":true},"steps":steps}),
        API,
        encode,
    );
    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 6);
    assert_eq!(input[0], compaction);
    for (item, marker) in input[1..5].iter().zip(["c", "d", "e", "f"]) {
        assert_eq!(item["type"], "reasoning");
        let encrypted = item["encrypted_content"].as_str().unwrap();
        assert_eq!(encrypted.len(), MAX_OPAQUE_ITEM_BYTES);
        assert!(encrypted.ends_with(marker));
    }
    assert_eq!(input[5]["role"], "user");
}

#[test]
fn completion_backfills_missing_and_previously_unsealed_reasoning_once() {
    let mut decoder = Decoder::new(API);
    let first = decoder.push(&sse(json!({
        "type":"response.output_item.done","output_index":0,
        "item":{"type":"reasoning","id":"late","summary":[{"text":"early"}]}
    })));
    let parts = reasonings(&first.events);
    assert_eq!(parts.len(), 1);
    assert!(parts[0].opaque.is_empty());
    let missing = json!({
        "type":"reasoning","id":"missing","encrypted_content":"new!",
        "content":[{"text":"one"},{"text":"two"}]
    });
    let response = decoder.push(&sse(json!({
        "type":"response.completed","response":{"output":[
            {"type":"reasoning","id":"late","encrypted_content":"late!"},
            missing, missing,
            {"type":"reasoning","encrypted_content":""},
            {"type":"compaction","encrypted_content":"other!"}
        ]}
    })));
    assert!(done_of(&response.events).is_some());
    let parts = reasonings(&response.events);
    assert_eq!(parts.len(), 2);
    assert_eq!(
        parts[0].opaque,
        context_mgmt::encode_opaque_encrypted_content("late!")
    );
    assert_eq!(
        parts[1].opaque,
        context_mgmt::encode_opaque_encrypted_content("new!")
    );
    assert_eq!(parts[1].text, "one\ntwo");
    assert!(parts[1].summary.is_empty());
}

#[test]
fn completion_deduplicates_by_id_index_or_unkeyed_ciphertext() {
    let mut decoder = Decoder::new(API);
    let by_id = json!({"type":"reasoning","id":"r","encrypted_content":"id!"});
    let by_index = json!({"type":"reasoning","encrypted_content":"index!"});
    let unkeyed = json!({"type":"reasoning","encrypted_content":"raw!"});
    for frame in [
        json!({"type":"response.output_item.done","item":by_id}),
        json!({"type":"response.output_item.done","output_index":1,"item":by_index}),
        json!({"type":"response.output_item.done","item":unkeyed}),
    ] {
        assert_eq!(reasonings(&decoder.push(&sse(frame)).events).len(), 1);
    }
    let response = decoder.push(&sse(json!({
        "type":"response.completed","response":{"output":[by_id, by_index, unkeyed]}
    })));
    assert!(done_of(&response.events).is_some());
    assert!(reasonings(&response.events).is_empty());
}

#[test]
fn completion_deduplicates_large_unkeyed_ciphertext_even_when_an_id_arrives_late() {
    let mut decoder = Decoder::new(API);
    let encrypted = "sealed!".repeat(32 * 1024);
    let first = decoder.push(&sse(json!({
        "type":"response.output_item.done",
        "item":{"type":"reasoning","encrypted_content":encrypted}
    })));
    assert_eq!(reasonings(&first.events).len(), 1);
    let response = decoder.push(&sse(json!({
        "type":"response.completed","response":{"output":[
            {"type":"reasoning","id":"rs_late","encrypted_content":encrypted}
        ]}
    })));
    assert!(done_of(&response.events).is_some());
    assert!(reasonings(&response.events).is_empty());
}

#[test]
fn compaction_replays_only_in_its_realm_even_without_reasoning_preservation() {
    let item = json!({"type":"compaction","encrypted_content":"sealed!"});
    let realm = super::realm(API).unwrap();
    let events = [context_mgmt::compaction_event(&item, &realm).unwrap()];
    let own = json!({"reasoning":reasonings(&events)[0]});
    let mut foreign = own.clone();
    foreign["reasoning"]["realm"] = json!("foreign");
    let sealed = json!({"reasoning":{"realm":realm,"opaque":"+/8="}});
    for settings in [json!({}), json!({"preserve_reasoning":false})] {
        assert_eq!(
            replay_input(json!([own, foreign, sealed]), settings),
            json!([item])
        );
    }
}
