//! Automatic prompt caching, the capability metadata, and preserved thinking going out verbatim.

use super::*;

use serde_json::{Value, json};

use crate::test_support::{body_of, body_text, encoded_with, header};
use crate::types;

const REALM: &str = "anthropic-messages@https://api.anthropic.com";
const BASE: &str = "https://api.anthropic.com";
// Each signature/data as the provider sent it, and its opaque: the same string in standard base64.
const SIG_ONE: &str = "EqQBCkYIBRgCKkB+/sig_one==";
const SIG_ONE_OPAQUE: &str = "RXFRQkNrWUlCUmdDS2tCKy9zaWdfb25lPT0=";
const SIG_TWO: &str = "ErUBCkYIBRgCKkB+/sig_two";
const SIG_TWO_OPAQUE: &str = "RXJVQkNrWUlCUmdDS2tCKy9zaWdfdHdv";
const REDACTED: &str = "EmwKAhgBEgy+/redacted==";
const REDACTED_OPAQUE: &str = "RW13S0FoZ0JFZ3krL3JlZGFjdGVkPT0=";

fn encoded(value: Value) -> types::EncodeResponse {
    let response = encoded_with(value, BASE, encode);
    assert!(response.error.as_ref().is_none(), "{:?}", response.error);
    response
}

fn beta(encoded: &types::EncodeResponse) -> Option<String> {
    header(encoded, "anthropic-beta").map(str::to_string)
}

fn cached_request(settings: Value) -> Value {
    json!({
        "modelRef": "anthropic/claude-sonnet-4-5",
        "blocks": [{"id": "sys", "order": 0, "content": "system"}],
        "tools": [{"name": "read", "inputSchema": r#"{"type":"object","properties":{}}"#}],
        "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
        "settings": settings,
    })
}

#[test]
fn capabilities_name_automatic_caching_and_immutable_preserved_thinking() {
    let caps = capabilities();
    assert_eq!(caps, CAPABILITIES);
    assert!(caps.supports_automatic_caching);
    assert!(caps.preserved_thinking_immutable);
    assert!(caps.requires_native_compaction_with_preserved_thinking);
}

#[test]
fn automatic_caching_puts_one_short_cache_control_at_the_top_and_none_on_blocks() {
    let encoded = encoded(cached_request(json!({"prompt_cache_mode": "automatic"})));
    let text = body_text(&encoded);
    assert_eq!(text.matches("cache_control").count(), 1, "{text}");
    let body = body_of(&encoded);
    assert_eq!(body["cache_control"], json!({"type": "ephemeral"}));
    assert!(body["system"][0].get("cache_control").is_none(), "{body}");
    assert!(body["tools"][0].get("cache_control").is_none(), "{body}");
    assert!(
        body["messages"][0]["content"][0]
            .get("cache_control")
            .is_none(),
        "{body}"
    );
    assert_eq!(beta(&encoded), None);
}

#[test]
fn automatic_caching_with_1h_retention_sends_the_ttl_and_the_beta() {
    let encoded = encoded(cached_request(
        json!({"automatic_caching": true, "cache_retention": "long"}),
    ));
    assert_eq!(body_text(&encoded).matches("cache_control").count(), 1);
    assert_eq!(
        body_of(&encoded)["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert!(beta(&encoded).is_some_and(|b| b.contains(replay::ANTHROPIC_EXTENDED_CACHE_TTL_BETA)));
}

#[test]
fn automatic_caching_disabled_by_retention_none_sends_no_cache_control() {
    for settings in [
        json!({"prompt_cache_mode": "automatic", "disable_prompt_cache_writes": true}),
        json!({"automatic_caching": true, "cache_retention": "none"}),
    ] {
        let encoded = encoded(cached_request(settings.clone()));
        let text = body_text(&encoded);
        assert!(!text.contains("cache_control"), "{settings}: {text}");
        assert_eq!(beta(&encoded), None, "{settings}");
    }
}

#[test]
fn explicit_or_unset_mode_keeps_the_explicit_breakpoints() {
    for settings in [
        json!({}),
        json!({"prompt_cache_mode": "explicit"}),
        json!({"automatic_caching": false}),
    ] {
        let encoded = encoded(cached_request(settings.clone()));
        let body = body_of(&encoded);
        assert!(body.get("cache_control").is_none(), "{settings}: {body}");
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral"}),
            "{settings}"
        );
        assert_eq!(
            body["tools"][0]["cache_control"],
            json!({"type": "ephemeral"}),
            "{settings}"
        );
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral"}),
            "{settings}"
        );
    }
}

#[test]
fn signed_and_redacted_thinking_replay_verbatim_in_order() {
    let thought_one = "  First, I'll read the file.\n\n\tThen   check it.  \n";
    let thought_two = "\nSecond pass:\r\n  - keep spacing  ";
    let encoded = encoded(json!({
        "modelRef": "anthropic/claude-sonnet-4-5",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [
                {"reasoning": {"text": thought_one, "realm": REALM, "opaque": SIG_ONE_OPAQUE}},
                {"reasoning": {"realm": REALM, "opaque": REDACTED_OPAQUE}},
                {"reasoning": {"text": thought_two, "realm": REALM, "opaque": SIG_TWO_OPAQUE}},
                {"text": "done"}
            ]}
        ]
    }));
    let body = body_of(&encoded);
    let blocks = body["messages"][1]["content"]
        .as_array()
        .expect("assistant blocks");
    assert_eq!(
        blocks[0],
        json!({"type": "thinking", "thinking": thought_one, "signature": SIG_ONE})
    );
    assert_eq!(
        blocks[1],
        json!({"type": "redacted_thinking", "data": REDACTED})
    );
    assert_eq!(
        blocks[2],
        json!({"type": "thinking", "thinking": thought_two, "signature": SIG_TWO})
    );
    assert_eq!(blocks[3]["type"], "text");
    // The raw body carries each value exactly as JSON writes the original string: nothing trimmed or rewritten.
    let text = body_text(&encoded);
    for value in [thought_one, thought_two, SIG_ONE, SIG_TWO, REDACTED] {
        assert!(
            text.contains(&serde_json::to_string(value).unwrap()),
            "{value:?} in {text}"
        );
    }
    assert_eq!(validate_preserved_thinking_blocks(&body), Ok(()));
}

#[test]
fn validation_refuses_an_unsigned_thinking_block_or_an_empty_redacted_one() {
    let unsigned = json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}]}]});
    assert!(
        validate_preserved_thinking_blocks(&unsigned)
            .unwrap_err()
            .contains("signature")
    );
    let blank = json!({"messages": [{"role": "assistant", "content": [
        {"type": "thinking", "thinking": "x", "signature": "s"},
        {"type": "redacted_thinking", "data": ""}
    ]}]});
    let error = validate_preserved_thinking_blocks(&blank).unwrap_err();
    assert!(
        error.contains("messages[0].content[1]") && error.contains("data"),
        "{error}"
    );
    let signed = json!({"messages": [{"role": "assistant", "content": [
        {"type": "thinking", "thinking": "x", "signature": "s"},
        {"type": "redacted_thinking", "data": "d"},
        {"type": "text", "text": "t"}
    ]}]});
    assert_eq!(validate_preserved_thinking_blocks(&signed), Ok(()));
    assert_eq!(validate_preserved_thinking_blocks(&json!({})), Ok(()));
}

const EMPTY_SCHEMA: &str = r#"{"type":"object","properties":{}}"#;

fn tool_breakpoints(body: &Value) -> Vec<Option<Value>> {
    body["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .map(|tool| tool.get("cache_control").cloned())
        .collect()
}

/// A `defer_loading: true` tool never carries `cache_control` (Anthropic answers HTTP 400): the tools
/// breakpoint goes on the last non-deferred tool, with every tool deferred there is none, and the
/// deferred placeholder never carries one.
#[test]
fn deferred_tools_never_carry_cache_control() {
    const EPHEMERAL: &str = r#"{"type":"ephemeral"}"#;
    let written = |tools: &[Value], placeholder: bool| {
        let tools: Vec<&Value> = tools.iter().collect();
        let mut text = String::new();
        let emitted = super::encode::write_tools(&mut text, &tools, Some(EPHEMERAL), placeholder);
        let tools: Value = serde_json::from_str(&text).expect("a JSON array");
        (emitted, tool_breakpoints(&json!({ "tools": tools })))
    };
    let read = json!({"name": "read", "inputSchema": EMPTY_SCHEMA});
    let search = json!({"name": "search", "inputSchema": EMPTY_SCHEMA, "defer_loading": true});
    let fetch = json!({"name": "fetch", "inputSchema": EMPTY_SCHEMA, "deferLoading": true});
    let ephemeral = Some(json!({"type": "ephemeral"}));

    assert_eq!(
        written(&[read.clone(), search.clone(), fetch.clone()], false),
        (true, vec![ephemeral.clone(), None, None])
    );
    assert_eq!(
        written(&[search.clone(), fetch.clone()], false),
        (false, vec![None, None])
    );
    assert_eq!(
        written(std::slice::from_ref(&read), true),
        (true, vec![ephemeral, None])
    );

    assert!(!super::blocks::tool_spec_with(&search, Some(EPHEMERAL)).contains("cache_control"));
    assert!(!super::blocks::deferred_tool_placeholder_spec().contains("cache_control"));
}

/// A burst of 24 tool results in the tail message keeps the previous turn's tail anchored and moves
/// the tail breakpoint inside the provider's 20-block lookback, two conversation breakpoints in all.
#[test]
fn a_24_tool_result_burst_keeps_the_tail_breakpoint_within_the_lookback() {
    let calls: Vec<Value> = (0..24)
        .map(|at| json!({"id": format!("c{at}"), "name": "exec", "arguments": "{}"}))
        .collect();
    let mut steps = vec![
        json!({"kind": "STEP_KIND_USER", "parts": [{"text": "run them all"}]}),
        json!({"kind": "STEP_KIND_AGENT", "toolCalls": calls}),
    ];
    steps.extend((0..24).map(|at| {
        json!({"kind": "STEP_KIND_TOOL", "toolCallId": format!("c{at}"), "parts": [{"text": "ok"}]})
    }));
    let body = body_of(&encoded(json!({
        "modelRef": "anthropic/claude-sonnet-4-5",
        "tools": [{"name": "exec", "inputSchema": EMPTY_SCHEMA}],
        "steps": steps,
    })));
    let messages = body["messages"].as_array().expect("messages");
    let marked: Vec<(usize, usize)> = messages
        .iter()
        .enumerate()
        .flat_map(|(at, message)| {
            message["content"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .filter(|(_, block)| block.get("cache_control").is_some())
                .map(move |(block, _)| (at, block))
        })
        .collect();
    assert_eq!(marked.len(), 2, "two conversation breakpoints: {body}");
    let (earlier, earlier_block) = marked[0];
    assert_eq!(
        messages[earlier]["content"][earlier_block]["type"],
        json!("tool_use"),
        "the pre-burst prefix stays anchored: {body}"
    );
    assert_eq!(earlier_block, 23);
    let (tail, tail_block) = marked[1];
    assert_eq!(tail, messages.len() - 1);
    assert_eq!(messages[tail]["content"].as_array().map(Vec::len), Some(24));
    assert!(
        tail_block < super::blocks::ANTHROPIC_CACHE_LOOKBACK_BLOCKS,
        "tail breakpoint at {tail_block}: {body}"
    );
    assert_eq!(tail_block, 19);
}

/// With no earlier message, a burst tail keeps its own breakpoint and adds one inside the lookback.
#[test]
fn a_lone_burst_message_also_marks_a_block_within_the_lookback() {
    let blocks: Vec<Value> = (0..24)
        .map(|at| json!({"type": "tool_result", "tool_use_id": format!("c{at}"), "content": "ok"}))
        .collect();
    let mut messages = vec![json!({"role": "user", "content": blocks})];
    assert!(super::blocks::mark_conversation_breakpoints_with(
        &mut messages,
        CacheRetention::Short
    ));
    let marked: Vec<usize> = messages[0]["content"]
        .as_array()
        .expect("content")
        .iter()
        .enumerate()
        .filter(|(_, block)| block.get("cache_control").is_some())
        .map(|(at, _)| at)
        .collect();
    assert_eq!(marked, vec![19, 23]);
}

fn system_cache_control(settings: Value) -> Option<Value> {
    body_of(&encoded(cached_request(settings)))["system"][0]
        .get("cache_control")
        .cloned()
}

/// Adaptive TTL: `prompt_cache_ttl` picks 5m or 1h; a machine-paced cadence (`machine_paced` or
/// `turn_pacing`) defaults to 5m even when 1h is asked for, unless `machine_paced_prompt_cache_ttl`
/// says otherwise; disabling wins over both, and legacy Bedrock still downgrades 1h to 5m.
#[test]
fn prompt_cache_ttl_and_the_machine_paced_override_pick_the_retention() {
    let short = Some(json!({"type": "ephemeral"}));
    let long = Some(json!({"type": "ephemeral", "ttl": "1h"}));
    let cases = [
        (json!({"prompt_cache_ttl": "1h"}), long.clone()),
        (json!({"promptCacheTtl": "1h"}), long.clone()),
        (json!({"prompt_cache_ttl": "5m"}), short.clone()),
        (
            json!({"extended_prompt_cache_retention": true}),
            long.clone(),
        ),
        (
            json!({"machine_paced": true, "extended_prompt_cache_retention": true}),
            short.clone(),
        ),
        (
            json!({"machinePaced": true, "prompt_cache_ttl": "1h"}),
            short.clone(),
        ),
        (
            json!({"machine_paced": true, "prompt_cache_ttl": "1h", "machine_paced_prompt_cache_ttl": "1h"}),
            long.clone(),
        ),
        (
            json!({"turn_pacing": "machine", "machinePacedPromptCacheTtl": "5m", "prompt_cache_ttl": "1h"}),
            short.clone(),
        ),
        (
            json!({"machine_paced": true, "machine_paced_prompt_cache_ttl": "1h", "cache_retention": "off"}),
            None,
        ),
        (
            json!({"machine_paced": true, "disable_prompt_cache_writes": true}),
            None,
        ),
        (
            json!({"turnPacing": " Machine_Paced ", "extended_prompt_cache_retention": true}),
            short.clone(),
        ),
        (
            json!({"turn_pacing": "human", "prompt_cache_ttl": "1h"}),
            long.clone(),
        ),
        (
            json!({"machine_paced": false, "prompt_cache_ttl": "1h"}),
            long.clone(),
        ),
    ];
    for (settings, expected) in cases {
        assert_eq!(
            system_cache_control(settings.clone()),
            expected,
            "{settings}"
        );
    }
}

/// Cache diagnostics: a previous message id goes out as `diagnostics.previous_message_id`, trimmed,
/// and an empty one sends nothing.
#[test]
fn a_previous_message_id_requests_cache_diagnostics() {
    let body = body_of(&encoded(cached_request(
        json!({"previous_message_id": " msg_01 "}),
    )));
    assert_eq!(
        body["diagnostics"],
        json!({"previous_message_id": "msg_01"})
    );
    let body = body_of(&encoded(cached_request(
        json!({"cache_diagnostics_previous_message_id": "msg_02"}),
    )));
    assert_eq!(
        body["diagnostics"],
        json!({"previous_message_id": "msg_02"})
    );
    let body = body_of(&encoded(cached_request(
        json!({"previous_message_id": "  "}),
    )));
    assert!(body.get("diagnostics").is_none(), "{body}");
}

fn decoded_usage(payloads: &[Value]) -> types::Usage {
    let mut decoder = Decoder::new(REALM);
    let mut events = Vec::new();
    for payload in payloads {
        events.extend(
            decoder
                .push(format!("data: {payload}\n\n").as_bytes())
                .events,
        );
    }
    events
        .into_iter()
        .find_map(|event| match event {
            types::ModelEvent::Usage(usage) => Some(*usage),
            _ => None,
        })
        .expect("a usage event")
}

/// The provider's cache diagnostics land on `Usage.units`, from `message_start` or
/// `message_delta`, and leave the token counts alone.
#[test]
fn cache_diagnostics_decode_into_usage_units() {
    let usage = decoded_usage(&[
        json!({"type": "message_start", "message": {
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 3},
            "diagnostics": {"cache_missed_input_tokens": 1200, "cache_miss_reason": " tools_changed "}
        }}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}}),
        json!({"type": "message_stop"}),
    ]);
    assert_eq!(usage.prompt_tokens, 17);
    assert_eq!(usage.cached_tokens, 4);
    assert_eq!(usage.cache_write_tokens, 3);
    assert_eq!(usage.completion_tokens, 7);
    assert_eq!(usage.units.get("cache_missed_input_tokens"), Some(&1200.0));
    assert_eq!(
        usage.units.get("cache_miss_reason:tools_changed"),
        Some(&1.0)
    );
    assert_eq!(usage.units.len(), 2);

    let usage = decoded_usage(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 10}}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 2}, "diagnostics": {"missed_tokens": 5, "reason": "ttl_expired"}}),
        json!({"type": "message_stop"}),
    ]);
    assert_eq!(usage.units.get("cache_missed_input_tokens"), Some(&5.0));
    assert_eq!(usage.units.get("cache_miss_reason:ttl_expired"), Some(&1.0));

    let usage = decoded_usage(&[
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 10}}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        json!({"type": "message_stop"}),
    ]);
    assert!(usage.units.is_empty());
}

/// A machine-paced override of 1h still downgrades to 5m on a legacy Bedrock model.
#[test]
fn a_machine_paced_one_hour_override_still_downgrades_on_legacy_bedrock() {
    let mut request =
        cached_request(json!({"machine_paced": true, "machine_paced_prompt_cache_ttl": "1h"}));
    request["modelRef"] = json!("anthropic/claude-3-5-sonnet-20241022");
    let request: types::ModelRequest = serde_json::from_value(request).expect("a ModelRequest");
    let response = encode(&request, "https://bedrock-runtime.us-east-1.amazonaws.com");
    assert!(response.error.as_ref().is_none(), "{:?}", response.error);
    assert_eq!(
        body_of(&response)["system"][0].get("cache_control"),
        Some(&json!({"type": "ephemeral"}))
    );
}

/// On `message_start`, a null `message.diagnostics` doesn't shadow the top-level `diagnostics`, and
/// fields split across the two both land: the message's non-null fields win, the rest fall back.
#[test]
fn message_start_diagnostics_merge_the_message_and_top_level_objects() {
    let finish = [
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
        json!({"type": "message_stop"}),
    ];
    let usage = decoded_usage(&[
        json!({"type": "message_start",
            "message": {"usage": {"input_tokens": 10}, "diagnostics": null},
            "diagnostics": {"cache_missed_input_tokens": 6}}),
        finish[0].clone(),
        finish[1].clone(),
    ]);
    assert_eq!(usage.units.get("cache_missed_input_tokens"), Some(&6.0));
    assert_eq!(usage.units.len(), 1);

    let usage = decoded_usage(&[
        json!({"type": "message_start",
            "message": {"usage": {"input_tokens": 10}, "diagnostics": {"cache_miss_reason": "ttl_expired"}},
            "diagnostics": {"cache_missed_input_tokens": 42}}),
        finish[0].clone(),
        finish[1].clone(),
    ]);
    assert_eq!(usage.units.get("cache_missed_input_tokens"), Some(&42.0));
    assert_eq!(usage.units.get("cache_miss_reason:ttl_expired"), Some(&1.0));
    assert_eq!(usage.units.len(), 2);

    let usage = decoded_usage(&[
        json!({"type": "message_start",
            "message": {"usage": {"input_tokens": 10},
                "diagnostics": {"cache_missed_input_tokens": 9, "cache_miss_reason": null}},
            "diagnostics": {"missed_tokens": 3, "cache_miss_reason": "tools_changed"}}),
        finish[0].clone(),
        finish[1].clone(),
    ]);
    assert_eq!(usage.units.get("cache_missed_input_tokens"), Some(&9.0));
    assert_eq!(
        usage.units.get("cache_miss_reason:tools_changed"),
        Some(&1.0)
    );
    assert_eq!(usage.units.len(), 2);
}

/// Cross-provider failover: an assistant turn written by another wire (foreign realm, signed or
/// redacted, empty text or not) drops its thinking cleanly, while this realm's signed and
/// redacted blocks, the text and the tool calls survive and the body validates.
#[test]
fn foreign_reasoning_drops_on_failover_and_same_realm_reasoning_replays() {
    let encoded = encoded(json!({
        "modelRef": "anthropic/claude-sonnet-4-5",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [
                {"reasoning": {"text": "foreign openai thought", "realm": "openai-chat@https://api.openai.com", "opaque": "b3BhcXVl"}},
                {"reasoning": {"text": "", "realm": "openai-chat@https://api.deepseek.com", "opaque": "cmVkYWN0ZWQ="}},
                {"reasoning": {"text": "", "realm": "google@https://generativelanguage.googleapis.com", "opaque": "cmVkYWN0ZWQ="}},
                {"reasoning": {"text": "ours", "realm": REALM, "opaque": SIG_ONE_OPAQUE}},
                {"reasoning": {"realm": REALM, "opaque": REDACTED_OPAQUE}},
                {"text": "done"}
            ], "toolCalls": [{"id": "toolu_1", "name": "exec", "arguments": "{\"command\":\"ls\"}"}]}
        ]
    }));
    let body = body_of(&encoded);
    let blocks = body["messages"][1]["content"]
        .as_array()
        .expect("assistant blocks");
    assert_eq!(blocks.len(), 4, "{blocks:?}");
    assert_eq!(
        blocks[0],
        json!({"type": "thinking", "thinking": "ours", "signature": SIG_ONE})
    );
    assert_eq!(
        blocks[1],
        json!({"type": "redacted_thinking", "data": REDACTED})
    );
    assert_eq!(blocks[2], json!({"type": "text", "text": "done"}));
    assert_eq!(blocks[3]["type"], json!("tool_use"));
    assert_eq!(blocks[3]["id"], json!("toolu_1"));
    let text = body_text(&encoded);
    assert!(!text.contains("foreign openai thought"), "{text}");
    assert_eq!(validate_preserved_thinking_blocks(&body), Ok(()));
}

/// The encode path fails closed: a same-realm thinking block with no signature to replay never
/// reaches the Anthropic wire, as an in-band encode error naming the block.
#[test]
fn encode_refuses_an_unsigned_same_realm_thinking_block() {
    let response = encoded_with(
        json!({
            "modelRef": "anthropic/claude-sonnet-4-5",
            "steps": [
                {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
                {"kind": "STEP_KIND_AGENT", "parts": [
                    {"reasoning": {"text": "unsigned", "realm": REALM}},
                    {"text": "done"}
                ]}
            ]
        }),
        BASE,
        encode,
    );
    let error = response.error.as_ref().expect("an encode error");
    assert!(error.message.contains("signature"), "{}", error.message);
}

#[path = "thinking_hardening_tests.rs"]
mod thinking_hardening_tests;
