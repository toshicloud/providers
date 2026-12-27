use serde_json::{Value, json};

use crate::types;
use crate::{anthropic_messages, google, openai_chat, openai_responses};

use super::*;

fn model_request(value: Value) -> types::ModelRequest {
    serde_json::from_value(value).expect("valid ModelRequest JSON")
}

#[test]
fn anthropic_attaches_beta_and_prefix_binding_and_retries_400() {
    let realm = anthropic_messages::realm("https://api.anthropic.com").unwrap();
    let req = model_request(json!({
        "modelRef": "anthropic/claude-5",
        "settings": {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "turn 1"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [
                    {"reasoning": {"text": "old thought", "realm": realm, "opaque": "c2lnLTE="}},
                    {"text": "ans 1"}
                ]
            },
            {"kind": "STEP_KIND_USER", "parts": [{"text": "turn 2"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [
                    {"reasoning": {"text": "active thought", "realm": realm, "opaque": "c2lnLTI="}}
                ],
                "toolCalls": [{"id": "c1", "name": "exec", "arguments": "{\"command\":\"ls\"}"}]
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "ok"}]}
        ]
    }));

    let encoded = anthropic_messages::encode(&req, "https://api.anthropic.com");
    let http = encoded.request.as_ref().expect("encoded request");
    assert!(
        http.headers
            .iter()
            .any(|h| h.name == "anthropic-beta" && h.value == ANTHROPIC_THINKING_BINDING_BETA),
        "expected anthropic-beta header"
    );
    let body: Value = serde_json::from_slice(&http.body).expect("json body");
    assert_eq!(
        body["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        ANTHROPIC_PREFIX_MISMATCH_DROP_BLOCK
    );

    assert!(is_anthropic_thinking_binding_400(
        400,
        br#"{"type":"error","error":{"type":"invalid_request_error","message":"Invalid signature in thinking block: bound to a different conversation"}}"#
    ));
    let retried =
        strip_non_active_thinking_blocks(&http.body).expect("should produce stateless retry");
    let retried_body: Value = serde_json::from_slice(&retried).expect("retried json");
    let old_assistant = retried_body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(old_assistant.len(), 1);
    assert_eq!(old_assistant[0]["type"], "text");
    let active_assistant = retried_body["messages"][3]["content"].as_array().unwrap();
    assert_eq!(active_assistant[0]["type"], "thinking");
}

#[test]
fn openai_responses_drops_dangling_reasoning_on_max_tokens_and_avoids_double_counting() {
    let realm = openai_responses::realm("https://api.openai.com/v1").unwrap();
    let req = model_request(json!({
        "modelRef": "openai/gpt-5",
        "settings": {"preserve_reasoning": true, "store": false},
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "run"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "pluginState": {"replay": {"stop_reason": "STOP_REASON_MAX_TOKENS"}},
                "parts": [
                    {"reasoning": {"summary": "plan", "realm": realm, "opaque": "ZW5j"}}
                ],
                "toolCalls": [
                    {"id": "fc_1", "name": "exec", "arguments": "{\"command\":\"cargo"}
                ]
            }
        ]
    }));
    let encoded = openai_responses::encode(&req, "https://api.openai.com/v1");
    let http = encoded.request.as_ref().expect("encoded request");
    let body: Value = serde_json::from_slice(&http.body).expect("json body");
    let input = body["input"].as_array().unwrap();
    assert_eq!(
        input.len(),
        1,
        "truncated call and its dangling reasoning item must both be dropped"
    );

    let usage = types::Usage {
        prompt_tokens: 1200,
        completion_tokens: 500,
        reasoning_tokens: 350,
        ..Default::default()
    };
    assert_eq!(openai_responses::effective_total_tokens(&usage), 1700);
}

#[test]
fn google_parallel_batch_signature_first_only_and_cross_model_skip_validator() {
    let realm = google::realm("https://generativelanguage.googleapis.com/v1beta").unwrap();
    let req = model_request(json!({
        "modelRef": "google/gemini-3-pro",
        "steps": [
            {
                "kind": "STEP_KIND_AGENT",
                "toolCalls": [
                    {"id": "c1", "name": "a", "arguments": "{}", "realm": realm, "opaque": "c2lnLTE="},
                    {"id": "c2", "name": "b", "arguments": "{}", "realm": realm, "opaque": "c2lnLTI="}
                ]
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "r1"}]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c2", "parts": [{"text": "r2"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "toolCalls": [
                    {"id": "c3", "name": "a", "arguments": "{}", "realm": "anthropic-messages@https://api.anthropic.com", "opaque": "eA=="},
                    {"id": "c4", "name": "b", "arguments": "{}", "realm": "anthropic-messages@https://api.anthropic.com", "opaque": "eQ=="}
                ]
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c3", "parts": [{"text": "r3"}]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c4", "parts": [{"text": "r4"}]}
        ]
    }));
    let encoded = google::encode(&req, "https://generativelanguage.googleapis.com/v1beta");
    let http = encoded.request.as_ref().expect("encoded request");
    let body: Value = serde_json::from_slice(&http.body).expect("json body");
    let batch1 = body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(batch1[0]["thoughtSignature"], "sig-1");
    assert!(
        batch1[1].get("thoughtSignature").is_none(),
        "sibling must not carry thoughtSignature"
    );

    let batch2 = body["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(
        batch2[0]["thoughtSignature"],
        GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR
    );
    assert!(
        batch2[1].get("thoughtSignature").is_none(),
        "sibling must not carry skip validator"
    );
}

#[test]
fn deepseek_emits_reasoning_after_last_user_and_strips_before_last_user() {
    let realm = openai_chat::realm("https://api.deepseek.com/v1").unwrap();
    let req = model_request(json!({
        "modelRef": "deepseek/deepseek-reasoner",
        "settings": {"reasoning_policy": "retain_within_turn_tools"},
        "tools": [{"name": "exec", "description": "run", "inputSchema": "{\"type\":\"object\"}"}],
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "first"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [
                    {"reasoning": {"text": "old thought", "realm": realm}},
                    {"text": "first reply"}
                ]
            },
            {"kind": "STEP_KIND_USER", "parts": [{"text": "second"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [
                    {"reasoning": {"text": "active loop thought", "realm": realm}}
                ],
                "toolCalls": [{"id": "c1", "name": "exec", "arguments": "{}"}]
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "done"}]}
        ]
    }));
    let encoded = openai_chat::encode(&req, "https://api.deepseek.com/v1");
    let http = encoded.request.as_ref().expect("encoded request");
    let body: Value = serde_json::from_slice(&http.body).expect("json body");
    let msgs = body["messages"].as_array().unwrap();
    assert!(
        msgs[1].get("reasoning_content").is_none(),
        "prior turn reasoning must be stripped"
    );
    assert_eq!(msgs[3]["reasoning_content"], "active loop thought");
}

#[test]
fn anthropic_thinking_binding_400_and_strip_non_active() {
    assert!(is_anthropic_thinking_binding_400(
            400,
            br#"{"type":"error","error":{"type":"invalid_request_error","message":"Invalid signature in thinking block: The block is bound to a different conversation"}}"#
        ));
    assert!(!is_anthropic_thinking_binding_400(
        500,
        b"thinking signature"
    ));

    let raw_body = serde_json::to_vec(&json!({
            "model": "claude-5",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "t1"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "old", "signature": "s1"},
                    {"type": "text", "text": "a1"}
                ]},
                {"role": "user", "content": [{"type": "text", "text": "t2"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "active", "signature": "s2"},
                    {"type": "tool_use", "id": "c1", "name": "exec", "input": {}}
                ]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]}
            ]
        }))
        .unwrap();

    let retried = strip_non_active_thinking_blocks(&raw_body).expect("should strip old thinking");
    let parsed: Value = serde_json::from_slice(&retried).unwrap();
    let old_blocks = parsed["messages"][1]["content"].as_array().unwrap();
    assert_eq!(old_blocks.len(), 1);
    assert_eq!(old_blocks[0]["type"], "text");
    let active_blocks = parsed["messages"][3]["content"].as_array().unwrap();
    assert_eq!(active_blocks[0]["type"], "thinking");
    assert!(strip_non_active_thinking_blocks(&retried).is_none());
}

#[test]
fn openai_responses_total_tokens_never_double_counts_reasoning() {
    assert_eq!(openai_responses_total_tokens(1000, 400, 300), 1400);
}

#[test]
fn strip_non_active_thinking_spares_active_turn_when_notes_merged_into_tool_result_and_preserves_tools_order()
 {
    // Construct raw JSON with non-alphabetical key order inside `tools` and `tools` placed last.
    let tools_raw = r#""tools":[{"name":"exec","input_schema":{"type":"object","properties":{"z_arg":{"type":"string"},"a_arg":{"type":"integer"}},"required":["z_arg"]},"description":"run","cache_control":{"type":"ephemeral"}}]"#;
    let messages_raw = serde_json::to_string(&json!([
        {"role": "user", "content": [{"type": "text", "text": "t1"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "stale", "signature": "s1"},
            {"type": "text", "text": "a1"}
        ]},
        {"role": "user", "content": [{"type": "text", "text": "t2"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "active", "signature": "s2"},
            {"type": "tool_use", "id": "c1", "name": "exec", "input": {"z_arg": "ls"}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "ok"},
            {"type": "text", "text": "<context_usage>used=10%</context_usage>"}
        ]}
    ]))
    .unwrap();
    let raw_body = format!(
        r#"{{"model":"claude-5","max_tokens":4096,"messages":{messages_raw},"stream":true,"thinking":{{"type":"enabled","budget_tokens":2048}},{tools_raw}}}"#
    );

    let retried = strip_non_active_thinking_blocks(raw_body.as_bytes())
        .expect("should strip stale thinking from turn 1");
    let retried_text = String::from_utf8(retried.clone()).expect("valid utf-8");
    assert!(
        retried_text.ends_with(&format!(",{tools_raw}}}")),
        "tools key order and trailing position must stay byte-for-byte identical: {retried_text}"
    );

    let parsed: Value = serde_json::from_slice(&retried).unwrap();
    let old_blocks = parsed["messages"][1]["content"].as_array().unwrap();
    assert_eq!(old_blocks.len(), 1);
    assert_eq!(old_blocks[0]["type"], "text");
    let active_blocks = parsed["messages"][3]["content"].as_array().unwrap();
    assert_eq!(active_blocks[0]["type"], "thinking");
    assert_eq!(active_blocks[0]["thinking"], "active");

    // Second pass must find nothing else to strip (never strips active turn!).
    assert!(strip_non_active_thinking_blocks(&retried).is_none());
}

#[test]
fn prompt_cache_key_clamps_unicode_to_64_chars() {
    assert_eq!(clamp_prompt_cache_key("   "), None);
    let long_unicode = "é".repeat(80);
    let clamped = clamp_prompt_cache_key(&long_unicode).expect("clamped");
    assert_eq!(clamped.chars().count(), MAX_PROMPT_CACHE_KEY_CHARS);
    assert!(long_unicode.starts_with(&clamped));
}

fn body_for(encoded: types::EncodeResponse) -> Value {
    crate::test_support::body_of(&encoded)
}

/// A turn whose one call is closed as `status`, then steered.
fn steered_call(arguments: &str, status: &str, plugin_state: Value) -> Value {
    json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "run"}]},
        {
            "kind": "STEP_KIND_AGENT",
            "pluginState": plugin_state,
            "parts": [{"text": "on it"}],
            "toolCalls": [{"id": "c1", "name": "exec", "arguments": arguments}]
        },
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "status": status, "parts": [{"text": "closed"}]},
        {"kind": "STEP_KIND_USER", "parts": [{"text": "steer"}]}
    ])
}

/// The body each wire encodes for `steps`, by wire name.
fn every_wire(steps: &Value) -> Vec<(&'static str, String)> {
    let request = |model: &str, settings: Value| {
        model_request(json!({"modelRef": model, "settings": settings, "steps": steps}))
    };
    let gemini = "https://generativelanguage.googleapis.com/v1beta";
    [
        (
            "responses",
            openai_responses::encode(
                &request("openai/gpt-5", json!({})),
                "https://api.openai.com/v1",
            ),
        ),
        (
            "chat",
            openai_chat::encode(
                &request("openai/gpt-4o", json!({})),
                "https://api.openai.com/v1",
            ),
        ),
        (
            "anthropic",
            anthropic_messages::encode(
                &request("anthropic/claude-5", json!({})),
                "https://api.anthropic.com",
            ),
        ),
        (
            "google",
            google::encode(&request("google/gemini-2.5-pro", json!({})), gemini),
        ),
        (
            "interactions",
            google::encode(
                &request("google/gemini-2.5-pro", json!({"api_mode": "interactions"})),
                gemini,
            ),
        ),
    ]
    .into_iter()
    .map(|(wire, encoded)| (wire, body_for(encoded).to_string()))
    .collect()
}

#[test]
fn a_cut_call_is_dropped_with_its_result_on_any_interrupted_step() {
    let none = json!({});
    let stopped = |reason: &str| json!({"replay": {"stop_reason": reason}});
    for (status, state) in [
        ("TASK_STATE_CANCELLED", none.clone()),
        ("TASK_STATE_INCOMPLETE_INPUT", none),
        ("TASK_STATE_FAILED", stopped("STOP_REASON_CANCELLED")),
        ("TASK_STATE_FAILED", stopped("interrupted")),
        ("TASK_STATE_FAILED", stopped("incomplete")),
        ("TASK_STATE_FAILED", stopped("max_tokens")),
    ] {
        for arguments in [r#"{"command":"cargo"#, "[1]", "not json"] {
            for (wire, body) in every_wire(&steered_call(arguments, status, state.clone())) {
                assert!(
                    !body.contains("c1") && !body.contains("closed"),
                    "{wire} {status} {state}: {body}"
                );
                assert!(
                    body.contains("on it") && body.contains("steer"),
                    "{wire}: {body}"
                );
            }
        }
        // The harmless twin: a complete call that was cancelled while it ran keeps its result.
        for (wire, body) in every_wire(&steered_call(r#"{"command":"ls"}"#, status, state.clone()))
        {
            assert!(
                body.contains("c1") && body.contains("closed"),
                "{wire} {status} {state}: {body}"
            );
        }
    }
}

#[test]
fn a_cut_call_leaves_its_complete_sibling_paired() {
    let steps = json!([
        {"kind": "STEP_KIND_AGENT", "toolCalls": [
            {"id": "whole", "name": "exec", "arguments": "{\"command\":\"ls\"}"},
            {"id": "cut", "name": "exec", "arguments": "{\"command\":\"ca"}
        ]},
        {"kind": "STEP_KIND_TOOL", "toolCallId": "whole", "status": "TASK_STATE_SUCCEEDED", "parts": [{"text": "ok"}]},
        {"kind": "STEP_KIND_TOOL", "toolCallId": "cut", "status": "TASK_STATE_CANCELLED", "parts": [{"text": "closed"}]}
    ]);
    for (wire, body) in every_wire(&steps) {
        assert_eq!(
            (
                body.matches("\"whole\"").count(),
                body.matches("\"cut\"").count()
            ),
            (2, 0),
            "{wire}: {body}"
        );
    }
}

#[test]
fn openai_responses_drops_reasoning_only_when_a_dropped_call_orphans_it() {
    let realm = openai_responses::realm("https://api.openai.com/v1").unwrap();
    let reasoning = json!({"reasoning": {"summary": "plan", "realm": realm, "opaque": "ZW5j"}});
    let call = json!([{"id": "fc_1", "name": "exec", "arguments": "{}"}]);
    let input = |parts: Value, calls: Value| {
        let body = body_for(openai_responses::encode(
            &model_request(json!({
                "modelRef": "openai/gpt-5",
                "settings": {"preserve_reasoning": true, "store": false},
                "steps": [
                    {"kind": "STEP_KIND_USER", "parts": [{"text": "run"}]},
                    {"kind": "STEP_KIND_AGENT", "parts": parts, "toolCalls": calls},
                    {"kind": "STEP_KIND_USER", "parts": [{"text": "steer"}]}
                ]
            })),
            "https://api.openai.com/v1",
        ));
        body["input"].as_array().unwrap().clone()
    };
    let none = json!([]);
    for (parts, calls, expected) in [
        (json!([reasoning]), &call, vec!["user", "user"]),
        // Only the reasoning after the last output dangles.
        (
            json!([reasoning, {"text": "partial"}, reasoning]),
            &call,
            vec!["user", "reasoning", "assistant", "user"],
        ),
        // The harmless twin: no call was dropped, so sealed reasoning stands alone.
        (json!([reasoning]), &none, vec!["user", "reasoning", "user"]),
    ] {
        let input = input(parts, calls.clone());
        let kinds: Vec<_> = input
            .iter()
            .map(|item| item["type"].as_str().or(item["role"].as_str()).unwrap())
            .collect();
        assert_eq!(kinds, expected, "{input:?}");
    }
}

#[test]
fn a_reused_call_id_pairs_each_call_with_its_own_answer() {
    let call = |arguments: &str| json!({"kind": "STEP_KIND_AGENT", "toolCalls": [{"id": "c1", "name": "exec", "arguments": arguments}]});
    let answer = |status: &str, text: &str| json!({"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "status": status, "parts": [{"text": text}]});
    let whole = r#"{"command":"ls"}"#;
    let cut = json!([
        call(r#"{"command":"ca"#),
        answer("TASK_STATE_CANCELLED", "closed"),
        call(whole),
        answer("TASK_STATE_SUCCEEDED", "listed")
    ]);
    // The first call has no answer of its own: the later one's is not lent to it.
    let unanswered = json!([
        call(r#"{"command":"pwd"}"#),
        call(whole),
        answer("TASK_STATE_SUCCEEDED", "listed")
    ]);
    for steps in [cut, unanswered] {
        for (wire, body) in every_wire(&steps) {
            assert_eq!(body.matches("\"c1\"").count(), 2, "{wire}: {body}");
            assert!(
                body.contains("listed") && !body.contains("closed") && !body.contains("pwd"),
                "{wire}: {body}"
            );
        }
    }
}

#[test]
fn a_cancelled_custom_call_keeps_its_raw_source_and_result() {
    let steps = steered_call(r#"{"code":"print(1"}"#, "TASK_STATE_CANCELLED", json!({}));
    let mut request = json!({
        "modelRef": "openai/gpt-5", "steps": steps,
        "tools": [{"name": "run_code", "inputSchema": "{\"type\":\"object\"}"}]
    });
    request["steps"][1]["toolCalls"][0]["name"] = json!("run_code");
    let body = body_for(openai_responses::encode(
        &model_request(request),
        "https://api.openai.com/v1",
    ));
    assert_eq!(
        (&body["input"][2]["type"], &body["input"][2]["input"]),
        (&json!("custom_tool_call"), &json!("print(1"))
    );
    assert_eq!(body["input"][3]["type"], "custom_tool_call_output");
}

#[test]
fn an_interactions_slice_over_a_cut_call_drops_its_cursor_and_replays_in_full() {
    let body = |arguments: &str| {
        let request = json!({
            "modelRef": "google/gemini-3-pro",
            "settings": {"api_mode": "interactions", "previous_interaction_id": "prior", "previous_interaction_step_offset": 2},
            "steps": steered_call(arguments, "TASK_STATE_CANCELLED", json!({}))
        });
        body_for(google::encode(
            &model_request(request),
            "https://generativelanguage.googleapis.com/v1beta",
        ))
    };
    let cut = body(r#"{"command":"ca"#);
    assert!(cut.get("previous_interaction_id").is_none(), "{cut}");
    assert_eq!(cut["input"][0]["content"][0]["text"], "run");
    let whole = body(r#"{"command":"ls"}"#);
    assert_eq!(whole["previous_interaction_id"], "prior");
    assert_eq!(whole["input"][0]["content"][0]["type"], "function_result");
}
