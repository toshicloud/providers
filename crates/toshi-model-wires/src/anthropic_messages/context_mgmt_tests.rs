//! Request-level context edits must not change prompt breakpoints or leak into stream output.

use super::{Decoder, encode, replay};
use crate::test_support::{
    body_of, calls, done_of, encoded_with, header, http, reasonings, sse, texts, thinking_text,
};
use crate::types;
use serde_json::{Value, json};

fn encoded(settings: Value) -> types::EncodeResponse {
    encoded_with(
        json!({
            "modelRef": "anthropic/claude-sonnet-4-5",
            "blocks": [{"id":"sys","order":0,"content":"system"}],
            "tools": [{"name":"read","inputSchema":r#"{"type":"object","properties":{}}"#}],
            "steps": [{"kind":"STEP_KIND_USER","parts":[{"text":"hi"}]}],
            "settings": settings,
        }),
        "https://api.anthropic.com",
        encode,
    )
}

#[test]
fn absent_empty_or_invalid_edits_leave_body_and_headers_unchanged() {
    let baseline = encoded(json!({}));
    assert!(body_of(&baseline).get("context_management").is_none());
    assert_eq!(header(&baseline, "anthropic-beta"), None);
    for cm in [
        json!({}),
        json!({"edits":[]}),
        json!({"clear_tool_uses":false,"server_compaction":false}),
        json!({"edits":{},"server_compaction":true}),
        json!({"edits":[{"type":"clear_thinking_20251015"},null]}),
        json!({"edits":[{"type":"unknown"}],"clear_tool_uses":true}),
        json!({"edits":[{"type":"compact_20260904","trigger":{"value":0}}]}),
        json!({"edits":[{"type":"clear_tool_uses_20250919","trigger":{"value":-1}}]}),
        json!({"edits":[{"type":"clear_tool_uses_20250919","trigger":{"value":20000.5}}]}),
        json!({"clear_tool_uses":{"trigger":{"type":"input_tokens"}}}),
        json!({"clear_tool_uses":{"trigger":20000}}),
        json!({"clear_tool_uses":{"clear_at_least":{"value":0}}}),
        json!({"clear_tool_uses":{"clear_at_least":{"value":1.5}}}),
        json!({"clear_tool_uses":{"clear_at_least":{}},"server_compaction":true}),
        json!({"clear_thinking":{"keep":{"value":-1}}}),
        json!({"clear_thinking":{"keep":{"type":"thinking_turns"}}}),
        json!({"clear_thinking":{"keep":{"value":1.5}}}),
        json!({"clear_thinking":{"keep":"some"}}),
        json!({"clear_thinking":{"keep":false}}),
        json!({"server_compaction":{"trigger":{"value":"100"}}}),
        json!({"edits":[{"type":"compact_20260112","trigger":{"value":0}}]}),
        json!({"edits":[{"type":"compact_20260112","trigger":{"value":150000}}]}),
        json!({"compact_20260112":{"trigger":{"value":150000}}}),
        json!({"edits":[{"type":"compact_20260112","trigger":{"type":"input_tokens","value":100.5}}]}),
        json!({"edits":[{"type":"compact_20260112","trigger":{"type":"chars","value":1000}}]}),
        json!({"edits":[{"type":"compact_20260112","pause_after_compaction":"yes"}]}),
        json!({"edits":[{"type":"compact_20260112","instructions":42}]}),
        json!({"edits":[{"type":"compact_20260904"},{"type":"compact_20260112"}]}),
        json!({"server_compaction":true,"compact_20260112":true}),
        json!({"compact_20260112":false}),
    ] {
        let response = encoded(json!({"context_management":cm}));
        assert_eq!(http(&response).body, http(&baseline).body, "{cm}");
        assert_eq!(http(&response).headers, http(&baseline).headers, "{cm}");
    }
}

#[test]
fn whole_float_trigger_is_encoded_as_an_integer() {
    let response = encoded(json!({"context_management":{
        "clear_tool_uses":{"trigger":{"type":"input_tokens","value":20000.0}},
    }}));
    assert_eq!(
        body_of(&response)["context_management"]["edits"][0]["trigger"],
        json!({"type":"input_tokens","value":20000})
    );
}

#[test]
fn explicit_edits_merge_with_existing_betas_and_preserve_prompt_breakpoints() {
    let mut settings = json!({
        "thinking":{"type":"enabled","budget_tokens":1024},
        "inline_tools":true,
        "cache_retention":"long",
    });
    let baseline = body_of(&encoded(settings.clone()));
    let cm = json!({"edits":[
        {"type":"clear_tool_uses_20250919","trigger":{"type":"input_tokens","value":20000},
            "clear_at_least":{"type":"input_tokens","value":1000}},
        {"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":0}},
        {"type":"compact_20260904","trigger":{"type":"input_tokens","value":100000}},
    ]});
    settings["context_management"] = cm.clone();
    let response = encoded(settings);
    let body = body_of(&response);
    assert_eq!(body["context_management"], cm);
    let expected = [
        replay::ANTHROPIC_THINKING_BINDING_BETA,
        replay::ANTHROPIC_EXTENDED_CACHE_TTL_BETA,
        replay::ANTHROPIC_INLINE_TOOLS_BETA,
        "context-management-2025-06-27",
        "compact-2026-09-04",
    ]
    .join(",");
    assert_eq!(header(&response, "anthropic-beta"), Some(expected.as_str()));
    for key in ["system", "tools", "messages"] {
        assert_eq!(body[key], baseline[key], "{key}");
        assert!(body[key].to_string().contains("\"cache_control\""), "{key}");
    }
}

#[test]
fn convenience_edits_set_wire_types_and_only_enable_the_required_betas() {
    let response = encoded(json!({"context_management":{
        "clear_tool_uses":true,
        "clear_thinking":{"type":"ignored","keep":{"type":"thinking_turns","value":2}},
        "server_compaction":true,
    }}));
    assert_eq!(
        body_of(&response)["context_management"],
        json!({"edits":[
            {"type":"clear_tool_uses_20250919"},
            {"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":2}},
            {"type":"compact_20260904"},
        ]})
    );
    assert_eq!(
        header(&response, "anthropic-beta"),
        Some("context-management-2025-06-27,compact-2026-09-04")
    );

    let compact = encoded(json!({"context_management":{"server_compaction":true}}));
    assert_eq!(
        header(&compact, "anthropic-beta"),
        Some("compact-2026-09-04")
    );
    let clear = encoded(json!({"context_management":{
        "edits":[{"type":"clear_thinking_20251015","keep":"all"}],
        "clear_thinking":true,
        "clear_tool_uses":true,
    }}));
    assert_eq!(
        header(&clear, "anthropic-beta"),
        Some("context-management-2025-06-27")
    );
    assert_eq!(
        body_of(&clear)["context_management"],
        json!({"edits":[
            {"type":"clear_thinking_20251015","keep":"all"},
            {"type":"clear_tool_uses_20250919"},
        ]})
    );
}

#[test]
fn streamed_compaction_leaves_thinking_text_and_tool_indices_intact() {
    let mut decoder = Decoder::new("anthropic-messages@https://api.anthropic.com");
    let mut events = Vec::new();
    for frame in [
        json!({"type":"message_start","message":{}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"compaction","content":null}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"compaction_delta","content":"summary"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"answer"}}),
        json!({"type":"content_block_stop","index":2}),
        json!({"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"t","name":"read"}}),
        json!({"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":r#"{"n":1}"#}}),
        json!({"type":"content_block_stop","index":3}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}),
        json!({"type":"message_stop"}),
    ] {
        let compaction = frame["index"] == 1;
        let stopping = frame["type"] == "content_block_stop";
        let response = decoder.push(&sse(frame));
        assert!(response.error.as_ref().is_none(), "{:?}", response.error);
        if compaction {
            if stopping {
                assert_eq!(reasonings(&response.events).len(), 1);
            } else {
                assert!(response.events.is_empty());
            }
        }
        events.extend(response.events);
    }
    assert!(decoder.finish().error.as_ref().is_none());
    assert!(done_of(&events).is_some());
    assert_eq!(thinking_text(&events), "plan");
    let reasoning = reasonings(&events);
    assert_eq!(reasoning.len(), 2);
    assert!(reasoning[0].text.is_empty());
    assert_eq!(
        reasoning[0].opaque,
        [
            super::context_mgmt::COMPACTION_OPAQUE_PREFIX,
            br#"{"content":"summary"}"#
        ]
        .concat()
    );
    assert_eq!(reasoning[1].text, "plan");
    assert_eq!(reasoning[1].opaque, b"sig");
    assert_eq!(texts(&events), "answer");
    let calls = calls(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "t");
    assert_eq!(calls[0].name, "read");
    assert_eq!(calls[0].arguments, r#"{"n":1}"#);
}

#[test]
fn compact_20260112_encodes_explicit_and_convenience_thresholds_with_beta_header() {
    let mut settings = json!({
        "thinking":{"type":"enabled","budget_tokens":1024},
        "inline_tools":true,
        "cache_retention":"long",
    });
    let baseline = body_of(&encoded(settings.clone()));
    let cm = json!({"edits":[
        {"type":"clear_tool_uses_20250919","trigger":{"type":"input_tokens","value":20000}},
        {"type":"compact_20260112","trigger":{"type":"input_tokens","value":150000.0},
            "pause_after_compaction":true,"instructions":"Preserve open TODOs"},
    ]});
    settings["context_management"] = cm;
    let response = encoded(settings);
    let body = body_of(&response);
    assert_eq!(
        body["context_management"],
        json!({"edits":[
            {"type":"clear_tool_uses_20250919","trigger":{"type":"input_tokens","value":20000}},
            {"type":"compact_20260112","trigger":{"type":"input_tokens","value":150000},
                "pause_after_compaction":true,"instructions":"Preserve open TODOs"},
        ]})
    );
    let expected = [
        replay::ANTHROPIC_THINKING_BINDING_BETA,
        replay::ANTHROPIC_EXTENDED_CACHE_TTL_BETA,
        replay::ANTHROPIC_INLINE_TOOLS_BETA,
        "context-management-2025-06-27",
        "compact-2026-01-12",
    ]
    .join(",");
    assert_eq!(header(&response, "anthropic-beta"), Some(expected.as_str()));
    for key in ["system", "tools", "messages"] {
        assert_eq!(body[key], baseline[key], "{key}");
        assert!(body[key].to_string().contains("\"cache_control\""), "{key}");
    }

    let conv = encoded(json!({"context_management":{
        "compact_20260112":{"trigger":{"type":"input_tokens","value":120000.0},"pause_after_compaction":false}
    }}));
    assert_eq!(
        body_of(&conv)["context_management"],
        json!({"edits":[{"type":"compact_20260112","trigger":{"type":"input_tokens","value":120000},"pause_after_compaction":false}]})
    );
    assert_eq!(header(&conv, "anthropic-beta"), Some("compact-2026-01-12"));

    let conv_bool =
        encoded(json!({"context_management":{"compact_20260112":true,"server_compaction":false}}));
    assert_eq!(
        body_of(&conv_bool)["context_management"],
        json!({"edits":[{"type":"compact_20260112"}]})
    );
    assert_eq!(
        header(&conv_bool, "anthropic-beta"),
        Some("compact-2026-01-12")
    );

    let override_flag = encoded(json!({"context_management":{
        "edits":[{"type":"compact_20260112","trigger":{"type":"input_tokens","value":80000}}],
        "server_compaction":true
    }}));
    assert_eq!(
        body_of(&override_flag)["context_management"],
        json!({"edits":[{"type":"compact_20260112","trigger":{"type":"input_tokens","value":80000}}]})
    );
    assert_eq!(
        header(&override_flag, "anthropic-beta"),
        Some("compact-2026-01-12")
    );
}
