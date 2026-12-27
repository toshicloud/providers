//! Replay of streamed thinking and server compaction, and bounds on the frames carrying them.

use super::super::decode::BLOCK_ENTRY_BYTES;
use super::super::*;
use super::{REALM, encoded};
use crate::opaque_budget::MAX_OPAQUE_ITEM_BYTES;
use crate::test_support::{
    body_of, done_of, failure, header, kind_json, reasonings, sse, thinking_text,
};
use crate::types;
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

fn decode(frames: Vec<Value>) -> Vec<types::ModelEvent> {
    let mut decoder = Decoder::new(REALM);
    let mut events = Vec::new();
    for frame in frames {
        let response = decoder.push(&sse(frame));
        assert!(response.error.as_ref().is_none(), "{:?}", response.error);
        events.extend(response.events);
    }
    assert!(done_of(&events).is_some());
    assert!(decoder.finish().error.as_ref().is_none());
    events
}

fn reasoning_parts(events: &[types::ModelEvent]) -> Vec<Value> {
    reasonings(events)
        .into_iter()
        .map(|r| json!({"reasoning": r}))
        .collect()
}

fn replay_body(parts: Vec<Value>) -> Value {
    let body = body_of(&encoded(json!({
        "modelRef": "anthropic/claude-opus-4-7",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
            {"kind": "STEP_KIND_AGENT", "parts": parts}
        ]
    })));
    assert_eq!(validate_preserved_thinking_blocks(&body), Ok(()));
    body
}

#[test]
fn omitted_thinking_replays_a_signature_not_redacted_data() {
    let events = decode(vec![
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":"si"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"g"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"sig"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    assert!(thinking_text(&events).is_empty());
    let blocks = reasonings(&events);
    assert_eq!(blocks[0].opaque, b"\0toshi:anthropic:omitted:v1\0sig");
    assert_eq!(blocks[1].opaque, b"sig");
    let body = replay_body(reasoning_parts(&events));
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            {"type":"thinking","thinking":"","signature":"sig"},
            {"type":"redacted_thinking","data":"sig"}
        ])
    );
    assert!(
        body["messages"][0]["content"][0]
            .get("cache_control")
            .is_some()
    );
}

#[test]
fn unsigned_thinking_streams_live_but_neither_stop_persists_it() {
    for block_stop in [false, true] {
        let mut frames = vec![
            json!({"type":"content_block_start","content_block":{"type":"thinking","thinking":"initial"}}),
            json!({"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":" plan"}}),
        ];
        if block_stop {
            frames.push(json!({"type":"content_block_stop"}));
        }
        frames.extend([
            json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"}}),
            json!({"type":"message_stop"}),
        ]);
        let events = decode(frames);
        assert_eq!(thinking_text(&events), "initial plan");
        let mut parts = reasoning_parts(&events);
        assert!(parts.is_empty());
        parts.push(json!({"text":"partial"}));
        let body = replay_body(parts);
        assert_eq!(body["messages"][1]["content"][0]["text"], "partial");
    }
}

#[test]
fn oversized_thinking_drops_only_replay_and_never_resumes_a_signature() {
    let exact = "s".repeat(MAX_OPAQUE_ITEM_BYTES);
    let oversized = format!("{exact}x");
    let events = decode(vec![
        json!({"type":"content_block_start","content_block":{"type":"thinking","thinking":"first","signature":oversized}}),
        json!({"type":"content_block_delta","delta":{"type":"signature_delta","signature":"tail"}}),
        json!({"type":"content_block_stop"}),
        json!({"type":"content_block_start","content_block":{"type":"thinking","thinking":" second","signature":exact}}),
        json!({"type":"content_block_delta","delta":{"type":"signature_delta","signature":"x"}}),
        json!({"type":"content_block_delta","delta":{"type":"signature_delta","signature":"tail"}}),
        json!({"type":"content_block_stop"}),
        json!({"type":"content_block_start","content_block":{"type":"redacted_thinking","data":oversized}}),
        json!({"type":"content_block_stop"}),
        json!({"type":"content_block_start","content_block":{"type":"thinking","thinking":" kept","signature":"s"}}),
        json!({"type":"content_block_delta","delta":{"type":"signature_delta","signature":&exact[1..]}}),
        json!({"type":"content_block_stop"}),
        json!({"type":"content_block_start","content_block":{"type":"redacted_thinking","data":exact}}),
        json!({"type":"content_block_stop"}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    assert_eq!(thinking_text(&events), "first second kept");
    let kept = reasonings(&events);
    assert_eq!(kept.len(), 2);
    assert_eq!(kept[0].text, " kept");
    assert!(kept[1].text.is_empty());
    for block in kept {
        assert_eq!(block.realm, REALM);
        assert!(block.opaque == exact.as_bytes());
    }
}

fn signed_part(label: &str, opaque: &str) -> Value {
    json!({"reasoning":{"realm":REALM,"text":label,"opaque":opaque}})
}

#[test]
fn request_budget_keeps_the_newest_four_thoughts_and_pruned_steps_checkpoints() {
    let opaque = STANDARD.encode(vec![b's'; MAX_OPAQUE_ITEM_BYTES]);
    let checkpoint = decode(vec![
        json!({"type":"content_block_start","content_block":{"type":"compaction","content":"summary"}}),
        json!({"type":"content_block_stop"}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    let mut steps = vec![];
    for label in ["one", "two", "three", "four", "five", "six"] {
        steps.push(json!({"kind":"STEP_KIND_USER","parts":[{"text":"next"}]}));
        let mut parts = vec![signed_part(label, &opaque), json!({"text":"reply"})];
        if label == "one" {
            parts.extend(reasoning_parts(&checkpoint));
        }
        steps.push(json!({"kind":"STEP_KIND_AGENT","parts":parts}));
    }
    steps.push(json!({"kind":"STEP_KIND_USER","parts":[{"text":"continue"}]}));
    let body = body_of(&encoded(
        json!({"modelRef":"anthropic/claude-opus-4-7","steps":steps}),
    ));
    assert_eq!(validate_preserved_thinking_blocks(&body), Ok(()));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[1]["content"][0]["type"], "compaction");
    assert_eq!(messages[1]["content"][0]["content"], "summary");
    let thoughts: Vec<_> = messages
        .iter()
        .flat_map(|m| m["content"].as_array().unwrap())
        .filter(|b| b["type"] == "thinking")
        .map(|b| b["thinking"].as_str().unwrap())
        .collect();
    assert_eq!(thoughts, ["three", "four", "five", "six"]);
}

#[test]
fn active_tool_rounds_keep_all_thinking_even_over_the_request_budget() {
    let opaque = STANDARD.encode(vec![b's'; MAX_OPAQUE_ITEM_BYTES]);
    let mut steps = vec![json!({"kind":"STEP_KIND_USER","parts":[{"text":"go"}]})];
    for id in ["a", "b", "c", "d", "e"] {
        steps.push(
            json!({"kind":"STEP_KIND_AGENT","parts":[signed_part(id, &opaque)],
            "toolCalls":[{"id":id,"name":"read","arguments":"{}"}]}),
        );
        steps.push(json!({"kind":"STEP_KIND_TOOL","toolCallId":id,"parts":[{"text":"result"}]}));
    }
    let body = body_of(&encoded(
        json!({"modelRef":"anthropic/claude-opus-4-7","steps":steps}),
    ));
    assert_eq!(validate_preserved_thinking_blocks(&body), Ok(()));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 11);
    let (rounds, remainder) = messages[1..].as_chunks::<2>();
    assert!(remainder.is_empty());
    for round in rounds {
        let assistant = &round[0]["content"];
        assert_eq!(assistant[0]["type"], "thinking");
        assert_eq!(assistant[0]["thinking"], assistant[1]["id"]);
        assert_eq!(assistant[1]["type"], "tool_use");
        assert_eq!(round[1]["content"][0]["tool_use_id"], assistant[1]["id"]);
    }
}

#[test]
fn a_complete_oversized_redacted_frame_or_invalid_utf8_fails_before_emission() {
    let mut decoder = Decoder::with_max(REALM, 256);
    let response = decoder.push(&sse(json!({"type":"content_block_start",
        "content_block":{"type":"redacted_thinking","data":"X".repeat(257)}})));
    assert!(response.events.is_empty());
    assert_eq!(
        kind_json(failure(&response)),
        "ERROR_KIND_MALFORMED_RESPONSE"
    );
    assert!(failure(&response).message.contains("more than 256 bytes"));

    let mut decoder = Decoder::new(REALM);
    let response = decoder.push(b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"\xff\"}}\n\n");
    assert!(response.events.is_empty());
    assert_eq!(failure(&response).message, "the SSE line isn't UTF-8");
}

#[test]
fn compaction_delta_counts_all_live_fields_with_the_incoming_payload() {
    let delta = json!({"type":"content_block_delta","delta":{
        "type":"compaction_delta","content":"X".repeat(200)}});
    let mut decoder = Decoder::with_max(REALM, BLOCK_ENTRY_BYTES + 6 + delta.to_string().len() - 1);
    let start = json!({"type":"content_block_start","content_block":{
        "type":"compaction","content":"a","signature":"bc","encrypted_content":"def"}});
    assert!(decoder.push(&sse(start)).error.as_ref().is_none());
    assert_eq!(decoder.held(), BLOCK_ENTRY_BYTES + 6);
    let response = decoder.push(&sse(delta));
    assert_eq!(
        kind_json(failure(&response)),
        "ERROR_KIND_MALFORMED_RESPONSE"
    );
    assert!(response.events.is_empty());
}

/// A block of no text still costs its entry, so opening empty ones without end trips the cap, and the failed
/// stream holds nothing.
#[test]
fn empty_blocks_at_distinct_indices_trip_the_cap_and_are_released() {
    // Fixed, not made from the entry's cost, so a cost of nothing can't shrink the cap to match.
    let max = 1024;
    // An entry holds the three strings of a compaction block at least.
    let most = max / size_of::<[String; 3]>();
    for kind in ["thinking", "compaction"] {
        let start = |index: usize| {
            sse(json!({"type":"content_block_start","index":index,"content_block":{"type":kind}}))
        };
        let mut apart = Decoder::with_max(REALM, max);
        let over = (0..1000)
            .map(|index| apart.push(&start(index)))
            .position(|response| response.error.is_some());
        assert!(
            over.is_some_and(|opened| opened <= most),
            "{kind}: {over:?}"
        );
        assert_eq!(apart.held(), 0, "{kind}: a failed stream holds nothing");

        let mut together = Decoder::with_max(REALM, max);
        let response = together.push(&(0..1000).flat_map(start).collect::<Vec<u8>>());
        assert_eq!(
            kind_json(failure(&response)),
            "ERROR_KIND_MALFORMED_RESPONSE"
        );
        assert_eq!(
            failure(&response).message,
            format!("the stream holds more than {max} bytes, the most one stream may")
        );
        assert_eq!(together.held(), 0, "{kind}: a failed stream holds nothing");
    }
}

/// The count follows every change to a block: its deltas, a second start at its index, an oversized signature
/// that is dropped, and its stop.
#[test]
fn a_blocks_bytes_are_counted_once_and_given_back() {
    let mut decoder = Decoder::new(REALM);
    let mut held = |frame: Value| {
        assert!(decoder.push(&sse(frame)).error.is_none());
        decoder.held()
    };
    let start =
        |block: Value| json!({"type":"content_block_start","index":0,"content_block":block});
    let delta = |delta: Value| json!({"type":"content_block_delta","index":0,"delta":delta});
    for _ in 0..3 {
        let block = json!({"type":"thinking","thinking":"ab","signature":"c"});
        assert_eq!(
            held(start(block)),
            BLOCK_ENTRY_BYTES + 3,
            "a second start replaces"
        );
    }
    assert_eq!(
        held(delta(json!({"type":"thinking_delta","thinking":"def"}))),
        BLOCK_ENTRY_BYTES + 6
    );
    assert_eq!(
        held(delta(json!({"type":"signature_delta","signature":"gh"}))),
        BLOCK_ENTRY_BYTES + 8
    );
    let oversized = "x".repeat(MAX_OPAQUE_ITEM_BYTES);
    assert_eq!(
        held(delta(
            json!({"type":"signature_delta","signature":oversized})
        )),
        BLOCK_ENTRY_BYTES + 5
    );
    assert_eq!(held(json!({"type":"content_block_stop","index":0})), 0);

    let block = json!({"type":"compaction","content":"a","signature":"b","encrypted_content":"c"});
    assert_eq!(held(start(block)), BLOCK_ENTRY_BYTES + 3);
    let more =
        json!({"type":"compaction_delta","content":"de","signature":"f","encrypted_content":"ghi"});
    assert_eq!(held(delta(more)), BLOCK_ENTRY_BYTES + 9);
    assert_eq!(
        held(delta(json!({"type":"signature_delta","signature":"j"}))),
        BLOCK_ENTRY_BYTES + 10
    );
    assert_eq!(held(json!({"type":"content_block_stop","index":0})), 0);
}

#[test]
fn compaction_checkpoints_replay_across_epochs_without_empty_fields_or_cache_markers() {
    let events = decode(vec![
        json!({"type":"content_block_start","index":0,"content_block":{"type":"compaction","content":null,"signature":"unused"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"compaction","content":"sum","signature":"s","encrypted_content":"enc"}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"compaction_delta","content":"mary","signature":"i","encrypted_content":"rypted"}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":"g"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"content_block_start","index":2,"content_block":{"type":"compaction","content":null}}),
        json!({"type":"content_block_delta","index":2,"delta":{"type":"compaction_delta","content":null,"encrypted_content":"only"}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    let expected = json!([
        {"type":"compaction","content":"summary","signature":"sig","encrypted_content":"encrypted"},
        {"type":"compaction","encrypted_content":"only"}
    ]);
    let mut parts = reasoning_parts(&events);
    assert_eq!(parts.len(), 2);
    let body = replay_body(parts.clone());
    assert_eq!(body["messages"][1]["content"], expected);
    assert!(
        body["messages"][0]["content"][0]
            .get("cache_control")
            .is_some()
    );

    // At epoch 1 the old signed thought drops, but neither checkpoint is prefix-bound.
    parts.push(json!({"reasoning":{"realm":REALM,"text":"old","opaque":"c2ln"}}));
    let step = json!({"kind":"STEP_KIND_AGENT","parts":parts});
    let (message, replayed_thinking) = blocks::step_message(
        std::slice::from_ref(&step),
        0,
        &step,
        &blocks::StepEncodeOpts {
            realm: REALM,
            current_epoch: 1,
            thinking_active: false,
            drop_thinking: false,
            after_last_user: false,
            keep_opaque: true,
            allow_tool_result_media: false,
        },
        &mut Vec::new(),
    )
    .expect("checkpoints survive");
    assert!(!replayed_thinking);
    assert_eq!(message["content"], expected);
}

#[test]
fn replayed_compaction_requests_the_beta_without_server_compaction() {
    let events = decode(vec![
        json!({"type":"content_block_start","index":0,"content_block":{"type":"compaction","content":"summary","signature":"s"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    let parts = reasoning_parts(&events);
    let request = |settings: Value| {
        encoded(json!({
            "modelRef": "anthropic/claude-opus-4-7",
            "steps": [
                {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
                {"kind": "STEP_KIND_AGENT", "parts": parts.clone()}
            ],
            "settings": settings,
        }))
    };
    let beta =
        |encoded: &types::EncodeResponse| header(encoded, "anthropic-beta").map(str::to_string);
    let replay = request(json!({}));
    let body = body_of(&replay);
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"type":"compaction","content":"summary","signature":"s"}])
    );
    assert_eq!(beta(&replay).as_deref(), Some("compact-2026-09-04"));

    let compaction = request(json!({"context_management": {"server_compaction": true}}));
    let header = beta(&compaction).expect("anthropic-beta header");
    assert_eq!(
        header
            .split(',')
            .filter(|beta| *beta == "compact-2026-09-04")
            .count(),
        1,
        "{header}"
    );

    let compact_0112 = request(json!({"context_management": {"compact_20260112": true}}));
    let header_0112 = beta(&compact_0112).expect("anthropic-beta header");
    assert_eq!(header_0112, "compact-2026-01-12");
}

#[test]
fn malformed_checkpoints_never_fall_back_to_redacted_data() {
    let mut reasoning = types::Reasoning {
        realm: REALM.to_string(),
        ..Default::default()
    };
    let mut parts = Vec::new();
    for payload in ["not JSON", r#"{"signature":"sig","content":""}"#, "null"] {
        reasoning.opaque = [context_mgmt::COMPACTION_OPAQUE_PREFIX, payload.as_bytes()].concat();
        parts.push(json!({"reasoning": reasoning}));
    }
    reasoning.opaque = [context_mgmt::REDACTED_THINKING_OPAQUE_PREFIX, b"data"].concat();
    parts.push(json!({"reasoning": reasoning}));
    let body = replay_body(parts);
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"type":"redacted_thinking","data":"data"}])
    );
}

#[test]
fn float_prefix_epoch_setting_drops_prior_epoch_thinking_blocks() {
    let body = body_of(&encoded(json!({
        "modelRef": "anthropic/claude-opus-4-7",
        "settings": { "prefix_epoch": 1.0 },
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "turn 0"}]},
            {"kind": "STEP_KIND_AGENT", "pluginState": {"replay": {"prefix_epoch": 0}}, "parts": [
                {"reasoning": {"text": "old thought", "opaque": STANDARD.encode("sig-old"), "realm": REALM}},
                {"text": "answer 0"}
            ]},
            {"kind": "STEP_KIND_USER", "parts": [{"text": "turn 1"}]},
            {"kind": "STEP_KIND_AGENT", "pluginState": {"replay": {"prefix_epoch": 1}}, "parts": [
                {"reasoning": {"text": "fresh thought", "opaque": STANDARD.encode("sig-new"), "realm": REALM}},
                {"text": "answer 1"}
            ]},
            {"kind": "STEP_KIND_USER", "parts": [{"text": "turn 2"}]}
        ]
    })));
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"type": "text", "text": "answer 0"}])
    );
    assert_eq!(body["messages"][3]["content"][0]["type"], "thinking");
    assert_eq!(body["messages"][3]["content"][0]["signature"], "sig-new");
}
