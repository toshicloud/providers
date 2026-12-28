//! Which thinking a Messages request asks for, by what its model says of itself, and which earlier turns' thinking it
//! replays. Bodies and headers are compared whole.

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

use super::*;
use crate::capabilities::SETTING;
use crate::test_support::{body_of, body_text, encoded_with, header};
use crate::types;

const BASE: &str = "https://api.anthropic.com";
const BINDING: &str = replay::ANTHROPIC_THINKING_BINDING_BETA;

fn encoded(model: &str, caps: Value, mut settings: Value, steps: Value) -> types::EncodeResponse {
    if !caps.is_null() {
        settings[SETTING] = caps;
    }
    encoded_with(
        json!({ "modelRef": format!("anthropic/{model}"), "steps": steps, "settings": settings }),
        BASE,
        encode,
    )
}

fn user(text: &str) -> Value {
    json!({ "kind": "STEP_KIND_USER", "parts": [{ "text": text }] })
}

/// The whole body of a one-word prompt, less its model and messages, and its betas.
fn sent(model: &str, caps: Value, settings: Value) -> Result<(Value, Option<String>), String> {
    let encoded = encoded(model, caps, settings, json!([user("hi")]));
    if let Some(error) = encoded.error.as_ref() {
        return Err(error.message.clone());
    }
    let mut body = body_of(&encoded);
    let members = body.as_object_mut().expect("an object");
    assert_eq!(members.remove("model"), Some(json!(model)));
    assert_eq!(members.remove("stream"), Some(json!(true)));
    members.remove("messages").expect("messages");
    Ok((body, header(&encoded, "anthropic-beta").map(str::to_owned)))
}

fn adaptive() -> Value {
    json!({ "type": "adaptive", "block_binding": { "prefix_mismatch_behavior": "drop_block" } })
}

fn manual(budget: i64) -> Value {
    json!({ "type": "enabled", "budget_tokens": budget, "block_binding": { "prefix_mismatch_behavior": "drop_block" } })
}

/// The model's own word decides, whatever its name says of its version.
#[test]
fn the_model_says_whether_its_thinking_is_adaptive_or_a_budget() {
    let sampled = json!({ "effort": "high", "temperature": 0.5, "top_p": 0.9 });
    let beta = Some(BINDING.to_owned());
    let by_effort = json!({ "max_tokens": 4096, "thinking": adaptive(), "output_config": { "effort": "high" } });
    assert_eq!(
        sent(
            "claude-next",
            json!({ "thinking_mode": "adaptive" }),
            sampled.clone()
        ),
        Ok((by_effort.clone(), beta.clone()))
    );
    for own in [
        json!({ "thinking_mode": "adaptive" }),
        json!({ "supports_adaptive_thinking": true }),
    ] {
        let mut settings = sampled.clone();
        settings
            .as_object_mut()
            .expect("settings")
            .extend(own.as_object().cloned().expect("settings"));
        assert_eq!(
            sent("claude-next", Value::Null, settings),
            Ok((by_effort.clone(), beta.clone()))
        );
    }
    let by_budget = json!({ "max_tokens": 24576, "thinking": manual(16384) });
    for caps in [json!({ "thinking_mode": "budget" }), Value::Null] {
        assert_eq!(
            sent("claude-opus-4-7", caps, sampled.clone()),
            Ok((by_budget.clone(), beta.clone()))
        );
    }
    let mut small = sampled;
    small["model_max_output_tokens"] = json!(8192);
    let fitted = json!({ "max_tokens": 8192, "thinking": manual(7168) });
    assert_eq!(
        sent(
            "claude-opus-4-7",
            json!({ "thinking_mode": "budget" }),
            small
        ),
        Ok((fitted, beta))
    );
}

#[test]
fn an_adaptive_effort_goes_by_its_own_name_or_is_refused() {
    let mode = json!({ "thinking_mode": "adaptive" });
    for level in ["low", "medium", "high", "max", "xhigh"] {
        let (body, _) = sent("m", mode.clone(), json!({ "effort": level })).expect(level);
        assert_eq!(body["output_config"], json!({ "effort": level }));
    }
    let listed = json!({ "thinking_mode": "adaptive", "options": ["Ultra"] });
    assert_eq!(
        sent("m", listed, json!({ "effort": "ultra" }))
            .expect("listed")
            .0["output_config"],
        json!({ "effort": "Ultra" })
    );
    for level in ["minimal", "ultra"] {
        assert!(
            sent("m", mode.clone(), json!({ "effort": level }))
                .expect_err(level)
                .contains(&format!("'{level}'"))
        );
    }
    assert!(
        sent("m", Value::Null, json!({ "effort": "ultra" })).is_err(),
        "no budget stands for it"
    );
    let (body, betas) = sent(
        "m",
        json!({ "options": ["ultra"] }),
        json!({ "effort": "ultra" }),
    )
    .expect("the model lists it");
    assert_eq!(
        (body, betas),
        (
            json!({ "max_tokens": 4096, "output_config": { "effort": "ultra" } }),
            None
        )
    );
}

#[test]
fn thinking_a_caller_sets_itself_is_kept_and_fits() {
    let mode = json!({ "thinking_mode": "adaptive" });
    let beta = Some(BINDING.to_owned());
    let on = json!({ "max_tokens": 4096, "thinking": adaptive() });
    assert_eq!(
        sent(
            "m",
            mode.clone(),
            json!({ "thinking": true, "temperature": 0.5 })
        ),
        Ok((on.clone(), beta.clone()))
    );
    let mixed = json!({ "thinking": { "type": "adaptive", "budget_tokens": 4096 } });
    assert_eq!(sent("m", Value::Null, mixed), Ok((on, beta.clone())));
    for (settings, max_tokens, budget) in [
        (json!({ "max_tokens": 8192 }), 8192, 7168),
        (json!({}), 28192, 20000),
        (json!({ "model_max_output_tokens": 16384 }), 16384, 15360),
    ] {
        let mut settings = settings;
        settings["thinking"] = json!({ "type": "enabled", "budget_tokens": 20000 });
        settings["temperature"] = json!(0.5);
        let (mut body, betas) = sent("m", mode.clone(), settings.clone()).expect("a budget");
        let sent = body["thinking"]["budget_tokens"].as_f64();
        body["thinking"]["budget_tokens"] = json!(budget);
        assert_eq!(
            (sent, body, betas),
            (
                Some(budget as f64),
                json!({ "max_tokens": max_tokens, "thinking": manual(budget) }),
                beta.clone()
            ),
            "{settings}"
        );
    }
    let small =
        json!({ "thinking": { "type": "enabled", "budget_tokens": 2048 }, "max_tokens": 2000 });
    assert_eq!(
        sent("m", Value::Null, small),
        Ok((json!({ "max_tokens": 2000 }), None)),
        "no budget the API takes fits"
    );
}

#[test]
fn thinking_turned_off_leaves_no_effort_and_no_beta() {
    let off = json!({ "max_tokens": 4096, "thinking": { "type": "disabled" } });
    for caps in [json!({ "thinking_mode": "adaptive" }), Value::Null] {
        for settings in [
            json!({ "effort": "off" }),
            json!({ "thinking": false, "effort": "high" }),
            json!({ "thinking": { "type": "disabled", "budget_tokens": 4096 }, "output_config": { "effort": "high" } }),
            json!({ "effort": "off", "base_effort": "high", "mid_conversation_output_config": true }),
        ] {
            assert_eq!(
                sent("m", caps.clone(), settings.clone()),
                Ok((off.clone(), None)),
                "{settings}"
            );
        }
    }
}

/// A gateway's model that doesn't reason refuses every one of these fields, and earlier turns' thinking too.
#[test]
fn a_model_that_does_not_reason_gets_no_thinking_field() {
    let caps = json!({ "reasoning": false, "thinking_mode": "adaptive" });
    for settings in [
        json!({ "effort": "high", "output_config": { "effort": "high" } }),
        json!({ "thinking": true }),
        json!({ "thinking": false }),
        json!({ "thinking": { "type": "enabled", "budget_tokens": 2048 }, "mid_conversation_effort": "low" }),
    ] {
        assert_eq!(
            sent("m", caps.clone(), settings.clone()),
            Ok((json!({ "max_tokens": 4096 }), None)),
            "{settings}"
        );
    }
    let steps = json!([user("a"), turn("s1", "t1", "one"), user("b")]);
    assert_eq!(
        thoughts(&encoded("m", caps, json!({}), steps)),
        Vec::<String>::new()
    );
}

#[test]
fn an_effort_changed_inside_a_conversation_leaves_its_top_as_it_began() {
    let settings = |effort: &str| json!({ "mid_conversation_output_config": true, "base_effort": "medium", "effort": effort });
    let mode = json!({ "thinking_mode": "adaptive" });
    let steps = json!([user("hi")]);
    let (began, changed) = (
        encoded("m", mode.clone(), settings("medium"), steps.clone()),
        encoded("m", mode.clone(), settings("xhigh"), steps.clone()),
    );
    let (began_body, mut changed_body) = (body_of(&began), body_of(&changed));
    assert_eq!(
        (&began_body["thinking"], &began_body["output_config"]),
        (&adaptive(), &json!({ "effort": "medium" }))
    );
    let update = changed_body["messages"].as_array_mut().and_then(Vec::pop);
    assert_eq!(
        update,
        Some(json!({ "role": "system", "content": [], "output_config": { "effort": "xhigh" } }))
    );
    assert_eq!(changed_body, began_body, "all else is as it was");
    assert_eq!(header(&began, "anthropic-beta"), Some(BINDING));
    let beta = header(&changed, "anthropic-beta").expect("betas");
    assert!(
        beta.contains(BINDING)
            && beta.contains(replay::ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA),
        "{beta}"
    );
    assert!(
        encoded("m", mode, settings("minimal"), steps)
            .error
            .as_ref()
            .is_some(),
        "the later effort is held to the model's too"
    );
}

/// An agent step of `turn` with signed thinking, a compaction checkpoint and an answer.
fn turn(id: &str, turn: &str, thought: &str) -> Value {
    let realm = realm(BASE).expect("a realm");
    let checkpoint = [
        context_mgmt::COMPACTION_OPAQUE_PREFIX,
        br#"{"content":"summary","signature":"s"}"#,
    ]
    .concat();
    json!({ "id": id, "turnId": turn, "kind": "STEP_KIND_AGENT", "parts": [
        { "reasoning": { "realm": realm, "text": thought, "opaque": STANDARD.encode(format!("sig-{thought}")) } },
        { "reasoning": { "realm": realm, "opaque": STANDARD.encode(checkpoint) } },
        { "text": format!("answer {thought}") },
    ] })
}

fn blocks(encoded: &types::EncodeResponse, kind: &str) -> Vec<Value> {
    let body = body_of(encoded);
    let messages = body["messages"].as_array().expect("messages");
    messages
        .iter()
        .flat_map(|m| m["content"].as_array().cloned().unwrap_or_default())
        .filter(|block| block["type"] == kind)
        .collect()
}

fn thoughts(encoded: &types::EncodeResponse) -> Vec<String> {
    blocks(encoded, "thinking")
        .iter()
        .map(|block| block["thinking"].as_str().unwrap_or_default().to_owned())
        .collect()
}

/// The text of `encoded`'s messages with the moving cache breakpoint lifted, and no closing bracket.
fn messages_text(encoded: &types::EncodeResponse) -> String {
    let text = body_text(encoded).replace(r#""cache_control":{"type":"ephemeral"},"#, "");
    let (_, rest) = text.split_once(r#""messages":"#).expect("messages");
    let (messages, _) = rest.split_once(r#","model":"#).expect("a model after them");
    messages.trim_end_matches(']').to_owned()
}

/// What `models@1` marks as signed in a mode the conversation left is gone, by step or by turn; its checkpoints and all
/// later thinking stay, and the next turn repeats the prefix byte for byte.
#[test]
fn thinking_from_before_a_barrier_is_dropped_and_the_rest_replays_as_it_was() {
    let steps = [
        user("a"),
        turn("s1", "t1", "one"),
        user("b"),
        turn("s2", "t2", "two"),
        user("c"),
        turn("s3", "t3", "three"),
        user("d"),
    ];
    let encode = |marks: Value, count: usize| {
        let mut settings = json!({ "effort": "low" });
        settings
            .as_object_mut()
            .expect("settings")
            .extend(marks.as_object().cloned().expect("marks"));
        encoded(
            "m",
            json!({ "thinking_mode": "adaptive" }),
            settings,
            json!(steps[..count]),
        )
    };
    assert_eq!(thoughts(&encode(json!({}), 7)), ["one", "two", "three"]);
    for marks in [
        json!({ "thinking_barrier_step_id": "s2" }),
        json!({ "incompatible_thinking_turn_ids": ["t1", "t2"] }),
    ] {
        let (third, fourth) = (encode(marks.clone(), 5), encode(marks, 7));
        assert_eq!(
            (thoughts(&third), thoughts(&fourth)),
            (Vec::new(), vec!["three".to_owned()])
        );
        assert_eq!(
            blocks(&fourth, "compaction").len(),
            3,
            "a checkpoint is bound to no prefix"
        );
        assert!(
            messages_text(&fourth).starts_with(&messages_text(&third)),
            "{}\n{}",
            messages_text(&third),
            messages_text(&fourth)
        );
    }
    assert_eq!(
        thoughts(&encode(json!({ "thinking_barrier_step_id": "gone" }), 7)),
        ["one", "two", "three"],
        "a compacted step marks nothing"
    );
}

/// The thinking of the tool round being answered outlives a prefix change under either kind of thinking. Twin: with
/// thinking off it goes as any other.
#[test]
fn an_active_tool_rounds_thinking_is_kept_under_adaptive_thinking_as_under_a_budget() {
    let mut round = turn("s1", "t1", "plan");
    round["toolCalls"] = json!([{ "id": "c1", "name": "read", "arguments": "{}" }]);
    let steps = json!([user("go"), round, { "kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{ "text": "ok" }] }]);
    for (caps, effort, kept) in [
        (
            json!({ "thinking_mode": "adaptive" }),
            "high",
            vec!["plan".to_owned()],
        ),
        (
            json!({ "thinking_mode": "budget" }),
            "high",
            vec!["plan".to_owned()],
        ),
        (json!({ "thinking_mode": "adaptive" }), "off", Vec::new()),
    ] {
        let settings = json!({ "effort": effort, "prefix_epoch": 1 });
        assert_eq!(
            thoughts(&encoded("m", caps.clone(), settings, steps.clone())),
            kept,
            "{caps} {effort}"
        );
    }
}
