//! The Responses request's `reasoning`: the effort and the summary, as far as the model takes them.

use serde_json::{Value, json};

use super::{WIRE, list, string};
use crate::capabilities::{OPENAI_LEVELS, ReasoningCaps, always_on, is_off, text};

/// xAI needs encrypted content for subsequent turns, including when effort is implicit.
pub(super) fn enabled_or_replayed(settings: &Value, body: &Value) -> bool {
    let reasoning = &body["reasoning"];
    (reasoning.is_object() && !reasoning["effort"].as_str().is_some_and(is_off))
        || settings["reasoning"] == true
        || settings["reasoning"]["enabled"] == true
        || list(&body["input"])
            .iter()
            .any(|item| item["type"] == "reasoning")
}

/// The body's `reasoning`, `None` for none. Fails on an effort the model has no way to take.
pub(super) fn member(settings: &Value) -> Result<Option<Value>, String> {
    let caps = ReasoningCaps::of(settings);
    if caps.non_reasoning() {
        return Ok(None);
    }
    let explicit = text(settings, "reasoning_effort").map(|_| &settings["reasoning_effort"]);
    let explicit = explicit.or_else(|| {
        text(&settings["reasoning"], "effort").map(|_| &settings["reasoning"]["effort"])
    });
    let mapped = text(settings, "effort").filter(|_| explicit.is_none());
    let mut reasoning = json!({});
    if let Some(effort) = explicit {
        reasoning["effort"] = effort.clone();
    }
    if let Some(effort) = mapped {
        if is_off(effort) {
            // A model that doesn't say it can stop may refuse `none`, so it is left to its default.
            return match caps.toggleable() {
                Some(true) => Ok(Some(json!({ "effort": "none" }))),
                Some(false) => Err(always_on(WIRE)),
                None => Ok(None),
            };
        }
        reasoning["effort"] = json!(caps.level(effort, &OPENAI_LEVELS, WIRE)?);
    }
    let summary = settings
        .get("reasoning_summary")
        .unwrap_or(&settings["reasoning"]["summary"]);
    if explicit.and_then(Value::as_str).is_some_and(is_off) {
        return Ok(Some(reasoning));
    }
    if let Some(summary) = summary.as_str().filter(|summary| !summary.is_empty()) {
        reasoning["summary"] = json!(summary);
    } else if *summary == true || (mapped.is_some() && *summary != false) {
        reasoning["summary"] = json!("auto");
    }
    Ok((reasoning != json!({})).then_some(reasoning))
}

/// Drop each `reasoning` item that no output follows, from an agent step that lost a call: the API answers
/// HTTP 400 to a `reasoning` item whose call is gone. An output is a call or an assistant message with
/// text in it.
pub(super) fn strip_dangling(step_items: &mut Vec<Value>) {
    let is_output = |item: &Value| {
        item["type"] == "function_call"
            || item["type"] == "custom_tool_call"
            || (item["role"] == "assistant"
                && list(&item["content"])
                    .iter()
                    .any(|part| !string(&part["text"]).is_empty()))
    };
    let kept = step_items.iter().rposition(is_output).unwrap_or(0);
    let mut at = 0;
    step_items.retain(|item| {
        let keep = at < kept || item["type"] != "reasoning";
        at += 1;
        keep
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::SETTING;
    use crate::test_support::{body_of, encoded_with};

    fn encoded(caps: Value, mut settings: Value) -> Result<Value, String> {
        if !caps.is_null() {
            settings[SETTING] = caps;
        }
        let request = json!({ "modelRef": "openai/new", "steps": [{ "kind": "STEP_KIND_USER", "parts": [{ "text": "hi" }] }], "settings": settings });
        let encoded = encoded_with(request, "https://api.openai.com/v1", super::super::encode);
        match encoded.error.as_ref() {
            Some(error) => Err(error.message.clone()),
            None => Ok(body_of(&encoded)),
        }
    }

    /// The whole body, so a stray member or a leaked settings key shows.
    fn body(reasoning: Option<Value>) -> Value {
        let mut body = json!({ "model": "new", "input": [{ "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }], "stream": true });
        if let Some(reasoning) = reasoning {
            body["reasoning"] = reasoning;
        }
        body
    }

    #[test]
    fn an_effort_is_sent_by_its_own_name_or_refused() {
        for level in OPENAI_LEVELS {
            let sent = encoded(Value::Null, json!({ "effort": level })).expect(level);
            assert_eq!(
                sent,
                body(Some(json!({ "effort": level, "summary": "auto" })))
            );
        }
        let listed = json!({ "reasoning": true, "options": ["low", "max", "ultra"] });
        for level in ["max", "ultra"] {
            let sent = encoded(listed.clone(), json!({ "effort": level })).expect(level);
            assert_eq!(
                sent,
                body(Some(json!({ "effort": level, "summary": "auto" })))
            );
            for caps in [Value::Null, json!({ "options": ["low"] })] {
                let why = encoded(caps, json!({ "effort": level })).expect_err(level);
                assert!(
                    why.contains(&format!("'{level}'")) && why.contains(WIRE),
                    "{why}"
                );
            }
        }
    }

    #[test]
    fn a_model_that_does_not_reason_or_offers_no_effort_gets_nothing_it_was_not_asked_for() {
        let summary =
            json!({ "effort": "high", "reasoning_effort": "high", "reasoning_summary": "auto" });
        assert_eq!(
            encoded(json!({ "reasoning": false }), summary),
            Ok(body(None))
        );
        assert_eq!(encoded(json!({ "options": [] }), json!({})), Ok(body(None)));
        assert!(
            encoded(json!({ "options": [] }), json!({ "effort": "low" })).is_err(),
            "an empty list has no effort to name"
        );
    }

    #[test]
    fn off_is_none_where_the_model_can_stop_refused_where_it_cannot_and_unsent_where_nobody_knows()
    {
        let off = json!({ "effort": "off", "reasoning_summary": "auto" });
        for caps in [
            json!({ "thinking_toggleable": true }),
            json!({ "options": ["none", "low"] }),
            json!({ "options": ["Off"] }),
        ] {
            assert_eq!(
                encoded(caps, off.clone()),
                Ok(body(Some(json!({ "effort": "none" }))))
            );
        }
        for caps in [
            json!({ "thinking_toggleable": false }),
            json!({ "options": ["low"] }),
        ] {
            assert!(
                encoded(caps, off.clone())
                    .expect_err("always on")
                    .contains("does not support disabling thinking")
            );
        }
        assert_eq!(encoded(Value::Null, off), Ok(body(None)));
    }
}
