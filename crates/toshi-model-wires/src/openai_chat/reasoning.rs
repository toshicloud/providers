//! The chat request's reasoning fields: `reasoning_effort` and `thinking` for an OpenAI-compatible server, and
//! `reasoning_effort` alone for Ollama, whose `/v1/chat/completions` reads no other.

use serde_json::{Value, json};

use crate::capabilities::{OLLAMA_LEVELS, OPENAI_LEVELS, ReasoningCaps, always_on, is_off, text};

/// Set the reasoning fields `settings` ask for on `body`. Fails on an effort the model has no way to take.
pub(super) fn set_members(body: &mut Value, settings: &Value, wire: &str) -> Result<(), String> {
    let caps = ReasoningCaps::of(settings);
    if caps.non_reasoning() {
        return Ok(());
    }
    if wire == crate::ollama::WIRE {
        return ollama(body, settings, &caps);
    }
    let stopped = settings["thinking"] == false;
    if stopped {
        body["thinking"] = json!({ "type": "disabled" });
    }
    if text(settings, "reasoning_effort").is_some() {
        body["reasoning_effort"] = settings["reasoning_effort"].clone();
    } else if let Some(effort) = text(settings, "effort") {
        if !is_off(effort) {
            body["reasoning_effort"] = json!(caps.level(effort, &OPENAI_LEVELS, wire)?);
        } else if !stopped {
            match caps.toggleable() {
                Some(true) => body["reasoning_effort"] = json!("none"),
                Some(false) => return Err(always_on(wire)),
                // It may refuse `none`, so it is left to its default.
                None => {}
            }
        }
    }
    Ok(())
}

/// Ollama's one spelling, `reasoning_effort`: `none` stops the thinking and a level names how much. A request that only
/// says to think says nothing, since a model that thinks does so by default.
fn ollama(body: &mut Value, settings: &Value, caps: &ReasoningCaps) -> Result<(), String> {
    let (think, thinking) = (&settings["think"], &settings["thinking"]);
    let (level, explicit, effort) = (
        text(settings, "think"),
        text(settings, "reasoning_effort"),
        text(settings, "effort"),
    );
    let stopped = || {
        *think == false
            || *thinking == false
            || thinking["type"] == "disabled"
            || [explicit, effort].into_iter().flatten().any(is_off)
    };
    if level.map_or_else(stopped, is_off) {
        if caps.toggleable() == Some(false) {
            return Err(always_on(crate::ollama::WIRE));
        }
        body["reasoning_effort"] = json!("none");
    } else if let Some(level) = level.or(explicit).or(effort) {
        body["reasoning_effort"] = json!(caps.level(level, &OLLAMA_LEVELS, crate::ollama::WIRE)?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::SETTING;
    use crate::test_support::{body_of, encoded_with};
    use crate::{ollama, openai_chat};

    /// The body's members besides the ones every request has.
    fn encoded(wire: &str, caps: Value, mut settings: Value) -> Result<Value, String> {
        if !caps.is_null() {
            settings[SETTING] = caps;
        }
        let request = json!({ "modelRef": "p/new", "steps": [{ "kind": "STEP_KIND_USER", "parts": [{ "text": "hi" }] }], "settings": settings });
        let encode = if wire == ollama::WIRE {
            ollama::encode
        } else {
            openai_chat::encode
        };
        let encoded = encoded_with(request, "http://127.0.0.1:11434/v1", encode);
        if let Some(error) = encoded.error.as_ref() {
            return Err(error.message.clone());
        }
        let mut body = body_of(&encoded);
        for (key, value) in [
            ("model", json!("new")),
            ("messages", json!([{ "role": "user", "content": "hi" }])),
            ("stream", json!(true)),
            ("stream_options", json!({ "include_usage": true })),
        ] {
            assert_eq!(
                body.as_object_mut().and_then(|members| members.remove(key)),
                Some(value)
            );
        }
        Ok(body)
    }

    #[test]
    fn a_chat_effort_is_sent_by_its_own_name_or_refused() {
        let chat = |caps, settings| encoded(openai_chat::WIRE, caps, settings);
        for level in OPENAI_LEVELS {
            assert_eq!(
                chat(Value::Null, json!({ "effort": level })),
                Ok(json!({ "reasoning_effort": level }))
            );
        }
        for level in ["max", "ultra"] {
            assert_eq!(
                chat(
                    json!({ "options": ["max", "ultra"] }),
                    json!({ "effort": level })
                ),
                Ok(json!({ "reasoning_effort": level }))
            );
            assert!(
                chat(Value::Null, json!({ "effort": level }))
                    .expect_err(level)
                    .contains(&format!("'{level}'"))
            );
        }
        let all = json!({ "effort": "high", "reasoning_effort": "high", "thinking": false });
        assert_eq!(chat(json!({ "reasoning": false }), all), Ok(json!({})));
    }

    #[test]
    fn a_chat_model_is_told_to_stop_only_in_a_way_it_takes() {
        let chat = |caps, settings| encoded(openai_chat::WIRE, caps, settings);
        let off = json!({ "effort": "off" });
        assert_eq!(
            chat(json!({ "options": ["off", "low"] }), off.clone()),
            Ok(json!({ "reasoning_effort": "none" }))
        );
        assert_eq!(
            chat(json!({ "thinking_toggleable": true }), off.clone()),
            Ok(json!({ "reasoning_effort": "none" }))
        );
        assert!(chat(json!({ "thinking_toggleable": false }), off.clone()).is_err());
        assert_eq!(chat(Value::Null, off), Ok(json!({})));
        let both = json!({ "effort": "off", "thinking": false });
        assert_eq!(
            chat(json!({ "thinking_toggleable": false }), both),
            Ok(json!({ "thinking": { "type": "disabled" } }))
        );
    }

    #[test]
    fn ollama_is_told_by_a_reasoning_effort_alone() {
        let ollama = |caps, settings| encoded(ollama::WIRE, caps, settings);
        for settings in [
            json!({ "effort": "off" }),
            json!({ "thinking": false }),
            json!({ "thinking": { "type": "disabled" }, "effort": "high" }),
            json!({ "think": false, "reasoning_effort": "high" }),
            json!({ "think": "none", "effort": "high" }),
            json!({ "reasoning_effort": "none" }),
            json!({ "reasoning_effort": "off" }),
        ] {
            assert_eq!(
                ollama(Value::Null, settings.clone()),
                Ok(json!({ "reasoning_effort": "none" })),
                "{settings}"
            );
            assert!(
                ollama(json!({ "options": ["low", "high"] }), settings.clone())
                    .expect_err("always on")
                    .contains("does not support disabling thinking")
            );
        }
        for level in OLLAMA_LEVELS {
            for key in ["effort", "think", "reasoning_effort"] {
                assert_eq!(
                    ollama(Value::Null, json!({ key: level })),
                    Ok(json!({ "reasoning_effort": level })),
                    "{key}"
                );
            }
        }
        assert_eq!(
            ollama(
                json!({ "options": ["xhigh"] }),
                json!({ "effort": "xhigh" })
            ),
            Ok(json!({ "reasoning_effort": "xhigh" }))
        );
        for level in ["minimal", "max", "xhigh", "ultra"] {
            for key in ["effort", "think", "reasoning_effort"] {
                assert!(
                    ollama(Value::Null, json!({ key: level }))
                        .expect_err(level)
                        .contains(&format!("'{level}'")),
                    "{key}"
                );
            }
        }
        for on in [json!({ "think": true }), json!({ "thinking": true })] {
            assert_eq!(
                ollama(Value::Null, on.clone()),
                Ok(json!({})),
                "{on}: a model that thinks does so by default"
            );
        }
        assert_eq!(
            ollama(Value::Null, json!({ "think": "high", "effort": "low" })),
            Ok(json!({ "reasoning_effort": "high" }))
        );
        assert_eq!(
            ollama(Value::Null, json!({ "think": true, "effort": "low" })),
            Ok(json!({ "reasoning_effort": "low" })),
            "a pinned effort is never dropped"
        );
        assert_eq!(
            ollama(
                Value::Null,
                json!({ "reasoning_effort": "low", "effort": "high" })
            ),
            Ok(json!({ "reasoning_effort": "low" }))
        );
        let all = json!({ "effort": "high", "think": true, "thinking": true, "reasoning_effort": "high" });
        assert_eq!(ollama(json!({ "reasoning": false }), all), Ok(json!({})));
    }
}
