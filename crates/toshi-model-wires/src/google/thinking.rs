//! The Gemini request's thinking: a level or a token budget, never both, as the model says it takes them.
//!
//! The Interactions API has a `thinking_level` and nothing else, so a request there goes by level whatever the model
//! takes elsewhere. It has no level that means off: a model that can stop thinking gets no level and keeps its default,
//! and one that can't is refused as it is on generateContent.

use serde_json::Value;

use super::parts::{supports_minimal_thinking_level, uses_thinking_level};
use super::{WIRE, setting_int};
use crate::capabilities::{
    GOOGLE_LEVELS, ReasoningCaps, ThinkingMode, always_on, is_off, text, unsupported,
};
use crate::openai_chat::model_id;

/// What a request asks of the model's thinking.
#[derive(Debug, PartialEq, Eq)]
enum Thinking {
    /// Nothing.
    Unset,
    Off,
    /// Its own default, with the thoughts shown.
    Shown,
    Budget(i64),
    /// In lower case, or as the model lists it.
    Level(String),
}

/// Whether the model's thinking can be turned off: by its own word, by its options, or, when it says neither, unless its
/// family always thinks.
pub fn is_google_toggleable(caps: &ReasoningCaps, model: &str) -> bool {
    let listed = || {
        caps.options
            .as_ref()
            .map(|options| options.iter().any(|id| is_off(id)))
    };
    caps.thinking_toggleable.or_else(listed).unwrap_or_else(|| {
        let model = model_id(model).to_ascii_lowercase();
        let model = model.strip_prefix("models/").unwrap_or(&model);
        !(model.starts_with("gemini-2.5-pro")
            || (uses_thinking_level(model) && model.contains("-pro")))
    })
}

/// `named` as a level the model takes, in lower case or as the model lists it. Any other is refused.
pub fn thinking_level(caps: &ReasoningCaps, model: &str, named: &str) -> Result<String, String> {
    let minimal = caps.options.is_none()
        && supports_minimal_thinking_level(model)
        && named.trim().eq_ignore_ascii_case("minimal");
    if minimal {
        Ok("minimal".into())
    } else {
        caps.level(named, &GOOGLE_LEVELS, WIRE)
    }
}

fn thinking(settings: &Value, model: &str, interactions: bool) -> Result<Thinking, String> {
    let caps = ReasoningCaps::of(settings);
    if caps.non_reasoning() {
        return Ok(Thinking::Unset);
    }
    let asked = &settings["thinking"];
    let budget =
        setting_int(&settings["thinking_budget"]).or_else(|| setting_int(&asked["budget_tokens"]));
    let (level, effort) = (text(settings, "thinking_level"), text(settings, "effort"));
    let by_level = interactions
        || match caps.thinking_mode {
            Some(ThinkingMode::Level) => true,
            Some(ThinkingMode::Budget) => false,
            _ if level.is_some() => true,
            _ if budget.is_some() => false,
            _ => uses_thinking_level(model),
        };
    // The setting that speaks for the mode comes before the effort, which speaks for any.
    let named = if by_level {
        level.or(effort)
    } else {
        effort.or(level)
    };
    let off = match (by_level, level, budget) {
        (true, None, Some(0)) | (false, _, Some(0)) => true,
        (false, _, Some(_)) => false,
        _ => named.is_some_and(is_off),
    };
    if *asked == false || asked["type"] == "disabled" || off {
        return if is_google_toggleable(&caps, model) {
            Ok(Thinking::Off)
        } else {
            Err(format!("{} / thinkingBudget: 0", always_on(WIRE)))
        };
    }
    if let Some(budget) = budget.filter(|_| !by_level) {
        return Ok(if budget < 0 {
            Thinking::Unset
        } else {
            Thinking::Budget(budget)
        });
    }
    let Some(named) = named else {
        let shown = *asked == true || settings["include_thoughts"] == true;
        return Ok(if shown {
            Thinking::Shown
        } else {
            Thinking::Unset
        });
    };
    if by_level {
        return thinking_level(&caps, model, named).map(Thinking::Level);
    }
    if caps.leaves_out(named) {
        return Err(unsupported(named, WIRE));
    }
    Ok(Thinking::Budget(
        match named.to_ascii_lowercase().as_str() {
            "minimal" | "low" => 2048,
            "medium" => 8192,
            "high" => 16384,
            "max" | "xhigh" => 32768,
            _ => return Err(unsupported(named, WIRE)),
        },
    ))
}

/// generateContent's `thinkingConfig`.
pub(super) fn config(settings: &Value, model: &str) -> Result<Option<String>, String> {
    let member = match thinking(settings, model, false)? {
        Thinking::Unset => return Ok(None),
        Thinking::Off => return Ok(Some(r#"{"thinkingBudget":0}"#.into())),
        Thinking::Shown => return Ok(Some(r#"{"includeThoughts":true}"#.into())),
        Thinking::Budget(budget) => format!(r#""thinkingBudget":{budget}"#),
        Thinking::Level(level) => format!(
            r#""thinkingLevel":{}"#,
            Value::String(level.to_ascii_uppercase())
        ),
    };
    let shown = if settings["include_thoughts"] == false {
        ""
    } else {
        r#","includeThoughts":true"#
    };
    Ok(Some(format!("{{{member}{shown}}}")))
}

/// The Interactions API's `thinking_level`.
pub(super) fn interactions_level(settings: &Value, model: &str) -> Result<Option<String>, String> {
    Ok(match thinking(settings, model, true)? {
        Thinking::Level(level) => Some(level.to_ascii_lowercase()),
        _ => None,
    })
}

/// [`config`] for a model nothing is known of.
#[cfg(test)]
pub(super) fn thinking_config(settings: &Value) -> Option<String> {
    config(settings, "").expect("an effort any model takes")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::capabilities::SETTING;
    use crate::test_support::{body_of, encoded_with};

    /// The whole generation config the encoded body carries, under either API's name for it.
    fn encoded(model: &str, caps: Value, mut settings: Value) -> Result<Value, String> {
        if !caps.is_null() {
            settings[SETTING] = caps;
        }
        let request = json!({ "modelRef": format!("google/{model}"), "steps": [{ "kind": "STEP_KIND_USER", "parts": [{ "text": "hi" }] }], "settings": settings });
        let encoded = encoded_with(
            request,
            "https://generativelanguage.googleapis.com/v1beta",
            super::super::encode,
        );
        if let Some(error) = encoded.error.as_ref() {
            return Err(error.message.clone());
        }
        let body = body_of(&encoded);
        assert!(!body.to_string().contains(SETTING), "{body}");
        Ok(body
            .get("generationConfig")
            .or_else(|| body.get("generation_config"))
            .cloned()
            .unwrap_or_default())
    }

    fn level(level: &str) -> Value {
        json!({ "thinkingConfig": { "thinkingLevel": level, "includeThoughts": true } })
    }

    fn budget(budget: i64) -> Value {
        json!({ "thinkingConfig": { "thinkingBudget": budget, "includeThoughts": true } })
    }

    #[test]
    fn a_request_goes_by_level_or_by_budget_as_the_model_says_then_the_caller_then_its_name() {
        let both = json!({ "thinking_level": "low", "thinking_budget": 4096 });
        let (levels, budgets) = (
            json!({ "thinking_mode": "level" }),
            json!({ "thinking_mode": "budget" }),
        );
        for (model, caps, settings, sent) in [
            (
                "gemini-2.5-flash",
                levels.clone(),
                json!({ "effort": "high" }),
                level("HIGH"),
            ),
            (
                "gemini-3-pro",
                budgets.clone(),
                json!({ "effort": "high" }),
                budget(16384),
            ),
            ("gemini-3-pro", budgets.clone(), both.clone(), budget(4096)),
            (
                "gemini-3-pro",
                budgets,
                json!({ "thinking_level": "medium" }),
                budget(8192),
            ),
            ("gemini-2.5-pro", levels, both.clone(), level("LOW")),
            ("gemini-2.5-pro", Value::Null, both, level("LOW")),
            (
                "gemini-3-pro",
                Value::Null,
                json!({ "thinking_budget": 4096, "effort": "low" }),
                budget(4096),
            ),
            (
                "gemini-3-pro",
                Value::Null,
                json!({ "effort": "low" }),
                level("LOW"),
            ),
            (
                "brand-new",
                Value::Null,
                json!({ "effort": "low" }),
                budget(2048),
            ),
        ] {
            assert_eq!(
                encoded(model, caps, settings.clone()),
                Ok(sent),
                "{model} {settings}"
            );
        }
    }

    #[test]
    fn a_level_is_sent_by_its_own_name_or_refused() {
        let interactions = |effort: &str| json!({ "api_mode": "interactions", "effort": effort });
        for effort in ["minimal", "max", "xhigh", "ultra"] {
            for settings in [
                json!({ "effort": effort }),
                json!({ "thinking_level": effort }),
                interactions(effort),
            ] {
                assert!(
                    encoded("gemini-3-pro", Value::Null, settings.clone())
                        .expect_err(effort)
                        .contains(&format!("'{effort}'")),
                    "{settings}"
                );
            }
            let listed = json!({ "options": [effort] });
            assert_eq!(
                encoded("gemini-3-pro", listed.clone(), json!({ "effort": effort })),
                Ok(level(&effort.to_uppercase()))
            );
            assert_eq!(
                encoded("gemini-3-pro", listed, interactions(effort)),
                Ok(json!({ "thinking_level": effort }))
            );
        }
        assert_eq!(
            encoded("gemini-3-flash", Value::Null, interactions("minimal")),
            Ok(json!({ "thinking_level": "minimal" }))
        );
        assert!(
            encoded(
                "gemini-3-flash",
                json!({ "options": ["low"] }),
                json!({ "effort": "minimal" })
            )
            .is_err(),
            "its list is the whole of it"
        );
        assert!(
            encoded(
                "gemini-2.5-flash",
                Value::Null,
                json!({ "effort": "ultra" })
            )
            .is_err(),
            "no budget stands for it"
        );
        assert!(
            encoded(
                "gemini-2.5-flash",
                json!({ "options": ["low", "high"] }),
                json!({ "effort": "medium" })
            )
            .is_err(),
            "nor for one it leaves out"
        );
    }

    #[test]
    fn off_is_a_zero_budget_alone_where_the_model_can_stop_and_refused_where_it_cannot() {
        let zero = json!({ "thinkingConfig": { "thinkingBudget": 0 } });
        let toggles = json!({ "thinking_toggleable": true });
        for off in [
            json!({ "effort": "off" }),
            json!({ "thinking": false }),
            json!({ "thinking": { "type": "disabled" } }),
            json!({ "thinking_budget": 0 }),
        ] {
            let mut interactions = off.clone();
            interactions["api_mode"] = json!("interactions");
            for (model, caps) in [
                ("gemini-2.5-flash", Value::Null),
                ("gemini-3-flash", Value::Null),
                ("brand-new", Value::Null),
                ("gemini-3-pro", toggles.clone()),
                ("gemini-3-pro", json!({ "options": ["off", "low"] })),
                ("gemini-3-flash", json!({ "thinking_mode": "level" })),
            ] {
                assert_eq!(
                    encoded(model, caps.clone(), off.clone()),
                    Ok(zero.clone()),
                    "{model} {off}"
                );
                assert_eq!(
                    encoded(model, caps, interactions.clone()),
                    Ok(Value::Null),
                    "{model}: no level means off"
                );
            }
            for (model, caps) in [
                ("gemini-2.5-pro", Value::Null),
                ("gemini-3-pro", Value::Null),
                ("gemini-3.1-pro-preview", Value::Null),
                ("gemini-4-pro", Value::Null),
                ("gemini-2.5-flash", json!({ "thinking_toggleable": false })),
                ("gemini-2.5-flash", json!({ "options": ["low"] })),
            ] {
                for settings in [&off, &interactions] {
                    let why = encoded(model, caps.clone(), settings.clone()).expect_err(model);
                    assert!(
                        why.contains("does not support disabling thinking"),
                        "{model}: {why}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_model_that_does_not_think_gets_no_thinking_field() {
        for settings in [
            json!({ "effort": "high" }),
            json!({ "thinking": true }),
            json!({ "thinking_budget": 0 }),
            json!({ "thinking_level": "high", "api_mode": "interactions" }),
        ] {
            assert_eq!(
                encoded("gemini-3-pro", json!({ "reasoning": false }), settings),
                Ok(Value::Null)
            );
        }
    }
}
