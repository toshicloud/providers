//! What a model says of its reasoning, as every wire's encoder reads it.
//!
//! The caller writes these facts under one settings key, [`SETTING`], from its model catalog. The encoders read
//! them there to choose a request's reasoning fields; no encoder copies the key into a body. A fact that is `None` is
//! unknown, and an encoder then does what it did for a model nothing describes.

use serde_json::{Map, Value, json};

/// The settings key a model's reasoning facts are read from.
pub const SETTING: &str = "toshi_model_capabilities";

/// The efforts any model on OpenAI's wires may be sent. `max` is no name of the APIs' own, so only a model that lists it
/// gets it.
pub const OPENAI_LEVELS: [&str; 5] = ["minimal", "low", "medium", "high", "xhigh"];

/// The levels any Ollama model that thinks may be sent.
pub const OLLAMA_LEVELS: [&str; 3] = ["low", "medium", "high"];

/// The efforts `output_config.effort` takes on any Claude model with adaptive thinking.
pub const ANTHROPIC_ADAPTIVE_LEVELS: [&str; 5] = ["low", "medium", "high", "max", "xhigh"];

/// The levels every Gemini model that takes one takes.
pub const GOOGLE_LEVELS: [&str; 3] = ["low", "medium", "high"];

/// The efforts that ask for no reasoning.
pub fn is_off(effort: &str) -> bool {
    matches!(effort.trim().to_ascii_lowercase().as_str(), "off" | "none")
}

/// How a model is told to think.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingMode {
    /// It decides how much, by the request's effort.
    Adaptive,
    /// By a token budget.
    Budget,
    /// By a named level.
    Level,
    /// On or off, and nothing between.
    Toggle,
}

impl ThinkingMode {
    pub fn parse(value: &Value) -> Option<Self> {
        match value.as_str()?.trim().to_ascii_lowercase().as_str() {
            "adaptive" => Some(Self::Adaptive),
            "budget" => Some(Self::Budget),
            "level" => Some(Self::Level),
            "toggle" => Some(Self::Toggle),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Budget => "budget",
            Self::Level => "level",
            Self::Toggle => "toggle",
        }
    }
}

/// A model's reasoning facts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReasoningCaps {
    pub reasoning: Option<bool>,
    /// The efforts it offers. `Some` of an empty list says that there are none to pick.
    pub options: Option<Vec<String>>,
    /// The effort the call pinned that the entry maps by hand, which the model takes beside what `options` say.
    pub mapped: Option<String>,
    pub thinking_mode: Option<ThinkingMode>,
    /// Whether its thinking can be turned off.
    pub thinking_toggleable: Option<bool>,
}

impl ReasoningCaps {
    /// The facts in `settings`. A thinking mode they leave out is the one a caller sets itself, with `thinking_mode` or
    /// `supports_adaptive_thinking`.
    pub fn of(settings: &Value) -> Self {
        let said = &settings[SETTING];
        let adaptive =
            || (settings["supports_adaptive_thinking"] == true).then_some(ThinkingMode::Adaptive);
        Self {
            reasoning: said["reasoning"].as_bool(),
            options: said["options"].as_array().map(|ids| {
                ids.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            }),
            mapped: said["mapped"].as_str().map(str::to_owned),
            thinking_mode: ThinkingMode::parse(&said["thinking_mode"])
                .or_else(|| ThinkingMode::parse(&settings["thinking_mode"]))
                .or_else(adaptive),
            thinking_toggleable: said["thinking_toggleable"].as_bool(),
        }
    }

    /// The value [`SETTING`] holds for these facts; `None` when nothing is known.
    pub fn to_setting(&self) -> Option<Value> {
        let mut said = Map::new();
        if let Some(reasoning) = self.reasoning {
            said.insert("reasoning".into(), json!(reasoning));
        }
        if let Some(options) = &self.options {
            said.insert("options".into(), json!(options));
        }
        if let Some(mapped) = &self.mapped {
            said.insert("mapped".into(), json!(mapped));
        }
        if let Some(mode) = self.thinking_mode {
            said.insert("thinking_mode".into(), json!(mode.as_str()));
        }
        if let Some(toggleable) = self.thinking_toggleable {
            said.insert("thinking_toggleable".into(), json!(toggleable));
        }
        (!said.is_empty()).then_some(Value::Object(said))
    }

    /// Whether the model says it doesn't reason: a request to it carries no reasoning field.
    pub fn non_reasoning(&self) -> bool {
        self.reasoning == Some(false)
    }

    /// Whether a request nobody set a reasoning field on must carry none: the model doesn't reason, or offers no effort.
    pub fn takes_no_defaults(&self) -> bool {
        self.non_reasoning() || self.options.as_deref().is_some_and(<[String]>::is_empty)
    }

    /// Whether the model's thinking can be turned off, by its own word or by an `off` or `none` among its efforts.
    pub fn toggleable(&self) -> Option<bool> {
        let listed = || {
            self.options
                .as_ref()
                .filter(|options| !options.is_empty())
                .map(|options| options.iter().any(|id| is_off(id)))
        };
        self.thinking_toggleable.or_else(listed)
    }

    /// `effort` as the model lists it or its entry maps it, matched in any case.
    pub fn listed(&self, effort: &str) -> Option<&str> {
        let effort = effort.trim();
        self.options
            .iter()
            .flatten()
            .chain(&self.mapped)
            .find(|id| id.eq_ignore_ascii_case(effort))
            .map(String::as_str)
    }

    /// Whether the model lists its efforts and `effort` is none of them: a list is the whole of it.
    pub fn leaves_out(&self, effort: &str) -> bool {
        self.options.is_some() && self.listed(effort).is_none()
    }

    /// `effort` as a wire that names efforts sends it: as the model lists it, or one of the wire's own `levels` when the
    /// model lists nothing. Any other is refused, never sent as another effort or left out.
    pub fn level(&self, effort: &str, levels: &[&str], wire: &str) -> Result<String, String> {
        if let Some(listed) = self.listed(effort) {
            return Ok(listed.to_owned());
        }
        let level = effort.trim().to_ascii_lowercase();
        if !self.leaves_out(effort) && levels.contains(&level.as_str()) {
            Ok(level)
        } else {
            Err(unsupported(effort, wire))
        }
    }
}

/// Why `effort` isn't sent.
pub fn unsupported(effort: &str, wire: &str) -> String {
    format!(
        "effort '{}' isn't supported on the {wire} wire for this model, which doesn't list it in its reasoning options",
        effort.trim()
    )
}

/// Why an effort of `off` isn't sent.
pub fn always_on(wire: &str) -> String {
    format!(
        "effort 'off' isn't supported on the {wire} wire for this model: the model does not support disabling thinking"
    )
}

/// A setting's trimmed text, when it has any.
pub(crate) fn text<'a>(settings: &'a Value, key: &str) -> Option<&'a str> {
    settings[key]
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_facts_survive_the_settings_they_travel_in_and_an_empty_list_is_not_an_unknown_one() {
        for caps in [
            ReasoningCaps {
                reasoning: Some(false),
                ..Default::default()
            },
            ReasoningCaps {
                options: Some(Vec::new()),
                ..Default::default()
            },
            ReasoningCaps {
                reasoning: Some(true),
                options: Some(vec!["low".into(), "Ultra".into()]),
                mapped: Some("max".into()),
                thinking_mode: Some(ThinkingMode::Level),
                thinking_toggleable: Some(false),
            },
        ] {
            assert_eq!(
                ReasoningCaps::of(&json!({ SETTING: caps.to_setting() })),
                caps
            );
        }
        assert_eq!(ReasoningCaps::default().to_setting(), None);
        assert_eq!(ReasoningCaps::of(&Value::Null), ReasoningCaps::default());
    }

    #[test]
    fn a_list_of_efforts_is_the_whole_of_it_and_the_wires_own_stand_in_only_for_none() {
        let level = |options: Option<&[&str]>, mapped: Option<&str>, effort: &str| {
            let options = options.map(|ids| ids.iter().map(|id| (*id).to_owned()).collect());
            ReasoningCaps {
                options,
                mapped: mapped.map(str::to_owned),
                ..Default::default()
            }
            .level(effort, &OPENAI_LEVELS, "w")
            .ok()
        };
        assert_eq!(
            level(Some(&["low", "High"]), None, " high "),
            Some("High".into())
        );
        assert_eq!(
            (
                level(Some(&["low", "high"]), None, "medium"),
                level(Some(&[]), None, "medium")
            ),
            (None, None)
        );
        assert_eq!(
            (level(None, None, "Medium"), level(None, None, "max")),
            (Some("medium".into()), None)
        );
        assert_eq!(
            (
                level(None, Some("max"), "max"),
                level(None, Some("max"), "low")
            ),
            (Some("max".into()), Some("low".into()))
        );
        assert_eq!(
            (
                level(Some(&[]), Some("max"), "max"),
                level(Some(&[]), Some("max"), "low")
            ),
            (Some("max".into()), None)
        );
    }

    #[test]
    fn a_callers_own_thinking_mode_fills_in_only_what_the_model_leaves_unsaid() {
        let mode = |settings: Value| ReasoningCaps::of(&settings).thinking_mode;
        assert_eq!(
            mode(json!({ "thinking_mode": "adaptive" })),
            Some(ThinkingMode::Adaptive)
        );
        assert_eq!(
            mode(json!({ "supports_adaptive_thinking": true })),
            Some(ThinkingMode::Adaptive)
        );
        assert_eq!(
            mode(
                json!({ "supports_adaptive_thinking": true, SETTING: { "thinking_mode": "budget" } })
            ),
            Some(ThinkingMode::Budget)
        );
        assert_eq!(
            mode(json!({ "supports_adaptive_thinking": false, "thinking_mode": "sideways" })),
            None
        );
    }

    #[test]
    fn whether_thinking_turns_off_is_the_models_word_then_its_options() {
        let of = |options: Option<&[&str]>, thinking_toggleable| {
            let options = options.map(|ids| ids.iter().map(|id| (*id).to_owned()).collect());
            ReasoningCaps {
                options,
                thinking_toggleable,
                ..Default::default()
            }
            .toggleable()
        };
        assert_eq!(
            (of(Some(&["low", "NONE"]), None), of(Some(&["low"]), None)),
            (Some(true), Some(false))
        );
        assert_eq!((of(Some(&[]), None), of(None, None)), (None, None));
        assert_eq!(of(Some(&["low"]), Some(true)), Some(true));
    }
}
