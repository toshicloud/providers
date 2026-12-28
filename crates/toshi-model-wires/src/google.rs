//! The Google Gemini wire: encode a ModelRequest as a Generative Language API request (generateContent, or
//! the Interactions API when the settings or the base_url ask for it), decode either SSE stream into
//! ModelEvents, and classify failures. Only [`Google`] holds state, one decoder per open
//! stream.

#[cfg(test)]
use serde_json::Value;
use serde_json::json;

use crate::common::{StreamWire, WireSpec};
use crate::openai_chat::origin;
use crate::types;

pub(crate) use crate::common::{list, setting_int, string};

mod classify;
mod decode;
mod encode;
mod parts;
#[cfg(test)]
mod tests;
mod thinking;
#[cfg(test)]
mod upgrades_2026_tests;

pub use classify::{classify, classify_response};
#[cfg(test)]
use classify::{classify_error, duration_ms, has_per_day_quota, is_overflow};
pub use decode::Decoder;
pub use encode::encode;
#[cfg(test)]
use parts::tool_spec;
pub use parts::uses_thinking_level;
#[cfg(test)]
use thinking::thinking_config;
pub use thinking::{is_google_toggleable, thinking_level};

/// The wire id in a provider entry's wire field.
pub const WIRE: &str = "google";

/// The most decode streams this wire holds at once.
pub use crate::stream_table::MAX_OPEN_STREAMS;

/// The wire id and the endpoint's origin, which together scope reasoning replay.
pub fn realm(base_url: &str) -> Option<String> {
    origin(base_url).map(|origin| format!("{WIRE}@{origin}"))
}

/// The contents of a request body, consecutive same-role parts kept in one content.
#[derive(Default)]
struct Body {
    contents: Vec<(String, Vec<String>)>,
}

impl Body {
    fn add(&mut self, role: &str, part: String) {
        if let Some((last, parts)) = self.contents.last_mut()
            && last == role
        {
            parts.push(part);
            return;
        }
        self.contents.push((role.to_string(), vec![part]));
    }

    /// Give the function responses of a content that also holds other parts a content of their own, ahead
    /// of the rest: Vertex AI refuses the two in one content, which the Gemini Developer API accepts.
    fn separate_function_responses(&mut self) {
        for (role, parts) in std::mem::take(&mut self.contents) {
            let (responses, rest): (Vec<_>, Vec<_>) = parts
                .into_iter()
                .partition(|part| part.starts_with(r#"{"functionResponse":"#));
            for parts in [responses, rest] {
                if !parts.is_empty() {
                    self.contents.push((role.clone(), parts));
                }
            }
        }
    }

    fn render(&self) -> String {
        self.render_with("parts")
    }

    /// The contents, each role's items under `key`: `parts` for generateContent, `content` for Interactions.
    fn render_with(&self, key: &str) -> String {
        let mut out = String::from("[");
        for (at, (role, parts)) in self.contents.iter().enumerate() {
            if at > 0 {
                out.push(',');
            }
            out.push_str(&format!(r#"{{"role":{},{}:["#, json!(role), json!(key)));
            out.push_str(&parts.join(","));
            out.push_str("]}");
        }
        out.push(']');
        out
    }
}

/// The google wire's spec: encode and classify are pure functions of their request; only the open
/// streams are state, held by [`StreamWire`].
#[derive(Default)]
pub struct GoogleSpec;

impl WireSpec for GoogleSpec {
    const WIRE: &'static str = WIRE;

    type Decoder = Decoder;

    fn encode(&self, request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
        encode(request, base_url)
    }

    fn classify(&self, response: &types::HttpResponse) -> types::ModelFailure {
        classify_response(response)
    }

    fn new_decoder(&self, realm: &str, stream: &str) -> Decoder {
        Decoder::new(realm, stream)
    }
}

/// The google wire. Only its open decode streams hold state.
pub type Google = StreamWire<GoogleSpec>;

impl crate::Decoder for Decoder {
    fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse {
        Decoder::push(self, chunk)
    }

    fn finish(&mut self) -> types::DecodeResponse {
        Decoder::finish(self)
    }
}

#[cfg(test)]
mod negative_budget {
    use serde_json::json;

    use super::thinking_config;

    #[test]
    fn a_negative_thinking_budget_suppresses_thinking_config_over_effort() {
        for budget in [json!(-1), json!(-1.0), json!("-1")] {
            assert_eq!(
                thinking_config(&json!({"effort": "high", "thinking_budget": budget})),
                None,
                "{budget}"
            );
            assert_eq!(
                thinking_config(&json!({"effort": "high", "thinking": {"budget_tokens": budget}})),
                None,
                "{budget}"
            );
        }
        assert_eq!(
            thinking_config(&json!({"effort": "high"})).as_deref(),
            Some(r#"{"thinkingBudget":16384,"includeThoughts":true}"#)
        );
    }
}
