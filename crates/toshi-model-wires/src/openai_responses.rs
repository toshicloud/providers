//! The openai-responses wire: encode a ModelRequest, decode its SSE stream into ModelEvents, and
//! classify failures. Only [`OpenAiResponses`] holds state, one decoder per open stream.

use serde_json::Value;

use crate::openai_chat::origin;
use crate::replay;
use crate::types;

mod classify;
mod context_mgmt;
mod custom_tools;
mod decode;
mod encode;
mod inline_tools;
mod reasoning;
pub mod siwc;

#[cfg(test)]
mod inline_tools_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod upgrades_2026_tests;

pub use classify::*;
pub use context_mgmt::encode_steer_frame;
pub use custom_tools::{body_has_custom_tool, is_run_code_custom_active_request};
pub use decode::*;
pub use encode::*;

/// The wire id in a provider entry's wire field.
pub const WIRE: &str = "openai-responses";

/// The most decode streams this wire holds at once.
pub use crate::stream_table::MAX_OPEN_STREAMS;

/// Computes total tokens for OpenAI Responses usage without double-counting encrypted reasoning
/// tokens (since `completion_tokens` already includes `reasoning_tokens`).
#[must_use]
pub fn effective_total_tokens(usage: &types::Usage) -> i64 {
    replay::openai_responses_total_tokens(
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.reasoning_tokens,
    )
}

/// The wire id and the endpoint's origin, which together scope reasoning replay. A `ws://` or `wss://`
/// address shares the realm of its `http://` or `https://` form, so reasoning replays across both transports.
pub fn realm(base_url: &str) -> Option<String> {
    origin(&http_form(base_url.trim())).map(|origin| format!("{WIRE}@{origin}"))
}

/// The address's scheme, lowercased, if it has one.
fn scheme(base: &str) -> Option<String> {
    base.split_once("://")
        .map(|(scheme, _)| scheme.to_ascii_lowercase())
}

/// The `http(s)://` form of a `ws(s)://` address; any other address as it is.
pub(crate) fn http_form(base: &str) -> String {
    match base.split_once("://") {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("wss") => format!("https://{rest}"),
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("ws") => format!("http://{rest}"),
        _ => base.to_string(),
    }
}

/// Whether a request goes over the Responses API's WebSocket mode: the settings ask for it, or the base_url
/// is a `ws://` or `wss://` address. Otherwise the request is the plain HTTP SSE one. `transport: "http"`
/// overrides a `ws(s)://` address, so a WebSocket provider entry can fall back to SSE over its `http(s)` form.
pub fn websocket_mode(settings: &Value, base: &str) -> bool {
    let transport = settings["transport"].as_str();
    if transport == Some("http") {
        return false;
    }
    transport == Some("websocket") || matches!(scheme(base).as_deref(), Some("ws" | "wss"))
}

/// The WebSocket endpoint: `https` becomes `wss`, `http` becomes `ws`, a `ws(s)` address stays, and
/// `/responses` is appended unless the address already ends in it.
fn ws_endpoint(base: &str) -> String {
    let url = match base.split_once("://") {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("https") => format!("wss://{rest}"),
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("http") => format!("ws://{rest}"),
        _ => base.to_string(),
    };
    endpoint(&url)
}

pub(crate) use crate::common::{list, setting_int, string};

fn preservation_setting(settings: &Value) -> Option<bool> {
    if settings["requires_preserved_thinking"].as_bool() == Some(true)
        || settings["features"]["requires_preserved_thinking"].as_bool() == Some(true)
    {
        return Some(true);
    }
    settings["preserve_reasoning"]
        .as_bool()
        .or_else(|| settings["reasoning"]["preserve"].as_bool())
        .or_else(|| settings["preserve_thinking"].as_bool())
        .or_else(|| settings["features"]["preserve_thinking"].as_bool())
}
