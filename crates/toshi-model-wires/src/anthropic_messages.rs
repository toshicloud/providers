//! The anthropic-messages wire: encode a ModelRequest into Anthropic's Messages API request, decode its
//! SSE stream into ModelEvents, and classify a failed HTTP response into a ModelFailure.
//!
//! Pure: no sockets. [`AnthropicMessages`] is the one stateful part: it holds one [`Decoder`] per open stream,
//! opened on its first chunk and finished by its end.
//!
//! Two Anthropic rules shape the request: credentials never travel here (the caller adds them, so no
//! auth header is written), and max_tokens is required, so a request without one takes
//! [`DEFAULT_MAX_TOKENS`]. Thinking is off unless the caller asks for it; thinking false in the settings
//! says so in the body. Prompt caching is marked with cache_control breakpoints: after the last tool,
//! after the last stable system block, on the last conversation block before the turn-local notes, and on the
//! last block of an earlier message;
//! or, when the settings ask for automatic caching, by one top-level cache_control and no breakpoints.

use serde_json::Value;

use crate::common::{
    StreamWire, WireSpec, error_text, now_epoch_secs, retry_after_ms, status_class,
};
#[cfg(test)]
use crate::replay;
use crate::types;

mod blocks;
#[cfg(test)]
mod caching_and_preserved_thinking_tests;
mod citations;
mod context_mgmt;
#[cfg(test)]
mod context_mgmt_tests;
mod decode;
mod encode;
#[cfg(test)]
mod speed_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_multimodal;
mod thinking;
#[cfg(test)]
mod thinking_mode_tests;

pub(crate) use blocks::replayed;
#[cfg(test)]
use blocks::{base64_decode, mark_last_cacheable_message, tool_spec};
pub use citations::NativeCitation;
pub use decode::Decoder;
#[cfg(test)]
use encode::endpoint;
pub use encode::{CacheRetention, encode, realm, validate_preserved_thinking_blocks};
pub use thinking::{DEFAULT_THINKING_BUDGET, fit_budget};

/// The wire id in a provider entry's wire field.
pub const WIRE: &str = "anthropic-messages";

/// The max_tokens an encoded request carries when its settings name neither max_tokens nor
/// max_output_tokens. Anthropic's Messages API requires the field, so the wire must pick a number the
/// caller did not: this is the usual ceiling for one completion.
pub const DEFAULT_MAX_TOKENS: i64 = 4096;

/// The API version the anthropic-version header names: the one this wire's request and stream shapes are
/// written against, fixed until a later version changes them.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// The most prompt-cache breakpoints one request carries. Anthropic allows four, and the wire places up to
/// four (see [`encode`]).
pub const MAX_CACHE_BREAKPOINTS: usize = 4;

/// The most decode streams the wire holds at once, each counted from its first chunk to its end, whatever
/// its state. A new stream past it is refused in-band, SERVER_ERROR with failure class retryable; an open
/// one is never dropped.
pub use crate::stream_table::MAX_OPEN_STREAMS;

/// What this wire can do beyond the plain Messages request, for a caller that routes or compacts requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireCapabilities {
    /// A request may ask for automatic prompt caching: one top-level `cache_control` the provider places itself.
    pub supports_automatic_caching: bool,
    /// Replayed signed `thinking` and `redacted_thinking` blocks go out byte for byte as they came in.
    pub preserved_thinking_immutable: bool,
    /// A transcript carrying preserved thinking is compacted only by the provider's own compaction, never by
    /// rewriting its turns.
    pub requires_native_compaction_with_preserved_thinking: bool,
}

/// This wire's capabilities.
pub const CAPABILITIES: WireCapabilities = WireCapabilities {
    supports_automatic_caching: true,
    preserved_thinking_immutable: true,
    requires_native_compaction_with_preserved_thinking: true,
};

/// This wire's capabilities.
pub fn capabilities() -> WireCapabilities {
    CAPABILITIES
}

/// Classify a failed HTTP response: the provider's error.type first, then the status, then the wait it
/// asked for.
pub fn classify_response(response: &types::HttpResponse) -> types::ModelFailure {
    classify(response.status, &response.headers, &response.body)
}

/// Classify a failure the way [`classify_response`] does, from its parts.
pub fn classify(status: u32, headers: &[types::Header], body: &[u8]) -> types::ModelFailure {
    classify_at(status, headers, body, now_epoch_secs())
}

fn classify_at(
    status: u32,
    headers: &[types::Header],
    body: &[u8],
    now_secs: i64,
) -> types::ModelFailure {
    let text = String::from_utf8_lossy(body);
    let parsed: Option<Value> = serde_json::from_str(&text).ok();
    // Anthropic's failure body: {"type": "error", "error": {"type": "...", "message": "..."}}.
    let error = parsed.as_ref().and_then(|object| object.get("error"));
    let error_type = error
        .and_then(|error| error.get("type"))
        .and_then(Value::as_str)
        .or_else(|| {
            parsed
                .as_ref()
                .and_then(|object| object.get("type"))
                .and_then(Value::as_str)
        })
        .filter(|kind| *kind != "error");
    let json_message = error
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str);
    let (classify_message, message) = error_text(json_message, status, headers, &text, 300);
    let class_and_kind = error_type
        .and_then(|kind| anthropic_class(kind, &classify_message))
        .unwrap_or_else(|| class_for(status, &classify_message));
    types::ModelFailure {
        class: class_and_kind.0.to_string(),
        provider_code: error_type.unwrap_or_default().to_string(),
        message,
        retry_after_ms: retry_after_ms(headers, now_secs).unwrap_or(0),
        kind: class_and_kind.1,
        ..Default::default()
    }
}

/// The class and kind an Anthropic error.type names, or None for a type this wire doesn't know.
fn anthropic_class(error_type: &str, message: &str) -> Option<(&'static str, types::ErrorKind)> {
    use types::ErrorKind::{
        ClientError, ContextTooLong, PayloadTooLarge, RateLimited, ServerError, Unauthenticated,
    };
    Some(match error_type {
        "invalid_request_error" if is_overflow(message) => ("overflow", ContextTooLong),
        "invalid_request_error" => ("terminal", ClientError),
        "authentication_error" | "permission_error" => ("auth", Unauthenticated),
        "not_found_error" => ("unavailable", ClientError),
        "request_too_large" => ("terminal", PayloadTooLarge),
        "rate_limit_error" => ("rate_limited", RateLimited),
        "api_error" => ("retryable", ServerError),
        "overloaded_error" => ("overloaded", ServerError),
        _ => return None,
    })
}

/// The class and kind a status names, for a body with no error.type this wire knows.
fn class_for(status: u32, message: &str) -> (&'static str, types::ErrorKind) {
    if status == 400 && is_overflow(message) {
        ("overflow", types::ErrorKind::ContextTooLong)
    } else {
        status_class(status)
    }
}

/// Whether a failure message says the context window ran out, so the class is overflow rather than
/// terminal.
fn is_overflow(message: &str) -> bool {
    let message = message.to_lowercase();
    message.contains("context")
        || message.contains("too many tokens")
        || message.contains("too long")
}

/// This wire's pure core for [`StreamWire`]: its encode and classify, and the decoder its streams open
/// with. Encode and Classify are pure functions of their request; only the open streams are state.
#[derive(Default)]
pub struct AnthropicSpec;

/// The anthropic-messages wire: the shared [`StreamWire`] over this wire's [`AnthropicSpec`].
pub type AnthropicMessages = StreamWire<AnthropicSpec>;

impl WireSpec for AnthropicSpec {
    const WIRE: &'static str = WIRE;

    type Decoder = Decoder;

    fn encode(&self, request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
        encode(request, base_url)
    }

    fn classify(&self, response: &types::HttpResponse) -> types::ModelFailure {
        classify_response(response)
    }

    fn new_decoder(&self, realm: &str, _stream: &str) -> Decoder {
        Decoder::new(realm)
    }
}

#[cfg(test)]
mod retry_after_tests {
    use super::*;

    #[test]
    fn classify_parses_imf_fixdate_retry_after() {
        let header = |value: &str| types::Header {
            name: "Retry-After".to_string(),
            value: value.to_string(),
        };
        let fixed = [header("Sun, 06 Nov 1994 08:49:37 GMT")];
        assert_eq!(
            classify_at(429, &fixed, b"{}", 784_111_772).retry_after_ms,
            5000
        );
        assert_eq!(
            classify_at(429, &fixed, b"{}", 784_111_780).retry_after_ms,
            0
        );
        let future = [header("Fri, 31 Dec 9999 00:00:00 GMT")];
        assert!(classify(429, &future, b"{}").retry_after_ms > 0);
    }
}
