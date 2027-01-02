#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod anthropic_messages;
pub mod capabilities;
#[cfg(test)]
mod classify_parity_tests;
mod common;
mod decoder;
mod events;
mod fnv;
pub mod google;
mod html_error;
mod inline_tools;
mod json_text;
mod media_uri;
pub mod ollama;
mod opaque_budget;
pub mod openai_chat;
pub mod openai_responses;
pub mod reasoning_policy;
pub mod replay;
mod request;
pub mod sse;
pub mod stream_table;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod types;
mod untrusted;
mod web_search;
mod xai;

pub use common::{StreamWire, WireSpec};
pub use decoder::Decoder;
pub use stream_table::InvalidRequest;

/// A new stream refused because `cap` streams are already open: in-band, as a decode's failure is.
pub(crate) fn too_many_streams(wire: &str, cap: usize) -> types::DecodeResponse {
    let message = format!(
        "the {wire} wire holds {cap} open streams, the most it may; a new one is refused until one ends"
    );
    let detail = types::ErrorDetail {
        kind: types::ErrorKind::ServerError,
        message,
        failure_class: "retryable".to_string(),
        retryable: true,
        ..Default::default()
    };
    types::DecodeResponse {
        error: Some(detail),
        ..Default::default()
    }
}

/// Join a tool's `description` and `guidance` fields consistently across all wires.
pub(crate) fn tool_description(tool: &serde_json::Value) -> String {
    match (
        tool.get("description")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(""),
        tool.get("guidance")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(""),
    ) {
        ("", "") => String::new(),
        (description, "") => description.to_string(),
        ("", guidance) => guidance.to_string(),
        (description, guidance) => format!("{description}\n\n{guidance}"),
    }
}
