//! The HTTP messages the wires read and write, and the answers and requests that carry them.

use serde::{Deserialize, Serialize};

use super::{ErrorDetail, ModelCallResponse, ModelEvent, json};

/// One HTTP header.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Header {
    /// Its name, in any case.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub name: String,
    /// Its value.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub value: String,
}

/// The HTTP request an encode makes. It carries no credential: the caller adds one before it sends the request.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct HttpRequest {
    /// The method.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub method: String,
    /// The whole URL.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub url: String,
    /// The headers.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub headers: Vec<Header>,
    /// The body.
    #[serde(with = "json::bytes", skip_serializing_if = "json::is_default")]
    pub body: Vec<u8>,
}

/// A failed HTTP response, for a wire to classify.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct HttpResponse {
    /// The status code.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub status: u32,
    /// The headers.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub headers: Vec<Header>,
    /// The body.
    #[serde(with = "json::bytes", skip_serializing_if = "json::is_default")]
    pub body: Vec<u8>,
}

/// What an encode gives: the HTTP request to send, or why there is none.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct EncodeResponse {
    /// The request, when the encode succeeded.
    #[serde(skip_serializing_if = "json::is_default")]
    pub request: Option<HttpRequest>,
    /// Why it failed.
    #[serde(skip_serializing_if = "json::is_default")]
    pub error: Option<ErrorDetail>,
}

/// One chunk of a stream, or its end, for a [`StreamWire`](crate::StreamWire).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DecodeRequest {
    /// The bytes as they came, cut anywhere; empty at the end.
    #[serde(with = "json::bytes", skip_serializing_if = "json::is_default")]
    pub chunk: Vec<u8>,
    /// The caller's id for the stream, unique among its open ones.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub stream: String,
    /// The base URL the request was encoded for, which names the realm of the stream's reasoning.
    #[serde(
        alias = "base_url",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub base_url: String,
    /// Whether the stream ended.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub end: bool,
}

/// What a chunk decodes to. A failure keeps the events that came before it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DecodeResponse {
    /// The events the chunk completed, if any.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub events: Vec<ModelEvent>,
    /// Why the stream failed.
    #[serde(skip_serializing_if = "json::is_default")]
    pub error: Option<ErrorDetail>,
    /// The answer of a call that doesn't stream.
    #[serde(skip_serializing_if = "json::is_default")]
    pub output: Option<ModelCallResponse>,
}
