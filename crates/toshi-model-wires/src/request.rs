//! What every wire's encoder reads from a request the same way, and the HTTP request it sends.

use serde_json::Value;

use crate::common::{list, string};
use crate::openai_chat::{block_content, int, is_volatile};
use crate::types;
use crate::untrusted;

/// A request's prompt blocks in their `order`, the stable ones a provider caches apart from the notes for this turn
/// only. A blank block is left out of both.
pub(crate) struct PartitionedBlocks<'a> {
    stable: Vec<&'a Value>,
    notes: Vec<&'a Value>,
}

impl<'a> PartitionedBlocks<'a> {
    pub(crate) fn of(request: &'a Value) -> Self {
        let mut blocks: Vec<&Value> = list(&request["blocks"])
            .iter()
            .filter(|block| !block_content(block).trim().is_empty())
            .collect();
        blocks.sort_by_key(|block| int(&block["order"]).unwrap_or_default());
        let (notes, stable) = blocks.into_iter().partition(|block| is_volatile(block));
        Self { stable, notes }
    }

    /// The text of each stable block `pick` takes.
    pub(crate) fn stable(&self, pick: impl Fn(&Value) -> bool) -> Vec<&'a str> {
        self.stable
            .iter()
            .filter(|block| pick(block))
            .map(|block| block_content(block))
            .collect()
    }

    /// The text of each note.
    pub(crate) fn notes(&self) -> Vec<&'a str> {
        self.notes
            .iter()
            .map(|block| block_content(block))
            .collect()
    }
}

/// A tool result's media part a provider takes only outside the result: the label the media goes out under, and the
/// text that stands in for it in the result, the label and the file's facts.
pub(crate) fn lifted_media(part: &Value, call_id: &str) -> (String, String) {
    let label = format!("[media from call {call_id}]");
    let blob = &part["blob"];
    let uri = string(&blob["uri"]);
    let uri = if uri.starts_with("data:") {
        string(&blob["digest"])
    } else {
        uri
    };
    let facts = [
        string(&blob["name"]),
        string(&blob["mediaType"]),
        uri,
        string(&blob["description"]),
    ]
    .into_iter()
    .filter(|fact| !fact.is_empty())
    .collect::<Vec<_>>()
    .join(", ");
    let stand_in = if facts.is_empty() {
        label.clone()
    } else {
        format!("{label} {}", untrusted::said(&part["source"], &facts))
    };
    (label, stand_in)
}

pub(crate) fn header(name: &str, value: &str) -> types::Header {
    types::Header {
        name: name.into(),
        value: value.into(),
    }
}

/// The `POST` of a JSON `body` to `url`, `extra` after the two headers every wire sends.
pub(crate) fn post(
    url: String,
    accept: &str,
    extra: Vec<types::Header>,
    body: String,
) -> types::EncodeResponse {
    let mut headers = vec![
        header("content-type", "application/json"),
        header("accept", accept),
    ];
    headers.extend(extra);
    let request = types::HttpRequest {
        method: "POST".into(),
        url,
        headers,
        body: body.into_bytes(),
    };
    types::EncodeResponse {
        request: Some(request),
        ..Default::default()
    }
}

/// A request that can't be encoded, in-band.
pub(crate) fn encode_error(message: impl Into<String>) -> types::EncodeResponse {
    let detail = types::ErrorDetail {
        kind: types::ErrorKind::ClientError,
        message: message.into(),
        ..Default::default()
    };
    types::EncodeResponse {
        error: Some(detail),
        ..Default::default()
    }
}
