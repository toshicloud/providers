//! The `openai-chat` wire: encode a `ModelRequest` into the provider's HTTP request, decode
//! its SSE stream into `ModelEvent`s, and classify a failed HTTP response into a `ModelFailure`.
//!
//! Pure: no sockets. The shapes this module must match include a recorded OpenAI-compatible
//! request and stream, `tests/data/run-touch-marker.ndjson`.
//!
//! The wire is stateful only while one pass streams: `Decoder` holds the SSE buffer, the tool calls
//! being assembled and the usage seen so far. `DecodeRequest` carries the caller's `stream` id, the pass's
//! `base_url` and an `end` flag, so [`OpenAiChat`] owns one `Decoder` per open stream: it opens on the first
//! chunk, and `end` finishes it.

mod decode;
mod encode;
mod reasoning;
mod support;

#[cfg(test)]
mod tests;

pub use decode::*;
pub use encode::*;
pub use support::*;

use crate::common::{StreamWire, WireSpec};
pub use crate::stream_table::MAX_OPEN_STREAMS;
use crate::types;

/// The `openai-chat` wire's pure core.
#[derive(Default)]
pub struct ChatSpec;

/// The `openai-chat` wire. Only its open decode streams hold state.
pub type OpenAiChat = StreamWire<ChatSpec>;

impl WireSpec for ChatSpec {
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

/// The wire id in a provider entry's `wire`.
pub const WIRE: &str = "openai-chat";

/// The parts of the OpenAI-compatible shape a sibling wire changes without copying it: its id, the field a
/// replayed assistant reasoning and a stream's reasoning delta take, and whether a tool call's arguments stream
/// as `ToolCallDelta` events before its completed `ToolCall`.
#[derive(Clone, Copy)]
pub(crate) struct Flavor {
    /// The wire id: the realm's prefix, and the name a refusal uses.
    pub(crate) wire: &'static str,
    /// The JSON field a reasoning delta arrives in, and a replayed assistant reasoning goes in.
    pub(crate) reasoning: &'static str,
    /// Whether the arguments of a tool call stream as `ToolCallDelta` events before its `ToolCall`.
    pub(crate) tool_call_deltas: bool,
}

/// `openai-chat`: `reasoning_content`, and tool calls whose arguments stream as deltas.
pub(crate) const CHAT: Flavor = Flavor {
    wire: WIRE,
    reasoning: "reasoning_content",
    tool_call_deltas: true,
};

/// The most one open decode stream holds, in bytes, counted over all it keeps for the stream's life: the unread
/// bytes of an unfinished line, the `data:` lines of the event being read, within a chunk or across chunks, the
/// reasoning, the finish reason, and each tool call, its entry ([`CALL_ENTRY_BYTES`]) and its id, name
/// and arguments. Past it the stream fails `MALFORMED_RESPONSE` (`retryable`); nothing is cut short.
pub const MAX_STREAM_BYTES: usize = 16 << 20;

/// The most bytes a tool call's id may have. Every `ToolCallDelta` carries its call's id, so a long id
/// would multiply what a chunk of short deltas hands on far past what the stream holds; a longer id fails the stream
/// `MALFORMED_RESPONSE` (`retryable`).
pub const MAX_TOOL_CALL_ID_BYTES: usize = 256;

/// What one tool call's entry costs toward [`MAX_STREAM_BYTES`] before its text: its index and its three empty
/// strings. A call of nothing but an index still holds that much.
pub const CALL_ENTRY_BYTES: usize = std::mem::size_of::<i32>() + std::mem::size_of::<CallAcc>();

#[derive(Default)]
struct CallAcc {
    id: String,
    name: String,
    arguments: String,
}
