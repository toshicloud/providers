//! The `ollama` wire: OpenAI-compatible calls to a local runner, [`openai_chat`]'s encode, decode and classify
//! under this wire's own id.

use crate::common::{StreamWire, WireSpec};
use crate::openai_chat;
use crate::types;

/// The most decode streams this wire holds at once.
pub use crate::stream_table::MAX_OPEN_STREAMS;

/// The wire id, also the prefix of its reasoning realm.
pub const WIRE: &str = "ollama";

/// The OpenAI-compatible shape with this wire's differences: reasoning in `reasoning`, and tool calls that
/// arrive whole, with no `ToolCallDelta`.
const FLAVOR: openai_chat::Flavor = openai_chat::Flavor {
    wire: WIRE,
    reasoning: "reasoning",
    tool_call_deltas: false,
};

/// The realm reasoning is replayed to: the wire and the endpoint's origin.
pub fn realm(base_url: &str) -> Option<String> {
    openai_chat::realm_as(WIRE, base_url)
}

/// Encode a model request as an OpenAI-compatible call to the runner.
pub fn encode(request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
    openai_chat::encode_as(FLAVOR, request, base_url)
}

/// A decoder for one stream of this wire, tagged with `realm`: [`Ollama`] opens one per stream id, and a
/// caller may drive one directly.
pub fn decoder(realm: impl Into<String>) -> openai_chat::Decoder {
    openai_chat::Decoder::with_flavor(realm, FLAVOR, openai_chat::MAX_STREAM_BYTES)
}

/// Classify a failed HTTP response.
pub fn classify(status: u32, headers: &[types::Header], body: &[u8]) -> types::ModelFailure {
    openai_chat::classify(status, headers, body)
}

/// Classify a failed HTTP response from the wire's response message.
pub fn classify_response(response: &types::HttpResponse) -> types::ModelFailure {
    openai_chat::classify_response(response)
}

/// The `ollama` wire's pure core.
#[derive(Default)]
pub struct OllamaSpec;

impl WireSpec for OllamaSpec {
    const WIRE: &'static str = WIRE;

    type Decoder = openai_chat::Decoder;

    fn encode(&self, request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
        encode(request, base_url)
    }

    fn classify(&self, response: &types::HttpResponse) -> types::ModelFailure {
        classify_response(response)
    }

    fn new_decoder(&self, realm: &str, _stream: &str) -> openai_chat::Decoder {
        decoder(realm)
    }
}

/// The Ollama wire. Only its open decode streams hold state.
pub type Ollama = StreamWire<OllamaSpec>;
