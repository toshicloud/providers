//! One stream's decoder trait, which every wire's decoder implements.

use crate::types;

/// One stream's decoder. Owned by the caller that opened it, or by the wire's
/// [`StreamTable`](crate::stream_table::StreamTable); never shared between streams.
pub trait Decoder: Send {
    /// Decode one raw stream chunk; may return zero or more events.
    fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse;

    /// The HTTP stream ended. A chat stream without its end marker is a failure the wire names;
    /// a non-chat response's trailing bytes are decoded here.
    fn finish(&mut self) -> types::DecodeResponse;

    /// The provider's response id, once the stream named one.
    fn response_id(&self) -> Option<&str> {
        None
    }

    /// Whether the stream ended in a clean completion: `response.completed`, never an incomplete
    /// response, an error or a bare end of stream.
    fn completed(&self) -> bool {
        false
    }

    /// The image context compression the provider reported it applied, when it named one.
    fn image_context_compression(&self) -> Option<&str> {
        None
    }

    /// Whether the stream failed because the provider no longer holds the `previous_response_id` it was sent.
    fn is_previous_response_not_found(&self) -> bool {
        false
    }
}
