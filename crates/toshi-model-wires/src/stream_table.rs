//! What every stateful wire shares: [`StreamTable`], the open decode streams of one wire.
//!
//! Each wire keeps its own decoder, with its own JSON, reasoning and finish rules; the table only owns the
//! stream bookkeeping around it, so the rules that must not drift between wires live once.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use crate::Decoder;
use crate::types;

/// The most decode streams one wire holds at once, each counted from its first chunk to its `end`, whatever its
/// state. A new stream past it is refused in-band, `SERVER_ERROR` with failure class `retryable`; an open one is
/// never dropped.
pub const MAX_OPEN_STREAMS: usize = 1024;

/// A [`DecodeRequest`](types::DecodeRequest) no stream can serve: the field at fault, and why. It is the caller's
/// mistake; a stream's own failure is its response's `error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidRequest {
    /// The field at fault.
    pub field: &'static str,
    /// What is wrong with it.
    pub message: &'static str,
}

impl InvalidRequest {
    /// The refusal of `field`, for a [`WireSpec::realm`](crate::WireSpec::realm) of one's own.
    #[must_use]
    pub const fn new(field: &'static str, message: &'static str) -> Self {
        Self { field, message }
    }
}

impl std::fmt::Display for InvalidRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid {}: {}", self.field, self.message)
    }
}

impl std::error::Error for InvalidRequest {}

/// The open decode streams of one wire: one decoder per stream id, opened by the stream's first chunk and dropped
/// at its `end`. At most `cap` are open at once: a new one past it is refused in-band, and none is ever dropped.
pub struct StreamTable<D> {
    streams: Mutex<HashMap<String, D>>,
    wire: &'static str,
    cap: usize,
}

impl<D: Decoder> StreamTable<D> {
    /// An empty table for `wire`, holding at most [`MAX_OPEN_STREAMS`] streams.
    #[must_use]
    pub fn new(wire: &'static str) -> Self {
        Self::with_cap(wire, MAX_OPEN_STREAMS)
    }

    /// An empty table for `wire` holding at most `cap` streams.
    #[must_use]
    pub fn with_cap(wire: &'static str, cap: usize) -> Self {
        Self {
            streams: Mutex::new(HashMap::new()),
            wire,
            cap,
        }
    }

    /// Decode one chunk of a stream, or its end. `realm` reads the realm a stream's reasoning is tagged with from the request, and
    /// `make` opens a decoder from that realm and the stream id; each runs only when a decoder is to be opened.
    ///
    /// # Errors
    /// [`InvalidRequest`] for a request with no stream id, an `end` that carries a chunk, or a realm `realm` refuses.
    pub fn decode<R, F>(
        &self,
        request: types::DecodeRequest,
        realm: R,
        make: F,
    ) -> Result<types::DecodeResponse, InvalidRequest>
    where
        R: FnOnce(&types::DecodeRequest) -> Result<String, InvalidRequest>,
        F: FnOnce(&str, &str) -> D,
    {
        if request.stream.is_empty() {
            return Err(InvalidRequest::new("stream", "no stream id"));
        }
        // The lock is held for the call: a decode is a few string operations, never I/O.
        let mut streams = self.streams.lock().unwrap_or_else(PoisonError::into_inner);
        if request.end {
            // The stream's end, even one refused for its chunk: a caller sends one per stream, so the decoder goes.
            let open = streams.remove(&request.stream);
            if !request.chunk.is_empty() {
                return Err(InvalidRequest::new("chunk", "an end carries no chunk"));
            }
            // An end with no chunk before it opens a decoder just to finish it: an empty stream is a dropped one.
            let mut decoder = match open {
                Some(decoder) => decoder,
                None => make(&realm(&request)?, &request.stream),
            };
            return Ok(decoder.finish());
        }
        if let Some(decoder) = streams.get_mut(&request.stream) {
            return Ok(decoder.push(&request.chunk));
        }
        if streams.len() >= self.cap {
            return Ok(super::too_many_streams(self.wire, self.cap));
        }
        let mut decoder = make(&realm(&request)?, &request.stream);
        let response = decoder.push(&request.chunk);
        streams.insert(request.stream, decoder);
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decoder that counts its chunks and says so when finished.
    struct Counting {
        pushed: usize,
        stream: String,
    }

    impl Decoder for Counting {
        fn push(&mut self, _chunk: &[u8]) -> types::DecodeResponse {
            self.pushed += 1;
            types::DecodeResponse::default()
        }

        fn finish(&mut self) -> types::DecodeResponse {
            types::DecodeResponse {
                events: vec![types::ModelEvent::TextDelta(String::new()); self.pushed],
                ..Default::default()
            }
        }
    }

    fn request(stream: &str, chunk: &[u8], end: bool) -> types::DecodeRequest {
        types::DecodeRequest {
            stream: stream.into(),
            chunk: chunk.to_vec(),
            end,
            ..Default::default()
        }
    }

    fn realm(_: &types::DecodeRequest) -> Result<String, InvalidRequest> {
        Ok("realm".into())
    }

    fn make(_: &str, stream: &str) -> Counting {
        Counting {
            pushed: 0,
            stream: stream.into(),
        }
    }

    #[test]
    fn a_stream_past_the_cap_is_refused_in_band_and_retryable() {
        let table = StreamTable::<Counting>::with_cap("test", 1);
        assert!(
            table
                .decode(request("a", b"x", false), realm, make)
                .unwrap()
                .error
                .as_ref()
                .is_none()
        );
        let refused = table
            .decode(request("b", b"x", false), realm, make)
            .unwrap();
        let error = refused
            .error
            .as_ref()
            .expect("the second stream is refused");
        assert!(error.retryable);
        assert!(
            error.message.contains("test") && error.message.contains('1'),
            "{}",
            error.message
        );
        // The open stream is never dropped, and an end frees its slot.
        assert!(
            table
                .decode(request("a", b"x", false), realm, make)
                .unwrap()
                .error
                .as_ref()
                .is_none()
        );
        table.decode(request("a", b"", true), realm, make).unwrap();
        assert!(
            table
                .decode(request("b", b"x", false), realm, make)
                .unwrap()
                .error
                .as_ref()
                .is_none()
        );
    }

    #[test]
    fn an_end_with_no_stream_open_finishes_a_fresh_decoder() {
        let table = StreamTable::<Counting>::new("test");
        let response = table.decode(request("a", b"", true), realm, make).unwrap();
        assert!(response.events.is_empty());
    }

    #[test]
    fn an_end_with_a_chunk_is_refused_and_the_decoder_goes() {
        let table = StreamTable::<Counting>::with_cap("test", 1);
        table
            .decode(request("a", b"x", false), realm, make)
            .unwrap();
        assert!(table.decode(request("a", b"x", true), realm, make).is_err());
        // The slot is free again: the refused end still removed the decoder.
        assert!(
            table
                .decode(request("b", b"x", false), realm, make)
                .unwrap()
                .error
                .as_ref()
                .is_none()
        );
    }

    #[test]
    fn a_request_with_no_stream_id_is_refused() {
        let table = StreamTable::<Counting>::new("test");
        assert!(table.decode(request("", b"x", false), realm, make).is_err());
    }

    #[test]
    fn the_stream_id_reaches_the_decoder_that_opens() {
        let table = StreamTable::<Counting>::new("test");
        let mut opened = None;
        table
            .decode(request("abc", b"x", false), realm, |_, stream| {
                opened = Some(stream.to_string());
                make("", stream)
            })
            .unwrap();
        assert_eq!(opened.as_deref(), Some("abc"));
        assert_eq!(make("", "abc").stream, "abc");
    }
}
