//! A streaming server-sent-events frame decoder: the one place a wire's SSE bytes become frames.
//!
//! [`SseDecoder::push`] takes the next chunk of a stream and [`SseDecoder::next_frame`] hands back each frame
//! the bytes so far complete, in order. A chunk may end mid-line or mid-frame: the partial line stays held for
//! the next chunk. A frame is the `data:` lines before a blank line, joined by `\n`; comment lines and every
//! other field are skipped except `event:` lines, which ride on the frame (see `SseFrame`), and a blank
//! line with no data ends nothing but still clears the event it named. The decoder is lazy, so a caller that
//! stops at a terminal frame leaves the rest of the chunk undecoded and unparsed.
//!
//! It is pure: no I/O and no clock, so the same bytes give the same frames whether the chunks reach it through
//! a [`StreamTable`](crate::stream_table::StreamTable) or straight from a caller.

/// Frames of one SSE stream, decoded a chunk at a time.
///
/// It sets no cap of its own: a caller bounds the buffered bytes by checking [`held`](Self::held) after each chunk
/// and calling [`release`](Self::release) once they pass its cap.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buf: Vec<u8>,
    pos: usize,
    data: String,
    event: String,
}

/// One SSE frame: the payload its `data:` lines joined to, and the name its `event:` line gave it (empty
/// when the frame carried none, as most wires' frames don't). The typed wires dispatch on the name.
#[derive(Debug, PartialEq)]
pub struct SseFrame {
    pub event: String,
    pub data: String,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add the stream's next chunk.
    pub fn push(&mut self, chunk: &[u8]) {
        self.compact();
        self.buf.extend_from_slice(chunk);
    }

    /// The next complete frame, or `None` when the held bytes finish no frame. A blank line with no data
    /// yields nothing but still clears the event its frame named, so a stray event never rides the next frame.
    pub fn next_event(&mut self) -> Option<SseFrame> {
        while let Some(rel) = self.buf[self.pos..].iter().position(|byte| *byte == b'\n') {
            let start = self.pos;
            let mut end = start + rel;
            self.pos = end + 1;
            while end > start && self.buf[end - 1] == b'\r' {
                end -= 1;
            }
            let line = String::from_utf8_lossy(&self.buf[start..end]).into_owned();
            if let Some(frame) = self.feed_line(&line) {
                return Some(frame);
            }
        }
        self.compact();
        None
    }

    /// Like next_event, but a line that isn't UTF-8 is an error rather than a replacement
    /// character: the strict wires fail closed on it instead of decoding corrupted data.
    pub fn next_event_strict(&mut self) -> Result<Option<SseFrame>, std::str::Utf8Error> {
        while let Some(rel) = self.buf[self.pos..].iter().position(|byte| *byte == b'\n') {
            let start = self.pos;
            let mut end = start + rel;
            self.pos = end + 1;
            while end > start && self.buf[end - 1] == b'\r' {
                end -= 1;
            }
            let line = std::str::from_utf8(&self.buf[start..end])?.to_owned();
            if let Some(frame) = self.feed_line(&line) {
                return Ok(Some(frame));
            }
        }
        self.compact();
        Ok(None)
    }

    /// One held line: a blank line dispatches the buffered frame, if any; event:/data: lines
    /// buffer theirs; every other line is skipped.
    fn feed_line(&mut self, line: &str) -> Option<SseFrame> {
        if line.is_empty() {
            let event = std::mem::take(&mut self.event);
            let data = std::mem::take(&mut self.data);
            if !data.is_empty() {
                return Some(SseFrame { event, data });
            }
        } else if let Some(rest) = line.strip_prefix("event:") {
            self.event = rest.strip_prefix(' ').unwrap_or(rest).to_string();
        } else if let Some(rest) = line.strip_prefix("data:") {
            let rest = rest.strip_prefix(' ').unwrap_or(rest);
            if !self.data.is_empty() {
                self.data.push('\n');
            }
            self.data.push_str(rest);
        }
        None
    }

    /// The next complete frame's data, or `None` when the held bytes finish no frame.
    pub fn next_frame(&mut self) -> Option<String> {
        self.next_event().map(|frame| frame.data)
    }

    /// Flushes at EOF: a trailing line with no `\n` yet is read as a line, then any buffered payload and the
    /// event it named dispatch as one frame. Nothing buffered, nothing yielded.
    pub fn finish_event(&mut self) -> Option<SseFrame> {
        if let Some(frame) = self.next_event() {
            return Some(frame);
        }
        if self.pos < self.buf.len() {
            let start = self.pos;
            let mut end = self.buf.len();
            while end > start && self.buf[end - 1] == b'\r' {
                end -= 1;
            }
            let line = String::from_utf8_lossy(&self.buf[start..end]).into_owned();
            self.pos = self.buf.len();
            if let Some(frame) = self.feed_line(&line) {
                self.compact();
                return Some(frame);
            }
        }
        self.compact();
        let event = std::mem::take(&mut self.event);
        let data = std::mem::take(&mut self.data);
        (!data.is_empty()).then_some(SseFrame { event, data })
    }

    /// Like finish_event, but the trailing line too must be UTF-8: an invalid trailing line
    /// is an error rather than a replacement character.
    pub fn finish_event_strict(&mut self) -> Result<Option<SseFrame>, std::str::Utf8Error> {
        if let Some(frame) = self.next_event_strict()? {
            return Ok(Some(frame));
        }
        if self.pos < self.buf.len() {
            let start = self.pos;
            let mut end = self.buf.len();
            while end > start && self.buf[end - 1] == b'\r' {
                end -= 1;
            }
            let line = std::str::from_utf8(&self.buf[start..end])?.to_owned();
            self.pos = self.buf.len();
            if let Some(frame) = self.feed_line(&line) {
                self.compact();
                return Ok(Some(frame));
            }
        }
        self.compact();
        let event = std::mem::take(&mut self.event);
        let data = std::mem::take(&mut self.data);
        Ok((!data.is_empty()).then_some(SseFrame { event, data }))
    }

    /// The frames [`push`](Self::push)ed bytes complete, as an iterator.
    pub fn frames(&mut self) -> impl Iterator<Item = String> + '_ {
        std::iter::from_fn(|| self.next_frame())
    }

    /// The frames [`push`](Self::push)ed bytes complete, names and all, as an iterator.
    pub fn events(&mut self) -> impl Iterator<Item = SseFrame> + '_ {
        std::iter::from_fn(|| self.next_event())
    }

    /// Bytes held: the partial line and the data and event of the frame in progress.
    pub fn held(&self) -> usize {
        (self.buf.len() - self.pos) + self.data.len() + self.event.len()
    }

    /// Drop everything held.
    pub fn release(&mut self) {
        self.buf = Vec::new();
        self.pos = 0;
        self.data = String::new();
        self.event = String::new();
    }

    /// Reclaim consumed prefix bytes in amortized O(1) per byte: O(1) clear when fully consumed, or a single
    /// compaction once at least half of `buf` has been scanned.
    fn compact(&mut self) {
        if self.pos == 0 {
            return;
        }
        if self.pos >= self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        } else if self.pos * 2 >= self.buf.len() {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(chunks: &[&[u8]]) -> Vec<String> {
        let mut decoder = SseDecoder::new();
        let mut out = Vec::new();
        for chunk in chunks {
            decoder.push(chunk);
            out.extend(decoder.frames());
        }
        out
    }

    #[test]
    fn frames_split_at_any_byte_decode_the_same() {
        let stream = b": ping\r\nevent: x\r\ndata: {\"a\":1}\r\n\r\ndata:two\ndata: lines\n\n\n";
        let whole = all(&[stream]);
        assert_eq!(whole, ["{\"a\":1}", "two\nlines"]);
        for cut in 0..stream.len() {
            assert_eq!(
                all(&[&stream[..cut], &stream[cut..]]),
                whole,
                "cut at {cut}"
            );
        }
        let bytes: Vec<&[u8]> = stream.chunks(1).collect();
        assert_eq!(all(&bytes), whole);
    }

    #[test]
    fn an_unfinished_frame_is_held_and_a_caller_may_stop_early() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"data: one\n\ndata: two\n\ndata: thr");
        assert_eq!(decoder.next_frame().as_deref(), Some("one"));
        assert!(decoder.held() > 0);
        assert_eq!(decoder.next_frame().as_deref(), Some("two"));
        assert_eq!(decoder.next_frame(), None);
        decoder.release();
        assert_eq!(decoder.held(), 0);
    }

    #[test]
    fn cursor_scan_preserves_utf8_crlf_partial_push_and_held_accounting() {
        let mut decoder = SseDecoder::new();
        // Multi-byte UTF-8 ("café" = [99, 97, 102, 0xc3, 0xa9]), invalid UTF-8 byte 0xff, CRLF and LF.
        let mut chunk1 = Vec::new();
        chunk1.extend_from_slice(b"data: caf\xc3\xa9\r\ndata: bad\xffbyte\r\r\n\r\ndata: ");
        // Split a 3-byte UTF-8 euro sign (€ = E2 82 AC) across chunks.
        chunk1.extend_from_slice(&[0xe2, 0x82]);
        decoder.push(&chunk1);

        let first = decoder.next_frame().expect("first frame");
        assert_eq!(first, "café\nbad\u{fffd}byte");
        // Only the unconsumed tail ("data: \xe2\x82") remains held.
        assert_eq!(decoder.held(), b"data: \xe2\x82".len());
        assert_eq!(decoder.next_frame(), None);
        assert_eq!(decoder.held(), b"data: \xe2\x82".len());

        // Complete the split UTF-8 character and frame, plus another frame after compaction.
        decoder.push(b"\xac\n\ndata: after\n\n");
        let rest: Vec<String> = decoder.frames().collect();
        assert_eq!(rest, ["€", "after"]);
        assert_eq!(decoder.held(), 0);
    }

    #[test]
    fn large_multi_line_chunk_decodes_in_linear_time_with_exact_frames() {
        const FRAMES: usize = 20_000;
        let mut stream = Vec::with_capacity(FRAMES * 48);
        for i in 0..FRAMES {
            stream.extend_from_slice(
                format!("event: delta\r\ndata: line-a-{i}\r\ndata: line-b-{i}\r\n\r\n").as_bytes(),
            );
        }
        let mut decoder = SseDecoder::new();
        decoder.push(&stream);
        let decoded: Vec<String> = decoder.frames().collect();
        assert_eq!(decoded.len(), FRAMES);
        assert_eq!(decoded[0], "line-a-0\nline-b-0");
        assert_eq!(
            decoded[FRAMES - 1],
            format!("line-a-{}\nline-b-{}", FRAMES - 1, FRAMES - 1)
        );
        assert_eq!(decoder.held(), 0);
    }

    #[test]
    fn an_event_line_names_its_frame_and_frames_still_yield_the_payload() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"event: message\ndata: hi\n\nevent:no-space\ndata: yo\n\ndata: plain\n\n");
        assert_eq!(
            decoder.events().collect::<Vec<_>>(),
            [
                SseFrame {
                    event: "message".into(),
                    data: "hi".into()
                },
                SseFrame {
                    event: "no-space".into(),
                    data: "yo".into()
                },
                SseFrame {
                    event: String::new(),
                    data: "plain".into()
                },
            ]
        );
        assert_eq!(decoder.held(), 0);
    }

    #[test]
    fn an_empty_frame_clears_the_event_it_named() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"event: stray\n\n: ping\ndata: next\n\n");
        assert_eq!(
            decoder.next_event(),
            Some(SseFrame {
                event: String::new(),
                data: "next".into()
            })
        );
        assert_eq!(decoder.next_event(), None);
    }

    #[test]
    fn finish_event_flushes_the_trailing_line_and_any_buffered_frame_at_eof() {
        let mut decoder = SseDecoder::new();
        decoder.push(b"event: tail\ndata: partial");
        assert_eq!(
            decoder.finish_event(),
            Some(SseFrame {
                event: "tail".into(),
                data: "partial".into()
            })
        );
        assert_eq!(decoder.finish_event(), None);
        assert_eq!(decoder.held(), 0);
        decoder.push(b"event: buf\ndata: buffered\n");
        assert_eq!(
            decoder.finish_event(),
            Some(SseFrame {
                event: "buf".into(),
                data: "buffered".into()
            })
        );
        decoder.push(b"event: alone\n");
        assert_eq!(decoder.finish_event(), None);
        assert_eq!(decoder.held(), 0);
    }
}
