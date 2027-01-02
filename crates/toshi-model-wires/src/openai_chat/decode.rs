use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::common::{decode_error, malformed, reasoning, terminal};
use crate::events::{self, BadArguments, call_arguments_or_null, disconnected, over_cap};
use crate::sse::SseDecoder;
use crate::types;

use super::*;

/// One pass's SSE decoder. A caller, or [`OpenAiChat`], owns one per model request.
pub struct Decoder {
    realm: String,
    /// The wire's own field names and whether its tool calls stream as deltas.
    flavor: Flavor,
    pub(super) sse: SseDecoder,
    /// Leading blanks held while the body kind is undecided: both bodies start past them, and a
    /// blank-ended line here is read by neither, so only the unfinished line's blanks are held.
    sniff: Vec<u8>,
    /// Whether the first byte that isn't blank has said which body this stream carries.
    classified: bool,
    /// The body this stream carries: SSE events, or the one JSON document a non-chat kind answers with.
    body: Body,
    pub(super) calls: BTreeMap<i32, CallAcc>,
    /// What `calls` holds toward [`MAX_STREAM_BYTES`], kept as the calls grow, so the cap costs nothing per event.
    call_bytes: usize,
    finish: Option<String>,
    usage: Option<types::Usage>,
    pub(super) thought: String,
    pub(super) done: bool,
    failed: Option<types::ModelFailure>,
    /// The most this stream holds: [`MAX_STREAM_BYTES`], or a test's smaller cap.
    pub(super) max: usize,
}

/// What one stream's body is. `DecodeRequest` carries no kind, so the bytes themselves say: an SSE
/// stream begins with a `data:` line or a comment, while an embeddings answer is one JSON document,
/// which begins with `{`. The document is kept whole and decoded at the stream's end, because it may
/// arrive in several chunks and its `usage` follows its `data`.
#[derive(Default)]
enum Body {
    /// SSE events, read as lines.
    #[default]
    Sse,
    /// A non-chat answer's bytes so far.
    Json(Vec<u8>),
}

impl Decoder {
    /// `realm` is `realm(base_url)` for the request being decoded; reasoning is tagged with it. The
    /// `openai-chat` flavour: `reasoning_content`, and tool calls whose arguments stream as deltas.
    pub fn new(realm: impl Into<String>) -> Self {
        Self::with_flavor(realm, CHAT, MAX_STREAM_BYTES)
    }

    /// A decoder for `flavor`'s wire, tagged with `realm`.
    pub(crate) fn with_flavor(realm: impl Into<String>, flavor: Flavor, max: usize) -> Self {
        Self {
            realm: realm.into(),
            flavor,
            sse: SseDecoder::new(),
            sniff: Vec::new(),
            classified: false,
            body: Body::Sse,
            calls: BTreeMap::new(),
            call_bytes: 0,
            finish: None,
            usage: None,
            thought: String::new(),
            done: false,
            failed: None,
            max,
        }
    }

    /// A decoder that holds at most `max` bytes, so a test can reach the cap without 16 MiB.
    #[cfg(test)]
    pub(super) fn with_max(realm: impl Into<String>, max: usize) -> Self {
        Self::with_flavor(realm, CHAT, max)
    }

    /// Feed one raw chunk. For an SSE stream, complete events come back now; the tool calls, usage and
    /// `done` arrive when the stream's `data: [DONE]` line does. A chunk of a non-chat body, which
    /// arrives as one JSON document, is kept and answered at its end (`finish`), since the document may
    /// span chunks and nothing in it says it is complete.
    pub fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse {
        if self.failed.is_some() || self.done {
            return types::DecodeResponse::default();
        }
        if let Body::Json(bytes) = &mut self.body {
            bytes.extend_from_slice(chunk);
            self.fail_past_cap();
            return self.answer_so_far();
        }
        if !self.classified {
            // Blanks alone say nothing: the first byte that isn't blank says whether this body is
            // SSE or one JSON document. A blank-ended line is read by neither body, so only the
            // unfinished line's blanks are held toward the first byte that decides.
            let mut at = 0;
            while at < chunk.len() {
                match chunk[at] {
                    b'\n' => {
                        self.sniff.clear();
                        at += 1;
                    }
                    b' ' | b'\t' | b'\x0c' | b'\r' => {
                        self.sniff.push(chunk[at]);
                        at += 1;
                    }
                    b'{' => {
                        let mut bytes = std::mem::take(&mut self.sniff);
                        bytes.extend_from_slice(&chunk[at..]);
                        self.body = Body::Json(bytes);
                        self.classified = true;
                        self.fail_past_cap();
                        return self.answer_so_far();
                    }
                    _ => {
                        self.sse.push(&std::mem::take(&mut self.sniff));
                        self.sse.push(&chunk[at..]);
                        self.classified = true;
                        break;
                    }
                }
            }
            if !self.classified {
                self.fail_past_cap();
                return self.answer_so_far();
            }
        } else {
            self.sse.push(chunk);
        }
        let mut events = Vec::new();
        loop {
            let payload = match self.sse.next_event_strict() {
                Ok(Some(frame)) => frame.data,
                Ok(None) => break,
                Err(_) => {
                    self.fail(malformed("the SSE line isn't UTF-8"));
                    break;
                }
            };
            // An event's `data:` lines count as they are read, within a chunk as across chunks: what
            // the event brings counts beside what the stream already holds, before the event itself
            // is read.
            if self.failed.is_none() && self.live_held() + payload.len() > self.max {
                self.fail(over_cap(self.max));
                break;
            }
            self.dispatch(&payload, &mut events);
            if self.failed.is_some() || self.done {
                break;
            }
        }
        // Each event was held to the cap as it was read (`dispatch`); what is left is the unfinished line and event.
        if !self.done {
            self.fail_past_cap();
        }
        self.release_if_ended();
        match &self.failed {
            Some(failure) => decode_error(failure),
            None => types::DecodeResponse {
                events,
                ..Default::default()
            },
        }
    }

    /// What a stream that holds a non-chat body answers until its end: its failure, or nothing.
    fn answer_so_far(&self) -> types::DecodeResponse {
        match &self.failed {
            Some(failure) => decode_error(failure),
            None => types::DecodeResponse::default(),
        }
    }

    /// The bytes this stream holds toward [`MAX_STREAM_BYTES`].
    pub(super) fn held(&self) -> usize {
        let body = match &self.body {
            Body::Sse => self.sniff.len() + self.sse.held(),
            Body::Json(bytes) => bytes.len(),
        };
        body + self.live_held()
    }

    /// What the open stream holds besides its unread bytes and unfinished event: the reasoning, the
    /// finish reason and the tool calls, each counted as it lands.
    fn live_held(&self) -> usize {
        self.thought.len() + self.finish.as_ref().map_or(0, String::len) + self.call_bytes
    }

    /// Fails the stream `MALFORMED_RESPONSE` when it holds more than its cap, `max`: [`MAX_STREAM_BYTES`], or a test's
    /// smaller cap.
    fn fail_past_cap(&mut self) {
        if self.failed.is_none() && self.held() > self.max {
            self.fail(over_cap(self.max));
        }
    }

    /// Fails the stream past its cap on what it holds live alone, beside none of its unread bytes:
    /// the check an event's arrival makes, before the rest of its chunk is read.
    fn fail_past_cap_live(&mut self) {
        if self.failed.is_none() && self.live_held() > self.max {
            self.fail(over_cap(self.max));
        }
    }

    /// A failed or finished stream decodes nothing more, so what it gathered goes: the unread bytes, a non-chat
    /// body, an unfinished event, the reasoning, the finish reason and the tool calls.
    fn release_if_ended(&mut self) {
        if self.failed.is_some() || self.done {
            self.sse.release();
            self.sniff.clear();
            self.classified = false;
            self.body = Body::Sse;
            self.thought = String::new();
            self.calls = BTreeMap::new();
            self.call_bytes = 0;
            self.finish = None;
        }
    }

    /// The HTTP stream ended. A non-chat body is decoded here, whole. An SSE stream without `[DONE]` is a
    /// dropped stream, `retryable` and `DISCONNECTED`; with it, the final events were already returned by
    /// `push`.
    pub fn finish(&mut self) -> types::DecodeResponse {
        if self.failed.is_some() || self.done {
            return types::DecodeResponse::default();
        }
        if let Body::Json(bytes) = std::mem::take(&mut self.body) {
            // A non-streaming chat completion (some OpenAI-compatible servers answer JSON, not SSE)
            // carries `choices` and decodes through the streaming path; anything else is the
            // embeddings body `embed_response` has always handled.
            if let Ok(text) = std::str::from_utf8(&bytes) {
                let is_chat = serde_json::from_str::<Value>(text)
                    .ok()
                    .is_some_and(|object| {
                        object.get("choices").and_then(Value::as_array).is_some()
                    });
                if is_chat {
                    let mut events = Vec::new();
                    self.dispatch(text, &mut events);
                    if self.failed.is_none() && !self.done {
                        self.final_events(&mut events);
                    }
                    self.release_if_ended();
                    return match &self.failed {
                        Some(failure) => decode_error(failure),
                        None => types::DecodeResponse {
                            events,
                            ..Default::default()
                        },
                    };
                }
            }
            self.done = true;
            self.release_if_ended();
            return embed_response(&bytes);
        }
        let mut events = Vec::new();
        if !self.classified {
            self.sse.push(&std::mem::take(&mut self.sniff));
            self.classified = true;
        }
        loop {
            let frame = match self.sse.finish_event_strict() {
                Ok(Some(frame)) => frame,
                Ok(None) => break,
                Err(_) => {
                    self.fail(malformed("the SSE line isn't UTF-8"));
                    self.release_if_ended();
                    break;
                }
            };
            self.dispatch(&frame.data, &mut events);
            if self.failed.is_some() || self.done {
                break;
            }
        }
        if let Some(failure) = &self.failed {
            return decode_error(failure);
        }
        if !self.done {
            let failure = disconnected("the stream ended without [DONE]");
            self.fail(failure.clone());
            return decode_error(&failure);
        }
        types::DecodeResponse {
            events,
            ..Default::default()
        }
    }

    fn dispatch(&mut self, payload: &str, events: &mut Vec<types::ModelEvent>) {
        if self.done {
            return;
        }
        if payload.trim() == "[DONE]" {
            self.final_events(events);
            return;
        }
        let Ok(object) = serde_json::from_str::<Value>(payload) else {
            self.fail(malformed("the SSE payload isn't JSON"));
            return;
        };
        if object.get("error").is_some() {
            // An error event inside a stream that began with 200: classify it like a
            // provider error, with the status the event doesn't carry.
            let failure = classify(500, &[], payload.as_bytes());
            self.fail(failure);
            return;
        }
        if let Some(usage) = usage_from(&object) {
            self.usage = Some(usage);
        }
        for choice in object
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let delta = choice.get("delta").cloned().unwrap_or_else(|| json!({}));
            // Some runners (vLLM) put the finished fields on `message` instead of, or alongside,
            // `delta`: reasoning, content and tool calls fall back to it when `delta` carries none.
            let message = choice.get("message").cloned().unwrap_or_else(|| json!({}));
            // The wire's own field, then the other names runners use: an empty or null earlier field never
            // shadows a later non-empty one.
            fn reasoning_in<'a>(object: &'a Value, flavor: &'static str) -> Option<&'a str> {
                [flavor, "reasoning_content", "reasoning", "reasoning_text"]
                    .into_iter()
                    .find_map(|key| {
                        object
                            .get(key)
                            .and_then(Value::as_str)
                            .filter(|text| !text.is_empty())
                    })
            }
            let reasoning = reasoning_in(&delta, self.flavor.reasoning)
                .or_else(|| reasoning_in(&message, self.flavor.reasoning));
            if let Some(reasoning) = reasoning {
                self.thought.push_str(reasoning);
                events.push(types::ModelEvent::ThinkingDelta(reasoning.to_string()));
            }
            let emitted_delta = delta
                .get("content")
                .is_some_and(|content| self.emit_content(content, events));
            if !emitted_delta && let Some(content) = message.get("content") {
                self.emit_content(content, events);
            }
            let tool_calls = delta
                .get("tool_calls")
                .filter(|calls| calls.as_array().is_some_and(|calls| !calls.is_empty()))
                .or_else(|| message.get("tool_calls"));
            for (pos, call) in tool_calls
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .enumerate()
            {
                let index = call
                    .get("index")
                    .and_then(Value::as_i64)
                    .unwrap_or(pos as i64) as i32;
                let function = call.get("function").cloned().unwrap_or_else(|| json!({}));
                let name = function.get("name").and_then(Value::as_str).unwrap_or("");
                let arguments = function
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if call
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| id.len() > MAX_TOOL_CALL_ID_BYTES)
                {
                    self.fail(malformed(format!(
                        "a tool call's id is longer than {MAX_TOOL_CALL_ID_BYTES} bytes, the most one may be"
                    )));
                    return;
                }
                let acc = match self.calls.entry(index) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        self.call_bytes += CALL_ENTRY_BYTES;
                        entry.insert(CallAcc::default())
                    }
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                };
                let first = acc.id.is_empty();
                if let Some(id) = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    self.call_bytes = self.call_bytes - acc.id.len() + id.len();
                    acc.id = id.to_string();
                }
                if !name.is_empty() {
                    self.call_bytes = self.call_bytes - acc.name.len() + name.len();
                    acc.name = name.to_string();
                }
                self.call_bytes += arguments.len();
                acc.arguments.push_str(arguments);
                if self.flavor.tool_call_deltas {
                    events.push(events::tool_call_delta(
                        &acc.id,
                        index,
                        if first { name } else { "" },
                        arguments,
                    ));
                }
            }
            if let Some(finish) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish = Some(finish.to_string());
            }
        }
        // Each event is held to the cap as it lands, so a `[DONE]` later in the same chunk can't hand on more than it.
        self.fail_past_cap_live();
    }

    /// Decode a `content` field from either a plain string or an array of structured parts
    /// (such as Mistral's `[{"type": "thinking", "thinking": [{"type": "text", "text": "..."}]}, {"type": "text", "text": "..."}]`).
    /// Returns `true` when at least one non-empty thinking or text delta was emitted.
    fn emit_content(&mut self, value: &Value, events: &mut Vec<types::ModelEvent>) -> bool {
        match value {
            Value::String(text) if !text.is_empty() => {
                events.push(types::ModelEvent::TextDelta(text.clone()));
                true
            }
            Value::Array(parts) => {
                let mut emitted = false;
                for part in parts {
                    match part.get("type").and_then(Value::as_str).unwrap_or("") {
                        "thinking" => {
                            if let Some(items) = part.get("thinking").and_then(Value::as_array) {
                                for item in items {
                                    if let Some(text) = item
                                        .get("text")
                                        .and_then(Value::as_str)
                                        .filter(|text| !text.is_empty())
                                    {
                                        self.thought.push_str(text);
                                        events.push(types::ModelEvent::ThinkingDelta(
                                            text.to_string(),
                                        ));
                                        emitted = true;
                                    }
                                }
                            } else if let Some(text) = part
                                .get("thinking")
                                .or_else(|| part.get("text"))
                                .and_then(Value::as_str)
                                .filter(|text| !text.is_empty())
                            {
                                self.thought.push_str(text);
                                events.push(types::ModelEvent::ThinkingDelta(text.to_string()));
                                emitted = true;
                            }
                        }
                        "text" => {
                            if let Some(text) = part
                                .get("text")
                                .and_then(Value::as_str)
                                .filter(|text| !text.is_empty())
                            {
                                events.push(types::ModelEvent::TextDelta(text.to_string()));
                                emitted = true;
                            }
                        }
                        _ => {}
                    }
                }
                emitted
            }
            _ => false,
        }
    }

    fn final_events(&mut self, events: &mut Vec<types::ModelEvent>) {
        if self.done {
            return;
        }
        let finish = self.finish.clone().unwrap_or_default();
        let stop = match finish.as_str() {
            "stop" | "tool_calls" => types::StopReason::EndTurn,
            "length" => types::StopReason::MaxTokens,
            "content_filter" => {
                self.fail(terminal("the provider's content filter"));
                return;
            }
            "" => {
                self.fail(malformed("the stream ended without a finish_reason"));
                return;
            }
            other => {
                self.fail(malformed(format!("finish_reason {other}")));
                return;
            }
        };
        let thought = std::mem::take(&mut self.thought);
        if !thought.is_empty() {
            events.push(reasoning(thought, &self.realm, Vec::new()));
        }
        self.call_bytes = 0;
        for (_, acc) in std::mem::take(&mut self.calls) {
            // The wire writes the call's arguments as JSON text, once, from what the model streamed:
            // its key order and its numbers.
            let arguments = match call_arguments_or_null(&acc.arguments) {
                Ok(arguments) => arguments,
                Err(BadArguments::NotJson) if finish == "length" => continue,
                Err(bad) => {
                    self.fail(malformed(bad.message()));
                    return;
                }
            };
            events.push(events::tool_call(types::ToolCall {
                id: acc.id,
                name: acc.name,
                arguments,
                ..Default::default()
            }));
        }
        if let Some(usage) = self.usage.take() {
            events.push(events::usage(usage));
        }
        events.push(events::done(stop));
        self.done = true;
    }

    fn fail(&mut self, failure: types::ModelFailure) {
        if self.failed.is_none() {
            self.failed = Some(failure);
        }
    }
}

impl crate::Decoder for Decoder {
    fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse {
        Decoder::push(self, chunk)
    }

    fn finish(&mut self) -> types::DecodeResponse {
        Decoder::finish(self)
    }
}
