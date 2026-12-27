//! The Messages stream decoder: SSE events to ModelEvents, the usage counters, and the per-stream state.

use super::anthropic_class;
use super::context_mgmt::{OMITTED_THINKING_OPAQUE_PREFIX, encode_compaction_opaque};

use std::collections::BTreeMap;

use serde_json::Value;

use crate::sse::SseDecoder;
use crate::types;

use crate::common::{decode_error, malformed};
use crate::events::{self, BadArguments, call_arguments_object, disconnected, over_cap};
use crate::opaque_budget;
use crate::openai_chat::{CALL_ENTRY_BYTES, MAX_STREAM_BYTES, MAX_TOOL_CALL_ID_BYTES};

pub(super) use crate::common::reasoning;
pub(super) use crate::common::setting_int;

/// Decode one Anthropic SSE stream into ModelEvents.
///
/// realm is realm(base_url) for the request being decoded; reasoning is tagged with it. The decoder holds
/// the SSE buffer, pending thinking and compaction blocks, tool calls and the usage seen so far.
pub struct Decoder {
    realm: String,
    sse: SseDecoder,
    citations: super::citations::Citations,
    // Indexless thinking/compaction streams have a separate slot, never block zero.
    blocks: BTreeMap<Option<i32>, Block>,
    block_bytes: usize,
    calls: BTreeMap<i32, CallAcc>,
    call_bytes: usize,
    usage: UsageAcc,
    stop: Option<String>,
    done: bool,
    failed: Option<types::ModelFailure>,
    max: usize,
}

/// What one replayable block accumulates between its start and its stop.
enum Block {
    Thinking {
        thinking: String,
        signature: String,
        signature_oversized: bool,
    },
    Compaction {
        content: String,
        signature: String,
        encrypted_content: String,
    },
}

/// What one held block's entry costs toward the cap before its text, so a block of nothing still counts.
pub(super) const BLOCK_ENTRY_BYTES: usize = std::mem::size_of::<(i32, Block)>();

impl Block {
    /// What the block holds toward the cap: its entry and its text.
    fn held(&self) -> usize {
        BLOCK_ENTRY_BYTES
            + match self {
                Block::Thinking {
                    thinking,
                    signature,
                    ..
                } => thinking.len() + signature.len(),
                Block::Compaction {
                    content,
                    signature,
                    encrypted_content,
                } => content.len() + signature.len() + encrypted_content.len(),
            }
    }
}

/// One tool call being assembled from its block's input_json_delta events.
#[derive(Default)]
struct CallAcc {
    id: String,
    name: String,
    arguments: String,
}

/// The usage seen so far: Anthropic sends it cumulatively, so each field is the last value it sent.
#[derive(Default)]
struct UsageAcc {
    input: Option<i64>,
    output: Option<i64>,
    cache_read: Option<i64>,
    cache_write: Option<i64>,
    /// The cache diagnostics' missed input tokens, when the provider reported them.
    cache_missed: Option<i64>,
    /// The cache diagnostics' miss reason, trimmed and non-empty.
    cache_miss_reason: Option<String>,
}

impl Decoder {
    /// A decoder for the realm, holding at most MAX_STREAM_BYTES.
    pub fn new(realm: &str) -> Self {
        Self::with_max(realm, MAX_STREAM_BYTES)
    }

    /// A decoder holding at most max bytes, for a test that reaches a cap quickly.
    pub fn with_max(realm: &str, max: usize) -> Self {
        Decoder {
            realm: realm.to_string(),
            sse: SseDecoder::new(),
            citations: Default::default(),
            blocks: BTreeMap::new(),
            block_bytes: 0,
            calls: BTreeMap::new(),
            call_bytes: 0,
            usage: UsageAcc::default(),
            stop: None,
            done: false,
            failed: None,
            max,
        }
    }

    /// Push one chunk of the stream, answering the events it completes.
    pub fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse {
        let mut events = Vec::new();
        if self.done || self.failed.is_some() {
            return types::DecodeResponse {
                events,
                ..Default::default()
            };
        }
        if !chunk.is_empty() {
            self.sse.push(chunk);
            self.drain_lines(&mut events);
        }
        if self.done {
            self.release();
        } else {
            self.fail_past_cap();
        }
        match &self.failed {
            Some(failure) => decode_error(failure),
            None => types::DecodeResponse {
                events,
                ..Default::default()
            },
        }
    }

    /// End the stream: a stream that never reached message_stop is a dropped one.
    pub fn finish(&mut self) -> types::DecodeResponse {
        if !self.done && self.failed.is_none() {
            self.fail(disconnected("the stream ended without message_stop"));
        }
        self.release();
        match &self.failed {
            Some(failure) => decode_error(failure),
            None => types::DecodeResponse {
                ..Default::default()
            },
        }
    }

    /// Parsed attributions after message_stop, in stream order.
    pub fn citations(&self) -> &[super::NativeCitation] {
        if self.done {
            &self.citations.items
        } else {
            &[]
        }
    }

    /// What one stream holds toward MAX_STREAM_BYTES. call_bytes counts each tool call's entry, id, name and
    /// arguments once, as they arrive, and block_bytes each replayable block's entry and text.
    pub fn held(&self) -> usize {
        self.sse.held() + self.live_held()
    }

    fn live_held(&self) -> usize {
        self.block_bytes
            + self.citations.bytes
            + self.call_bytes
            + self.stop.as_ref().map_or(0, String::len)
    }

    fn release(&mut self) {
        self.sse.release();
        self.blocks = BTreeMap::new();
        self.block_bytes = 0;
        self.calls = BTreeMap::new();
        self.call_bytes = 0;
    }

    fn fail(&mut self, failure: types::ModelFailure) {
        self.release();
        if self.failed.is_none() {
            self.citations = Default::default();
            self.failed = Some(failure);
        }
    }

    fn fail_past_cap(&mut self) {
        if self.held() > self.max {
            self.fail(over_cap(self.max));
        }
    }

    fn drain_lines(&mut self, events: &mut Vec<types::ModelEvent>) {
        loop {
            let payload = match self.sse.next_event_strict() {
                Ok(Some(frame)) => frame.data,
                Ok(None) => break,
                Err(_) => {
                    self.fail(malformed("the SSE line isn't UTF-8"));
                    break;
                }
            };
            if self.failed.is_none() && self.live_held() + payload.len() > self.max {
                self.fail(over_cap(self.max));
                break;
            }
            self.dispatch(&payload, events);
            if self.done || self.failed.is_some() {
                break;
            }
        }
    }

    fn dispatch(&mut self, payload: &str, events: &mut Vec<types::ModelEvent>) {
        if self.done {
            return;
        }
        let Ok(object) = serde_json::from_str::<Value>(payload) else {
            self.fail(malformed("the SSE payload isn't JSON"));
            return;
        };
        match object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "message_start" => {
                let message = object.get("message");
                if let Some(usage) = message.and_then(|message| message.get("usage")) {
                    self.record_usage(usage);
                }
                // Both locations count: the top-level object first, then the message's, so each
                // field the message reports wins and each one it leaves out or nulls falls back.
                for diagnostics in [
                    object.get("diagnostics"),
                    message.and_then(|message| message.get("diagnostics")),
                ]
                .into_iter()
                .flatten()
                .filter(|diagnostics| diagnostics.is_object())
                {
                    self.record_diagnostics(diagnostics);
                }
            }
            kind @ ("content_block_start" | "content_block_delta" | "content_block_stop") => {
                let index = match object.get("index") {
                    None => None,
                    Some(raw) => {
                        let Some(i) = raw.as_u64().and_then(|n| i32::try_from(n).ok()) else {
                            return;
                        };
                        Some(i)
                    }
                };
                match kind {
                    "content_block_start" => self.block_start(index, &object, events),
                    "content_block_delta" => self.block_delta(index, &object, events),
                    _ => self.block_stop(index, events),
                }
            }
            "message_delta" => {
                if let Some(stop) = object
                    .get("delta")
                    .and_then(|delta| delta.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    self.stop = Some(stop.to_string());
                }
                if let Some(usage) = object.get("usage") {
                    self.record_usage(usage);
                }
                if let Some(diagnostics) = object.get("diagnostics") {
                    self.record_diagnostics(diagnostics);
                }
            }
            "message_stop" => self.final_events(events),
            "error" => self.fail(event_failure(&object)),
            // ping, and every event kind a later API version adds: nothing to hand on.
            _ => {}
        }
    }

    fn record_usage(&mut self, usage: &Value) {
        let field = |name: &str| usage.get(name).and_then(number);
        if let Some(input) = field("input_tokens") {
            self.usage.input = Some(input);
        }
        if let Some(output) = field("output_tokens") {
            self.usage.output = Some(output);
        }
        if let Some(read) = field("cache_read_input_tokens") {
            self.usage.cache_read = Some(read);
        }
        if let Some(write) = field("cache_creation_input_tokens") {
            self.usage.cache_write = Some(write);
        }
    }

    /// The Cache Diagnostics API's verdict on this request's prompt cache: missed input tokens and a
    /// miss reason, each the last value sent.
    fn record_diagnostics(&mut self, diagnostics: &Value) {
        if let Some(missed) = ["cache_missed_input_tokens", "missed_tokens"]
            .iter()
            .find_map(|name| diagnostics.get(*name).and_then(number))
        {
            self.usage.cache_missed = Some(missed);
        }
        if let Some(reason) = ["cache_miss_reason", "miss_reason", "reason"]
            .iter()
            .filter_map(|name| diagnostics.get(*name).and_then(Value::as_str))
            .map(str::trim)
            .find(|reason| !reason.is_empty())
        {
            self.usage.cache_miss_reason = Some(reason.to_string());
        }
    }

    /// Hold a started block, in place of one its index already had.
    fn hold_block(&mut self, index: Option<i32>, block: Block) {
        self.block_bytes += block.held();
        if let Some(replaced) = self.blocks.insert(index, block) {
            self.block_bytes = self.block_bytes.saturating_sub(replaced.held());
        }
    }

    fn block_start(
        &mut self,
        index: Option<i32>,
        object: &Value,
        events: &mut Vec<types::ModelEvent>,
    ) {
        let block = object.get("content_block");
        let field = |key: &str| {
            block
                .and_then(|block| block.get(key))
                .and_then(Value::as_str)
                .unwrap_or_default()
        };
        match field("type") {
            "text" => {
                let Some(index) = index else { return };
                if !self.citations.try_start(index, &object["content_block"]) {
                    return;
                }
                if let Some(text) = block
                    .and_then(|block| block.get("text"))
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                {
                    self.citations.text(text);
                    events.push(types::ModelEvent::TextDelta(text.to_string()));
                }
            }
            "tool_use" => {
                let Some(index) = index else { return };
                let id = block
                    .and_then(|block| block.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let name = block
                    .and_then(|block| block.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if id.len() > MAX_TOOL_CALL_ID_BYTES {
                    let max = MAX_TOOL_CALL_ID_BYTES;
                    self.fail(malformed(format!(
                        "a tool call's id holds more than {max} bytes"
                    )));
                    return;
                }
                self.call_bytes += CALL_ENTRY_BYTES + id.len() + name.len();
                self.calls.insert(
                    index,
                    CallAcc {
                        id: id.to_string(),
                        name: name.to_string(),
                        arguments: String::new(),
                    },
                );
                events.push(events::tool_call_delta(id, index, name, ""));
            }
            "thinking" => {
                let thinking = field("thinking");
                if !thinking.is_empty() {
                    events.push(types::ModelEvent::ThinkingDelta(thinking.to_string()));
                }
                let signature = field("signature");
                let signature_oversized = !opaque_budget::within_item_budget(signature.len());
                self.hold_block(
                    index,
                    Block::Thinking {
                        thinking: thinking.to_string(),
                        signature: if signature_oversized {
                            String::new()
                        } else {
                            signature.to_string()
                        },
                        signature_oversized,
                    },
                );
            }
            "redacted_thinking" => {
                if let Some(data) = block
                    .and_then(|block| block.get("data"))
                    .and_then(Value::as_str)
                    .filter(|data| {
                        !data.is_empty() && opaque_budget::within_item_budget(data.len())
                    })
                {
                    events.push(reasoning(
                        String::new(),
                        &self.realm,
                        data.as_bytes().to_vec(),
                    ));
                }
            }
            // Server-side native tools (`server_tool_use`, `web_search_tool_result`) are executed by
            // Anthropic and must never enter `self.calls` or emit client ToolCall/ToolCallDelta events.
            "server_tool_use" | "web_search_tool_result" => {}
            "compaction" => {
                self.hold_block(
                    index,
                    Block::Compaction {
                        content: field("content").to_string(),
                        signature: field("signature").to_string(),
                        encrypted_content: field("encrypted_content").to_string(),
                    },
                );
            }
            _ => {}
        }
    }

    fn block_delta(
        &mut self,
        index: Option<i32>,
        object: &Value,
        events: &mut Vec<types::ModelEvent>,
    ) {
        let delta = object.get("delta");
        let field = |key: &str| {
            delta
                .and_then(|delta| delta.get(key))
                .and_then(Value::as_str)
                .unwrap_or_default()
        };
        match field("type") {
            "text_delta" => {
                let Some(index) = index else { return };
                if !self.citations.accepts_text(index) {
                    return;
                }
                if let Some(text) = delta
                    .and_then(|delta| delta.get("text"))
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                {
                    self.citations.text(text);
                    events.push(types::ModelEvent::TextDelta(text.to_string()));
                }
            }
            "input_json_delta" => {
                let Some(index) = index else { return };
                let Some(call) = self.calls.get_mut(&index) else {
                    return;
                };
                let partial = delta
                    .and_then(|delta| delta.get("partial_json"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if partial.is_empty() {
                    return;
                }
                call.arguments.push_str(partial);
                self.call_bytes += partial.len();
                events.push(events::tool_call_delta(&call.id, index, "", partial));
            }
            "thinking_delta" => {
                let text = field("thinking");
                if !text.is_empty() {
                    if let Some(Block::Thinking { thinking, .. }) = self.blocks.get_mut(&index) {
                        thinking.push_str(text);
                        self.block_bytes += text.len();
                    }
                    events.push(types::ModelEvent::ThinkingDelta(text.to_string()));
                }
            }
            "signature_delta" => {
                let delta = field("signature");
                match self.blocks.get_mut(&index) {
                    Some(Block::Thinking {
                        signature,
                        signature_oversized,
                        ..
                    }) if !*signature_oversized => {
                        if opaque_budget::within_item_budget(
                            signature.len().saturating_add(delta.len()),
                        ) {
                            signature.push_str(delta);
                            self.block_bytes += delta.len();
                        } else {
                            *signature_oversized = true;
                            self.block_bytes = self.block_bytes.saturating_sub(signature.len());
                            signature.clear();
                        }
                    }
                    Some(Block::Compaction { signature, .. }) => {
                        signature.push_str(delta);
                        self.block_bytes += delta.len();
                    }
                    _ => {}
                }
            }
            "citations_delta" => {
                if let Some(index) = index {
                    self.citations.add(index, &object["delta"]["citation"]);
                }
            }
            "compaction_delta" => {
                if let Some(Block::Compaction {
                    content,
                    signature,
                    encrypted_content,
                }) = self.blocks.get_mut(&index)
                {
                    for (held, more) in [
                        (content, field("content")),
                        (signature, field("signature")),
                        (encrypted_content, field("encrypted_content")),
                    ] {
                        held.push_str(more);
                        self.block_bytes += more.len();
                    }
                }
            }
            _ => {}
        }
    }

    fn finish_block(&self, block: Block, events: &mut Vec<types::ModelEvent>) {
        let (text, opaque) = match block {
            Block::Thinking {
                thinking,
                signature,
                signature_oversized,
            } => {
                // Unsigned thinking is visible live but cannot be replayed after truncation.
                if signature_oversized
                    || signature.is_empty()
                    || !opaque_budget::within_item_budget(signature.len())
                {
                    return;
                }
                let opaque = if thinking.is_empty() {
                    [OMITTED_THINKING_OPAQUE_PREFIX, signature.as_bytes()].concat()
                } else {
                    signature.into_bytes()
                };
                (thinking, opaque)
            }
            Block::Compaction {
                content,
                signature,
                encrypted_content,
            } => {
                let Some(opaque) =
                    encode_compaction_opaque(&content, &signature, &encrypted_content)
                else {
                    return;
                };
                (String::new(), opaque)
            }
        };
        events.push(reasoning(text, &self.realm, opaque));
    }

    fn block_stop(&mut self, index: Option<i32>, events: &mut Vec<types::ModelEvent>) {
        self.fail_past_cap();
        if self.failed.is_some() {
            return;
        }
        if let Some(block) = self.blocks.remove(&index) {
            self.block_bytes = self.block_bytes.saturating_sub(block.held());
            self.finish_block(block, events);
        }
        let Some(index) = index else { return };
        self.citations.stop(Some(index));
        // A tool_use block lives in `calls`, not `blocks`: emit it now if its arguments are
        // already a complete JSON object, else leave it for `final_events` (which drops it
        // under max_tokens and otherwise fails malformed).
        let Some(Ok(arguments)) = self
            .calls
            .get(&index)
            .map(|call| call_arguments_object(&call.arguments))
        else {
            return;
        };
        let Some(call) = self.calls.remove(&index) else {
            return;
        };
        self.call_bytes = self.call_bytes.saturating_sub(
            CALL_ENTRY_BYTES + call.id.len() + call.name.len() + call.arguments.len(),
        );
        events.push(events::tool_call(types::ToolCall {
            id: call.id,
            name: call.name,
            arguments,
            ..Default::default()
        }));
    }

    fn final_events(&mut self, events: &mut Vec<types::ModelEvent>) {
        if self.done || self.failed.is_some() {
            return;
        }
        self.citations.stop(None);
        // A replayable block whose stop never came still ends with the message.
        let blocks = std::mem::take(&mut self.blocks);
        self.block_bytes = 0;
        for (_, block) in blocks {
            self.finish_block(block, events);
        }
        let Some(stop) = self.stop.clone() else {
            self.fail(malformed("a message without a stop_reason"));
            return;
        };
        let stop_reason = match stop.as_str() {
            "end_turn" | "stop_sequence" | "tool_use" => types::StopReason::EndTurn,
            "max_tokens" | "model_context_window_exceeded" | "pause_turn" => {
                types::StopReason::MaxTokens
            }
            "refusal" => {
                // A refusal is the model's answer, not a provider fault: class refusal, no kind.
                self.fail(types::ModelFailure {
                    class: "refusal".to_string(),
                    message: "the model refused".to_string(),
                    ..Default::default()
                });
                return;
            }
            other => {
                self.fail(malformed(format!("the stop_reason {other}")));
                return;
            }
        };
        let length = stop_reason == types::StopReason::MaxTokens;
        let calls = std::mem::take(&mut self.calls);
        for (_, call) in calls {
            let arguments = match call_arguments_object(&call.arguments) {
                Ok(arguments) => arguments,
                Err(_) if length => continue,
                Err(BadArguments::NotObject) => {
                    self.fail(malformed("a tool call's input isn't a JSON object"));
                    return;
                }
                Err(bad) => {
                    self.fail(malformed(bad.message()));
                    return;
                }
            };
            events.push(events::tool_call(types::ToolCall {
                id: call.id,
                name: call.name,
                arguments,
                ..Default::default()
            }));
        }
        if let Some(usage) = self.usage.build() {
            events.push(events::usage(usage));
        }
        for item in &self.citations.items {
            events.push(types::ModelEvent::Attribution(Box::new(
                types::Attribution {
                    citation: Some(item.citation.clone()),
                    source: Some(item.source.clone()),
                },
            )));
        }
        events.push(events::done(stop_reason));
        self.done = true;
    }
}

impl UsageAcc {
    /// The usage to hand on, absent when the stream sent none.
    fn build(&self) -> Option<types::Usage> {
        if self.input.is_none()
            && self.output.is_none()
            && self.cache_read.is_none()
            && self.cache_write.is_none()
            && self.cache_missed.is_none()
            && self.cache_miss_reason.is_none()
        {
            return None;
        }
        let cache_read = self.cache_read.unwrap_or(0);
        let cache_write = self.cache_write.unwrap_or(0);
        let mut usage = types::Usage {
            prompt_tokens: self.input.unwrap_or(0) + cache_read + cache_write,
            completion_tokens: self.output.unwrap_or(0),
            cached_tokens: cache_read,
            cache_write_tokens: cache_write,
            ..Default::default()
        };
        if let Some(missed) = self.cache_missed {
            usage
                .units
                .insert("cache_missed_input_tokens".to_string(), missed as f64);
        }
        if let Some(reason) = &self.cache_miss_reason {
            usage
                .units
                .insert(format!("cache_miss_reason:{reason}"), 1.0);
        }
        Some(usage)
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

/// A failure the stream's own error event names, classified by its error.type.
fn event_failure(object: &Value) -> types::ModelFailure {
    let error = object.get("error");
    let error_type = error
        .and_then(|error| error.get("type"))
        .and_then(Value::as_str);
    let message = error
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| "the stream carried an error event".to_string());
    let Some(error_type) = error_type else {
        return malformed("an error event with no error.type");
    };
    match anthropic_class(error_type, &message) {
        Some((class, kind)) => types::ModelFailure {
            class: class.to_string(),
            provider_code: error_type.to_string(),
            message,
            kind,
            ..Default::default()
        },
        None => malformed(format!("the error type {error_type}")),
    }
}

/// An Anthropic usage count: a number, or a string holding one.
fn number(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64(),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
}
