use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hasher};

use serde_json::{Value, json};

use crate::common::{StreamWire, WireSpec, bad_stream};
use crate::events::{self, answer, call_arguments_or_null, disconnected, over_cap};
use crate::opaque_budget::within_item_budget;
use crate::openai_chat::{CALL_ENTRY_BYTES, MAX_STREAM_BYTES, MAX_TOOL_CALL_ID_BYTES, int};
use crate::sse::SseDecoder;
use crate::stream_table::InvalidRequest;
use crate::types;

use super::*;

const MAX_TRACKED_REASONING_ITEMS: usize = 256;

// Keep deduplication bounded independently of provider ID and ciphertext lengths.
fn text_fingerprint(text: &str) -> (usize, u64, u64) {
    let hash = |prefix| {
        let mut hasher = DefaultHasher::new();
        hasher.write_u8(prefix);
        hasher.write(text.as_bytes());
        hasher.finish()
    };
    (text.len(), hash(0), hash(1))
}

#[derive(Default)]
struct Call {
    custom: bool,
    id: String,
    item_id: String,
    name: String,
    arguments: Option<String>,
}

/// One Responses stream, SSE or WebSocket: an SSE event (`event:`/`data:` lines) and a raw WebSocket text
/// frame (one JSON object per line) decode alike. Its state, call identities and byte budget belong only to
/// this pass.
pub struct Decoder {
    pending: Vec<u8>,
    sse: SseDecoder,
    sse_data_held: bool,
    calls: BTreeMap<i32, Call>,
    call_ids: BTreeSet<String>,
    item_ids: BTreeSet<String>,
    call_bytes: usize,
    realm: String,
    max: usize,
    response_id: Option<String>,
    done: bool,
    completed: bool,
    image_context_compression: Option<String>,
    previous_response_not_found: bool,
    failed: Option<types::ModelFailure>,
    reasoning_summary_has_text: bool,
    reasoning_summary_part_sep_pending: bool,
    reasoning_summary_ends_with_newline: bool,
    emitted_reasoning_ids: BTreeSet<(usize, u64, u64)>,
    emitted_reasoning_indices: BTreeSet<usize>,
    emitted_reasoning_unkeyed: BTreeSet<(usize, u64, u64)>,
}

impl Decoder {
    /// Open a stream in the realm Encode used.
    pub fn new(realm: &str) -> Self {
        Self::with_max(realm, MAX_STREAM_BYTES)
    }

    /// Open a stream with a smaller held-byte cap, for tests.
    pub fn with_max(realm: &str, max: usize) -> Self {
        Self {
            pending: Vec::new(),
            sse: SseDecoder::new(),
            sse_data_held: false,
            calls: BTreeMap::new(),
            call_ids: BTreeSet::new(),
            item_ids: BTreeSet::new(),
            call_bytes: 0,
            realm: realm.into(),
            max,
            response_id: None,
            done: false,
            completed: false,
            image_context_compression: None,
            previous_response_not_found: false,
            failed: None,
            reasoning_summary_has_text: false,
            reasoning_summary_part_sep_pending: false,
            reasoning_summary_ends_with_newline: false,
            emitted_reasoning_ids: BTreeSet::new(),
            emitted_reasoning_indices: BTreeSet::new(),
            emitted_reasoning_unkeyed: BTreeSet::new(),
        }
    }

    /// The `response.id` extracted from `response.completed` (or `response.created` / `response.incomplete`).
    #[must_use]
    pub fn response_id(&self) -> Option<&str> {
        self.response_id.as_deref()
    }

    /// Whether the stream ended in `response.completed`; `response.incomplete`, an error or a bare end is not.
    #[must_use]
    pub fn completed(&self) -> bool {
        self.completed
    }

    /// The `image.context_compression` the completed response reported, when non-empty.
    #[must_use]
    pub fn image_context_compression(&self) -> Option<&str> {
        self.image_context_compression.as_deref()
    }

    /// Whether the stream's error said the `previous_response_id` it continued is unknown or expired.
    #[must_use]
    pub fn is_previous_response_not_found(&self) -> bool {
        self.previous_response_not_found
    }

    /// What the open stream holds toward its byte cap.
    pub fn held(&self) -> usize {
        self.pending.len() + self.sse.held() + self.call_bytes
    }

    /// Decode a chunk, holding only its unfinished frame and each call's state.
    pub fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse {
        let mut events = Vec::new();
        if self.done {
            self.release();
        } else if self.failed.is_none() {
            for piece in chunk.split_inclusive(|byte| *byte == b'\n') {
                if self.done || self.failed.is_some() {
                    break;
                }
                if self.held().saturating_add(piece.len()) > self.max {
                    self.fail(over_cap(self.max));
                    break;
                }
                self.pending.extend_from_slice(piece);
                if piece.ends_with(b"\n") {
                    let line = std::mem::take(&mut self.pending);
                    if let Err(failure) = self.process_line(&line, &mut events) {
                        self.fail(*failure);
                    }
                }
            }
            if self.done {
                self.release();
            }
        }
        answer(self.failed.as_ref(), events)
    }

    /// End a stream. A stream that never reached its end mark is a dropped stream.
    pub fn finish(&mut self) -> types::DecodeResponse {
        let mut events = Vec::new();
        // Flush a trailing WebSocket frame without its newline, or a trailing SSE frame never blank-terminated.
        if !self.done && self.failed.is_none() {
            self.flush_trailing(&mut events);
        }
        if !self.done && self.failed.is_none() {
            self.fail(disconnected(
                "the stream ended without response.completed or response.incomplete",
            ));
        }
        answer(self.failed.as_ref(), events)
    }

    fn release(&mut self) {
        self.pending = Vec::new();
        self.sse.release();
        self.sse_data_held = false;
        self.calls.clear();
        self.call_ids.clear();
        self.item_ids.clear();
        self.emitted_reasoning_ids.clear();
        self.emitted_reasoning_indices.clear();
        self.emitted_reasoning_unkeyed.clear();
        self.call_bytes = 0;
        self.reasoning_summary_has_text = false;
        self.reasoning_summary_part_sep_pending = false;
        self.reasoning_summary_ends_with_newline = false;
    }

    fn fail(&mut self, failure: types::ModelFailure) {
        self.release();
        self.response_id = None;
        self.failed = Some(failure);
    }

    fn record_response_id(&mut self, frame: &Value, response: &Value) {
        if let Some(id) = response["id"]
            .as_str()
            .or_else(|| frame["response_id"].as_str())
            .map(str::trim)
            .filter(|id| !id.is_empty() && id.len() <= MAX_TOOL_CALL_ID_BYTES)
        {
            self.response_id = Some(id.to_owned());
        }
    }

    fn process_line(
        &mut self,
        line: &[u8],
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let Ok(line) = std::str::from_utf8(line) else {
            return Err(bad_stream("an SSE line isn't UTF-8"));
        };
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() || trimmed.starts_with("data:") || trimmed.starts_with("event:") {
            if trimmed.starts_with("data:") {
                self.sse_data_held = true;
            }
            self.sse.push(line.as_bytes());
            loop {
                let frame = match self.sse.next_event_strict() {
                    Ok(Some(frame)) => frame,
                    Ok(None) => break,
                    Err(_) => return Err(bad_stream("an SSE line isn't UTF-8")),
                };
                self.sse_data_held = false;
                self.dispatch(&frame.data, &frame.event, events)?;
                if self.done || self.failed.is_some() {
                    break;
                }
            }
        } else if !self.sse_data_held && trimmed.trim_start().starts_with('{') {
            // A raw WebSocket text frame: one whole JSON event, typed by its own `type` field.
            self.dispatch(trimmed.trim(), "", events)?;
        }
        Ok(())
    }

    fn flush_trailing(&mut self, events: &mut Vec<types::ModelEvent>) {
        let pending = std::mem::take(&mut self.pending);
        if !pending.is_empty() {
            let Ok(text) = std::str::from_utf8(&pending) else {
                let failure = bad_stream("an SSE line isn't UTF-8");
                self.fail(*failure);
                return;
            };
            let trimmed = text.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() || trimmed.starts_with("data:") || trimmed.starts_with("event:") {
                if trimmed.starts_with("data:") {
                    self.sse_data_held = true;
                }
                self.sse.push(text.as_bytes());
            } else if !self.sse_data_held && trimmed.trim_start().starts_with('{') {
                if let Err(failure) = self.dispatch(trimmed.trim(), "", events) {
                    self.fail(*failure);
                }
                return;
            }
        }
        loop {
            let frame = match self.sse.finish_event_strict() {
                Ok(Some(frame)) => frame,
                Ok(None) => break,
                Err(_) => {
                    self.fail(*bad_stream("an SSE line isn't UTF-8"));
                    break;
                }
            };
            self.sse_data_held = false;
            if let Err(failure) = self.dispatch(&frame.data, &frame.event, events) {
                self.fail(*failure);
            }
            if self.done || self.failed.is_some() {
                break;
            }
        }
    }

    fn record_encrypted_reasoning(&mut self, id: &str, index: Option<usize>, encrypted: &str) {
        if !id.is_empty() && self.emitted_reasoning_ids.len() < MAX_TRACKED_REASONING_ITEMS {
            self.emitted_reasoning_ids.insert(text_fingerprint(id));
        }
        if let Some(index) = index {
            if self.emitted_reasoning_indices.len() < MAX_TRACKED_REASONING_ITEMS {
                self.emitted_reasoning_indices.insert(index);
            }
        } else if id.is_empty()
            && self.emitted_reasoning_unkeyed.len() < MAX_TRACKED_REASONING_ITEMS
        {
            self.emitted_reasoning_unkeyed
                .insert(text_fingerprint(encrypted));
        }
    }

    fn dispatch(
        &mut self,
        payload: &str,
        event_type: &str,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let value: Value =
            serde_json::from_str(payload).map_err(|_| bad_stream("an SSE event isn't JSON"))?;
        let frame = &value;
        let item = &frame["item"];
        let response = &frame["response"];
        match frame["type"].as_str().unwrap_or(event_type) {
            "response.created" => self.record_response_id(frame, response),
            "response.output_text.delta" => {
                events.push(types::ModelEvent::TextDelta(delta(frame)?.into()))
            }
            "response.output_item.added" if item["type"] == "reasoning" => {
                self.reasoning_summary_has_text = false;
                self.reasoning_summary_part_sep_pending = false;
                self.reasoning_summary_ends_with_newline = false;
                events.push(types::ModelEvent::ThinkingProgress(Box::new(
                    types::ThinkingProgress {
                        phase: "start".into(),
                        estimated_tokens: 0,
                        thinking_ms: 0,
                    },
                )));
            }
            "response.reasoning_summary_part.added" => {
                if self.reasoning_summary_has_text {
                    self.reasoning_summary_part_sep_pending = true;
                }
            }
            "response.reasoning_summary_text.delta" => {
                let text = delta(frame)?;
                if text.is_empty() {
                    events.push(types::ModelEvent::ThinkingDelta(String::new()));
                } else {
                    if std::mem::take(&mut self.reasoning_summary_part_sep_pending)
                        && !text.starts_with('\n')
                    {
                        let sep = if self.reasoning_summary_ends_with_newline {
                            "\n"
                        } else {
                            "\n\n"
                        };
                        events.push(types::ModelEvent::ThinkingDelta(format!("{sep}{text}")));
                    } else {
                        events.push(types::ModelEvent::ThinkingDelta(text.into()));
                    }
                    self.reasoning_summary_has_text = true;
                    self.reasoning_summary_ends_with_newline = text.ends_with('\n');
                }
            }
            "response.reasoning_text.delta" => {
                events.push(types::ModelEvent::ThinkingDelta(delta(frame)?.into()));
            }
            "response.output_item.added" if item["type"] == "function_call" => {
                self.start_call(frame, false, events)?
            }
            "response.output_item.added" if item["type"] == "custom_tool_call" => {
                self.start_call(frame, true, events)?
            }
            "response.function_call_arguments.delta" => self.call_delta(frame, false, events)?,
            "response.custom_tool_call_input.delta" => self.call_delta(frame, true, events)?,
            "response.function_call_arguments.done" => {
                self.finish_call(frame, &Value::Null, false, events)?
            }
            "response.custom_tool_call_input.done" => {
                self.finish_call(frame, &Value::Null, true, events)?
            }
            "response.output_item.done" if item["type"] == "function_call" => {
                self.finish_call(frame, item, false, events)?
            }
            "response.output_item.done" if item["type"] == "custom_tool_call" => {
                self.finish_call(frame, item, true, events)?
            }
            "response.output_item.added" if item["type"] == "compaction" => {}
            "response.output_item.done" if item["type"] == "compaction" => {
                if let Some(compaction) = context_mgmt::compaction_event(item, &self.realm) {
                    events.push(compaction);
                }
            }
            // Native web search server items and url_citation annotations stay server-side; ignore cleanly.
            "response.output_item.added" | "response.output_item.done"
                if item["type"] == "web_search_call" => {}
            "response.web_search_call.in_progress"
            | "response.web_search_call.searching"
            | "response.web_search_call.completed"
            | "response.output_text.annotation.added" => {}
            "response.output_item.done" if item["type"] == "reasoning" => {
                self.reasoning_summary_has_text = false;
                self.reasoning_summary_part_sep_pending = false;
                self.reasoning_summary_ends_with_newline = false;
                let encrypted = string(&item["encrypted_content"]);
                if !encrypted.is_empty() && within_item_budget(encrypted.len()) {
                    let index = frame["output_index"]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok());
                    self.record_encrypted_reasoning(string(&item["id"]), index, encrypted);
                }
                events.push(context_mgmt::reasoning_item_event(item, &self.realm));
            }
            "response.completed" => {
                if self.calls.values().any(|call| call.arguments.is_some()) {
                    return Err(bad_stream(
                        "the response completed with an unfinished tool call",
                    ));
                }
                self.record_response_id(frame, response);
                let refused = list(&response["output"]).iter().any(|item| {
                    list(&item["content"])
                        .iter()
                        .any(|part| part["type"] == "refusal")
                });
                if refused {
                    return Err(Box::new(types::ModelFailure {
                        class: "refusal".into(),
                        message: "the model refused".into(),
                        ..Default::default()
                    }));
                }
                // Some streams only carry the sealed reasoning in the final snapshot.
                for (idx, item) in list(&response["output"]).iter().enumerate() {
                    let encrypted = string(&item["encrypted_content"]);
                    let id = string(&item["id"]);
                    if item["type"] != "reasoning"
                        || encrypted.is_empty()
                        || !within_item_budget(encrypted.len())
                        || (!id.is_empty()
                            && self.emitted_reasoning_ids.contains(&text_fingerprint(id)))
                        || self.emitted_reasoning_indices.contains(&idx)
                        || self
                            .emitted_reasoning_unkeyed
                            .contains(&text_fingerprint(encrypted))
                    {
                        continue;
                    }
                    self.record_encrypted_reasoning(id, Some(idx), encrypted);
                    events.push(context_mgmt::reasoning_item_event(item, &self.realm));
                }
                self.complete(response, types::StopReason::EndTurn, events);
                self.completed = true;
            }
            "response.incomplete" => {
                self.record_response_id(frame, response);
                let reason = string(&response["incomplete_details"]["reason"]);
                match reason {
                    "content_filter" | "refusal" => {
                        let message = if reason == "refusal" {
                            "the model refused"
                        } else {
                            "the response was stopped by the content filter"
                        };
                        return Err(Box::new(classify_error(
                            200,
                            &json!({"code":reason}),
                            message,
                        )));
                    }
                    "max_output_tokens" => {
                        self.complete(response, types::StopReason::MaxTokens, events)
                    }
                    _ => return Err(bad_stream("response.incomplete has no recognised reason")),
                }
            }
            "response.failed" | "error" => {
                let error = response
                    .get("error")
                    .or_else(|| frame.get("error"))
                    .unwrap_or(frame);
                if is_previous_response_not_found_error(
                    error["code"].as_str(),
                    string(&error["message"]),
                ) {
                    self.previous_response_not_found = true;
                }
                let failure = classify_error(200, error, "the stream carried an error event");
                return Err(Box::new(failure));
            }
            _ => {}
        }
        Ok(())
    }

    fn complete(
        &mut self,
        response: &Value,
        reason: types::StopReason,
        events: &mut Vec<types::ModelEvent>,
    ) {
        if let Some(compression) = response["image"]["context_compression"]
            .as_str()
            .map(str::trim)
            .filter(|compression| !compression.is_empty())
        {
            self.image_context_compression = Some(compression.to_owned());
        }
        let usage = &response["usage"];
        let units = cache_diagnostics(&response["prompt_cache_diagnostics"]);
        if usage.is_object() || !units.is_empty() {
            let count = |value| int(value).unwrap_or_default();
            let completion_tokens = count(&usage["output_tokens"]);
            let reasoning_tokens =
                count(&usage["output_tokens_details"]["reasoning_tokens"]).min(completion_tokens);
            let mut usage = types::Usage {
                prompt_tokens: count(&usage["input_tokens"]),
                completion_tokens,
                cached_tokens: count(&usage["input_tokens_details"]["cached_tokens"]),
                reasoning_tokens,
                ..Default::default()
            };
            usage.units.extend(units);
            events.push(events::usage(usage));
        }
        events.push(events::done(reason));
        self.done = true;
        self.release();
    }
}

/// Whether the provider lost the previous response or cannot replay its persisted state.
/// Both require a fresh request without `previous_response_id`, not stripping encrypted content.
pub fn is_previous_response_not_found_error(code: Option<&str>, message: &str) -> bool {
    if code == Some("previous_response_not_found") {
        return true;
    }
    let message = message.to_ascii_lowercase();
    let cannot_replay = message.contains("cannot replay") || message.contains("unable to replay");
    message.contains("previous_response_not_found")
        || (message.contains("persisted response")
            && (cannot_replay || message.contains("start a new response")))
        || (message.contains("previous_response_id")
            && (cannot_replay
                || ["not found", "invalid", "expired", "unsupported"]
                    .iter()
                    .any(|word| message.contains(word))))
}

/// The provider's prompt cache diagnostics as usage units: `cache_missed_input_tokens` counts the missed
/// input tokens and `cache_miss_reason:<reason>` names why the cache missed.
fn cache_diagnostics(diagnostics: &Value) -> Vec<(String, f64)> {
    let mut units = Vec::new();
    if !diagnostics.is_object() {
        return units;
    }
    if let Some(missed) = ["cache_missed_input_tokens", "missed_tokens"]
        .iter()
        .find_map(|key| int(&diagnostics[*key]))
    {
        units.push(("cache_missed_input_tokens".to_string(), missed as f64));
    }
    if let Some(reason) = ["cache_miss_reason", "miss_reason", "reason"]
        .iter()
        .find_map(|key| {
            diagnostics[*key]
                .as_str()
                .map(str::trim)
                .filter(|reason| !reason.is_empty())
        })
    {
        units.push((format!("cache_miss_reason:{reason}"), 1.0));
    }
    units
}

impl Decoder {
    fn start_call(
        &mut self,
        frame: &Value,
        custom: bool,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let index = index(frame)?;
        let item = &frame["item"];
        let (id, item_id, name) = (
            string(&item["call_id"]),
            string(&item["id"]),
            string(&item["name"]),
        );
        if id.is_empty() || id.len() > MAX_TOOL_CALL_ID_BYTES || name.is_empty() {
            return Err(bad_stream(
                "a function call has a missing name or a missing or too long call id",
            ));
        }
        if self.calls.contains_key(&index)
            || self.call_ids.contains(id)
            || (!item_id.is_empty() && self.item_ids.contains(item_id))
        {
            return Err(bad_stream("a function call reuses another item's identity"));
        }
        let arguments = string(&item[if custom { "input" } else { "arguments" }]);
        self.reserve_call(
            CALL_ENTRY_BYTES.max(std::mem::size_of::<i32>() + std::mem::size_of::<Call>())
                + 2 * (id.len() + item_id.len())
                + name.len()
                + arguments.len()
                + 2 * std::mem::size_of::<String>(),
        )?;
        self.call_ids.insert(id.into());
        if !item_id.is_empty() {
            self.item_ids.insert(item_id.into());
        }
        self.calls.insert(
            index,
            Call {
                custom,
                id: id.into(),
                item_id: item_id.into(),
                name: name.into(),
                arguments: Some(arguments.into()),
            },
        );
        events.push(events::tool_call_delta(id, index, name, arguments));
        Ok(())
    }

    fn call_delta(
        &mut self,
        frame: &Value,
        custom: bool,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let index = index(frame)?;
        let text = delta(frame)?;
        self.reserve_call(text.len())?;
        let call = self.call(index, frame, &Value::Null, custom)?;
        let Some(arguments) = &mut call.arguments else {
            return Err(bad_stream("a function call has a delta after its end"));
        };
        arguments.push_str(text);
        events.push(events::tool_call_delta(&call.id, index, "", text));
        Ok(())
    }

    fn finish_call(
        &mut self,
        frame: &Value,
        item: &Value,
        custom: bool,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let index = index(frame)?;
        let call = self.call(index, frame, item, custom)?;
        let Some(accumulated) = call.arguments.take() else {
            return Ok(());
        };
        let key = if custom { "input" } else { "arguments" };
        let final_text = frame[key].as_str().or_else(|| item[key].as_str());
        // Prefer the streamed arguments when the final event repeats them in a different format.
        let arguments = if accumulated.is_empty() {
            final_text.unwrap_or("")
        } else {
            &accumulated
        };
        let arguments = if custom {
            custom_tools::normalize_custom_call_input(&call.name, arguments)
        } else {
            call_arguments_or_null(arguments).map_err(|bad| bad_stream(bad.message()))?
        };
        events.push(events::tool_call(types::ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments,
            ..Default::default()
        }));
        self.call_bytes -= accumulated.len();
        Ok(())
    }

    fn call(
        &mut self,
        index: i32,
        frame: &Value,
        item: &Value,
        custom: bool,
    ) -> Result<&mut Call, Box<types::ModelFailure>> {
        let call = self
            .calls
            .get_mut(&index)
            .ok_or_else(|| bad_stream("a function call event has no matching added item"))?;
        if call.custom != custom {
            return Err(bad_stream("a tool call event has the wrong call type"));
        }
        if frame["item_id"]
            .as_str()
            .or_else(|| item["id"].as_str())
            .is_some_and(|id| id != call.item_id)
            || frame["call_id"]
                .as_str()
                .or_else(|| item["call_id"].as_str())
                .is_some_and(|id| id != call.id)
            || item["name"].as_str().is_some_and(|name| name != call.name)
        {
            return Err(bad_stream("a function call event names another item"));
        }
        Ok(call)
    }

    fn reserve_call(&mut self, bytes: usize) -> Result<(), Box<types::ModelFailure>> {
        if self.held().saturating_add(bytes) > self.max {
            return Err(Box::new(over_cap(self.max)));
        }
        self.call_bytes += bytes;
        Ok(())
    }
}

fn index(frame: &Value) -> Result<i32, Box<types::ModelFailure>> {
    int(&frame["output_index"])
        .and_then(|value| i32::try_from(value).ok())
        .filter(|value| *value >= 0)
        .ok_or_else(|| bad_stream("a function call event has no valid output index"))
}

fn delta(frame: &Value) -> Result<&str, Box<types::ModelFailure>> {
    frame["delta"]
        .as_str()
        .ok_or_else(|| bad_stream("an SSE delta isn't a string"))
}

/// The openai-responses spec: its encode and classify, and the decoder its streams open with.
#[derive(Default)]
pub struct ResponsesSpec;

impl WireSpec for ResponsesSpec {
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

    fn realm(&self, request: &types::DecodeRequest) -> Result<String, InvalidRequest> {
        if request.base_url.trim().is_empty() {
            return Err(InvalidRequest::new(
                "base_url",
                "a stream opens with the base_url Encode got",
            ));
        }
        super::realm(&request.base_url).ok_or_else(|| {
            InvalidRequest::new(
                "base_url",
                "an http or https address with a host, as Encode takes",
            )
        })
    }
}

/// The openai-responses wire: the shared [`StreamWire`] over `ResponsesSpec`.
pub type OpenAiResponses = StreamWire<ResponsesSpec>;

impl crate::Decoder for Decoder {
    fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse {
        Decoder::push(self, chunk)
    }

    fn finish(&mut self) -> types::DecodeResponse {
        Decoder::finish(self)
    }

    fn response_id(&self) -> Option<&str> {
        Decoder::response_id(self)
    }

    fn completed(&self) -> bool {
        Decoder::completed(self)
    }

    fn image_context_compression(&self) -> Option<&str> {
        Decoder::image_context_compression(self)
    }

    fn is_previous_response_not_found(&self) -> bool {
        Decoder::is_previous_response_not_found(self)
    }
}
