//! The Gemini stream decoder: SSE lines to ModelEvents, calls and thought signatures, and the stream state.

use super::classify::{
    bad_stream, classify_error, interaction_usage, is_interaction_event, reasoning, terminal,
    usage_from,
};
use super::{list, string};

use serde_json::Value;

use crate::events::{self, answer, call_arguments_object, disconnected, over_cap};
use crate::json_text::{self, Path};
use crate::opaque_budget;
use crate::openai_chat::{MAX_STREAM_BYTES, MAX_TOOL_CALL_ID_BYTES, int};
use crate::sse::{SseDecoder, SseFrame};
use crate::types;

/// A function call the Interactions stream is still sending.
#[derive(Default)]
struct InteractionCall {
    /// The id the provider gave, empty when the call has a synthesized one.
    given_id: String,
    id: String,
    name: String,
    index: i32,
    arguments: String,
    signature: String,
    signature_oversized: bool,
}

/// Never replay a prefix or suffix of a discarded Interactions signature.
fn append_signature(signature: &mut String, oversized: &mut bool, delta: &str) {
    if *oversized {
        return;
    }
    if opaque_budget::within_item_budget(signature.len().saturating_add(delta.len())) {
        signature.push_str(delta);
    } else {
        *oversized = true;
        signature.clear();
    }
}

/// One Gemini SSE stream, generateContent or Interactions API: each frame says which by its `event_type` or
/// its SSE `event:` line. Its state, call identities and byte budget belong only to this pass.
/// A normal generateContent stop is held until the stream ends so later usage can be counted.
pub struct Decoder {
    sse: SseDecoder,
    /// The Interactions API's id for this interaction, once the stream named it.
    interaction_id: Option<String>,
    /// The Interactions API function call still open.
    call: Option<InteractionCall>,
    next_index: i32,
    realm: String,
    stream: String,
    next_call: u64,
    thought: String,
    thought_signature: String,
    thought_signature_oversized: bool,
    stray_signature: String,
    saw_thought: bool,
    usage: Option<types::Usage>,
    /// A normal stop held until the stream ends.
    pending_stop: Option<types::StopReason>,
    max: usize,
    done: bool,
    failed: Option<types::ModelFailure>,
}

impl Decoder {
    /// Open a stream in the realm Encode used, naming it for the ids it synthesizes.
    pub fn new(realm: &str, stream: &str) -> Self {
        Self::with_max(realm, stream, MAX_STREAM_BYTES)
    }

    /// Open a stream with a smaller held-byte cap, for tests.
    pub fn with_max(realm: &str, stream: &str, max: usize) -> Self {
        Self {
            sse: SseDecoder::new(),
            interaction_id: None,
            call: None,
            next_index: 0,
            realm: realm.into(),
            stream: stream.into(),
            next_call: 0,
            thought: String::new(),
            thought_signature: String::new(),
            thought_signature_oversized: false,
            stray_signature: String::new(),
            saw_thought: false,
            usage: None,
            pending_stop: None,
            max,
            done: false,
            failed: None,
        }
    }

    /// The Interactions API's id for this interaction, from `interaction.created` (or `interaction.start`)
    /// or its completion: the `previous_interaction_id` of the next turn.
    #[must_use]
    pub fn interaction_id(&self) -> Option<&str> {
        self.interaction_id.as_deref()
    }

    /// What the open stream holds toward its byte cap.
    pub fn held(&self) -> usize {
        self.sse.held()
            + self.call.as_ref().map_or(0, |call| {
                call.arguments.len() + call.signature.len() + call.name.len()
            })
            + self.thought.len()
            + self.thought_signature.len()
            + self.stray_signature.len()
    }

    /// Decode a chunk, holding only its unfinished frame and the thinking seen so far.
    pub fn push(&mut self, chunk: &[u8]) -> types::DecodeResponse {
        let mut events = Vec::new();
        if !chunk.is_empty() && !self.done && self.failed.is_none() {
            self.feed(chunk, &mut events);
        }
        if self.done {
            self.release();
        }
        answer(self.failed.as_ref(), events)
    }

    /// Feed one chunk line by line, so the byte cap is checked before each line frames, as it was when
    /// lines were pushed whole: a frame one byte over the cap fails even though it would have drained.
    fn feed(&mut self, chunk: &[u8], events: &mut Vec<types::ModelEvent>) {
        for piece in chunk.split_inclusive(|byte| *byte == b'\n') {
            if self.done || self.failed.is_some() {
                break;
            }
            self.sse.push(piece);
            if self.held() > self.max {
                self.fail(over_cap(self.max));
                break;
            }
            loop {
                let frame = match self.sse.next_event_strict() {
                    Ok(Some(frame)) => frame,
                    Ok(None) => break,
                    Err(_) => {
                        self.fail(*bad_stream("an SSE line isn't UTF-8"));
                        break;
                    }
                };
                if let Err(failure) = self.dispatch_frame(&frame, events) {
                    self.fail(*failure);
                    break;
                }
                if self.done || self.failed.is_some() {
                    break;
                }
            }
        }
    }

    /// End a stream, emitting any usage followed by the normal stop held until now.
    /// A stream that never reached a finish reason is a dropped stream.
    pub fn finish(&mut self) -> types::DecodeResponse {
        let mut events = Vec::new();
        if !self.done && self.failed.is_none() {
            match self.sse.finish_event_strict() {
                Ok(Some(frame)) => {
                    if let Err(failure) = self.dispatch_frame(&frame, &mut events) {
                        self.fail(*failure);
                    }
                }
                Ok(None) => {}
                Err(_) => self.fail(*bad_stream("an SSE line isn't UTF-8")),
            }
        }
        if !self.done && self.failed.is_none() {
            if let Some(reason) = self.pending_stop.take() {
                self.complete(reason, &mut events);
            } else {
                self.fail(disconnected("the stream ended without a finish reason"));
            }
        }
        let response = answer(self.failed.as_ref(), events);
        self.release();
        response
    }

    fn release(&mut self) {
        self.sse.release();
        self.call = None;
        self.thought = String::new();
        self.thought_signature = String::new();
        self.thought_signature_oversized = false;
        self.stray_signature = String::new();
        self.saw_thought = false;
    }

    fn fail(&mut self, failure: types::ModelFailure) {
        self.release();
        self.failed = Some(failure);
    }

    /// One framed SSE event: its payload joins its `data:` lines, its `event:` names its kind when it
    /// has one. An event with no payload carries nothing to dispatch.
    fn dispatch_frame(
        &mut self,
        frame: &SseFrame,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let payload = frame.data.trim_end_matches('\n');
        if payload.is_empty() {
            return Ok(());
        }
        self.dispatch(payload, &frame.event, events)
    }

    fn dispatch(
        &mut self,
        payload: &str,
        event_type: &str,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let value: Value =
            serde_json::from_str(payload).map_err(|_| bad_stream("an SSE event isn't JSON"))?;
        let interaction_kind = value["event_type"]
            .as_str()
            .or_else(|| is_interaction_event(event_type).then_some(event_type));
        if let Some(kind) = interaction_kind {
            return self.interaction(kind, &value, payload, events);
        }
        if let Some(error) = value.get("error").filter(|error| error.is_object()) {
            let status = int(&error["code"]).unwrap_or(0);
            return Err(Box::new(classify_error(
                status,
                error,
                "the stream carried an error event",
            )));
        }
        if let Some(usage) = value.get("usageMetadata").filter(|usage| usage.is_object()) {
            self.usage = Some(usage_from(usage));
        }
        let Some(candidate) = list(&value["candidates"]).first() else {
            if let Some(reason) = value["promptFeedback"]["blockReason"]
                .as_str()
                .filter(|reason| !reason.is_empty())
            {
                return Err(Box::new(terminal(format!(
                    "the prompt was blocked: {reason}"
                ))));
            }
            return Ok(());
        };
        // Candidate-level `groundingMetadata` (groundingChunks/webSearchQueries) is intentionally ignored.
        if self.pending_stop.is_none()
            && let Some(parts) = candidate["content"]["parts"].as_array()
        {
            for (index, part) in parts.iter().enumerate() {
                self.part(payload, index, part, events)?;
            }
        }
        if let Some(reason) = candidate["finishReason"]
            .as_str()
            .filter(|reason| !reason.is_empty())
        {
            if self.pending_stop.is_none() {
                self.flush_reasoning(events);
            }
            self.finish_reason(reason)?;
        }
        Ok(())
    }

    fn part(
        &mut self,
        payload: &str,
        index: usize,
        part: &Value,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let signature = part["thoughtSignature"]
            .as_str()
            .filter(|signature| !signature.is_empty());
        if part["thought"].as_bool() == Some(true) {
            let text = part["text"].as_str().unwrap_or_default();
            self.saw_thought = true;
            self.thought.push_str(text);
            if let Some(signature) = signature {
                self.record_trailing_signature(signature)?;
            } else {
                self.check_held()?;
            }
            if !text.is_empty() {
                events.push(types::ModelEvent::ThinkingDelta(text.to_string()));
            }
            return Ok(());
        }
        if let Some(text) = part["text"].as_str() {
            if let Some(signature) = signature {
                self.record_trailing_signature(signature)?;
            }
            if !text.is_empty() {
                events.push(types::ModelEvent::TextDelta(text.to_string()));
            }
            return Ok(());
        }
        if part["functionCall"].is_object() {
            self.flush_reasoning(events);
            self.function_call(payload, index, part, events)?;
            return Ok(());
        }
        if let Some(signature) = signature {
            self.record_trailing_signature(signature)?;
        }
        Ok(())
    }

    fn function_call(
        &mut self,
        payload: &str,
        index: usize,
        part: &Value,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let call = &part["functionCall"];
        let name = string(&call["name"]);
        if name.is_empty() {
            return Err(bad_stream("a function call has no name"));
        }
        let given = string(&call["id"]);
        let id = if given.is_empty() {
            self.synthesized_id()
        } else {
            if given.len() > MAX_TOOL_CALL_ID_BYTES {
                return Err(bad_stream(
                    "a function call's id is longer than 256 bytes, the most one may be",
                ));
            }
            given.to_string()
        };
        let arguments = match call.get("args") {
            None => "{}".to_string(),
            Some(value) => {
                if !value.is_object() {
                    return Err(bad_stream(
                        "a function call's arguments aren't a JSON object",
                    ));
                }
                let path = [
                    Path::Key("candidates"),
                    Path::Index(0),
                    Path::Key("content"),
                    Path::Key("parts"),
                    Path::Index(index),
                    Path::Key("functionCall"),
                    Path::Key("args"),
                ];
                let raw = json_text::raw(payload, &path)
                    .ok_or_else(|| bad_stream("a function call's arguments aren't JSON"))?;
                json_text::write(raw)
                    .ok_or_else(|| bad_stream("a function call's arguments aren't JSON"))?
            }
        };
        let signature = string(&part["thoughtSignature"]);
        let opaque = if opaque_budget::within_item_budget(signature.len()) {
            signature.as_bytes().to_vec()
        } else {
            Vec::new()
        };
        events.push(events::tool_call(types::ToolCall {
            id,
            name: name.to_string(),
            arguments,
            opaque,
            realm: self.realm.clone(),
            ..Default::default()
        }));
        Ok(())
    }

    pub(super) fn synthesized_id(&mut self) -> String {
        let hash = crate::fnv::fnv1a_u64(self.stream.as_bytes());
        let id = format!("call_{hash:016x}_{}", self.next_call);
        self.next_call = self.next_call.wrapping_add(1);
        id
    }

    fn record_trailing_signature(
        &mut self,
        signature: &str,
    ) -> Result<(), Box<types::ModelFailure>> {
        let oversized = !opaque_budget::within_item_budget(signature.len());
        let signature = if oversized { "" } else { signature };
        if !self.saw_thought && self.thought.is_empty() {
            self.stray_signature = signature.to_string();
        } else {
            self.thought_signature_oversized = oversized;
            self.thought_signature = signature.to_string();
        }
        self.check_held()
    }

    fn check_held(&self) -> Result<(), Box<types::ModelFailure>> {
        if self.held() > self.max {
            return Err(Box::new(over_cap(self.max)));
        }
        Ok(())
    }

    fn flush_reasoning(&mut self, events: &mut Vec<types::ModelEvent>) {
        let oversized = std::mem::take(&mut self.thought_signature_oversized);
        if self.saw_thought || !self.thought.is_empty() {
            let text = std::mem::take(&mut self.thought);
            let opaque = std::mem::take(&mut self.thought_signature);
            self.stray_signature.clear();
            self.saw_thought = false;
            if !oversized || !text.is_empty() {
                events.push(reasoning(text, &self.realm, opaque.into_bytes()));
            }
        } else if !self.stray_signature.is_empty() {
            let opaque = std::mem::take(&mut self.stray_signature);
            events.push(reasoning(String::new(), &self.realm, opaque.into_bytes()));
        }
    }

    fn finish_reason(&mut self, reason: &str) -> Result<(), Box<types::ModelFailure>> {
        match reason {
            "STOP" => {
                self.pending_stop.get_or_insert(types::StopReason::EndTurn);
                Ok(())
            }
            "MAX_TOKENS" => {
                self.pending_stop
                    .get_or_insert(types::StopReason::MaxTokens);
                Ok(())
            }
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
            | "IMAGE_SAFETY" | "LANGUAGE" => Err(Box::new(terminal(format!(
                "the model stopped for {reason}"
            )))),
            "MALFORMED_FUNCTION_CALL"
            | "UNEXPECTED_TOOL_CALL"
            | "OTHER"
            | "FINISH_REASON_UNSPECIFIED" => {
                Err(bad_stream(format!("the model stopped for {reason}")))
            }
            other => Err(bad_stream(format!(
                "the model stopped for an unknown reason {other}"
            ))),
        }
    }

    /// An Interactions API event, typed by its `event_type` or the SSE `event:` line. GA names and the beta
    /// aliases (`interaction.start`, `content.*`, `interaction.complete`) decode alike.
    fn interaction(
        &mut self,
        kind: &str,
        value: &Value,
        payload: &str,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        match kind {
            "interaction.created" | "interaction.start" => self.record_interaction(value),
            "step.delta" | "content.delta" => self.interaction_delta(value, payload, events)?,
            "step.stop" | "content.stop" => self.finish_call(events)?,
            "interaction.completed" | "interaction.complete" => {
                self.record_interaction(value);
                let interaction = value
                    .get("interaction")
                    .filter(|i| i.is_object())
                    .unwrap_or(value);
                let status = string(&interaction["status"]);
                let reason = match status {
                    "" | "completed" | "requires_action" => types::StopReason::EndTurn,
                    "max_tokens" | "incomplete" => types::StopReason::MaxTokens,
                    "failed" => {
                        let error = interaction
                            .get("error")
                            .filter(|e| e.is_object())
                            .unwrap_or(interaction);
                        let code = int(&error["code"]).unwrap_or(0);
                        return Err(Box::new(classify_error(
                            code,
                            error,
                            "the interaction failed",
                        )));
                    }
                    "blocked" => {
                        let why = interaction["block_reason"]
                            .as_str()
                            .filter(|why| !why.is_empty())
                            .unwrap_or("SAFETY");
                        return Err(Box::new(terminal(format!(
                            "the interaction was blocked: {why}"
                        ))));
                    }
                    other => {
                        return Err(bad_stream(format!(
                            "the interaction ended with an unknown status {other}"
                        )));
                    }
                };
                self.finish_call(events)?;
                self.flush_reasoning(events);
                let usage = interaction
                    .get("usage")
                    .or_else(|| value.get("usage"))
                    .filter(|u| u.is_object());
                if let Some(usage) = usage {
                    self.usage = Some(interaction_usage(usage));
                }
                self.complete(reason, events);
            }
            "error" => {
                let error = value
                    .get("error")
                    .filter(|e| e.is_object())
                    .unwrap_or(value);
                let code = int(&error["code"]).unwrap_or(0);
                return Err(Box::new(classify_error(
                    code,
                    error,
                    "the stream carried an error event",
                )));
            }
            // step.start, content.start, interaction.status_update and anything newer carry nothing to emit.
            _ => {}
        }
        Ok(())
    }

    fn record_interaction(&mut self, value: &Value) {
        if let Some(id) = value["interaction"]["id"]
            .as_str()
            .or_else(|| value["interaction_id"].as_str())
            .or_else(|| value["id"].as_str())
            .map(str::trim)
            .filter(|id| !id.is_empty() && id.len() <= MAX_TOOL_CALL_ID_BYTES)
        {
            self.interaction_id = Some(id.to_string());
        }
    }

    fn interaction_delta(
        &mut self,
        value: &Value,
        payload: &str,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let delta = &value["delta"];
        let signature = delta["signature"]
            .as_str()
            .or_else(|| delta["thought_signature"].as_str())
            .filter(|signature| !signature.is_empty());
        match string(&delta["type"]) {
            "text" => {
                self.finish_call(events)?;
                if let Some(signature) = signature.filter(|_| !self.thought_signature_oversized) {
                    self.record_trailing_signature(signature)?;
                }
                let text = string(&delta["text"]);
                if !text.is_empty() {
                    events.push(types::ModelEvent::TextDelta(text.to_string()));
                }
            }
            kind @ ("thought" | "thought_summary" | "thought_signature") => {
                self.finish_call(events)?;
                let text = match kind {
                    "thought" => delta["thought"]
                        .as_str()
                        .or_else(|| delta["text"].as_str())
                        .unwrap_or_default(),
                    "thought_summary" => delta["content"]["text"]
                        .as_str()
                        .or_else(|| delta["text"].as_str())
                        .unwrap_or_default(),
                    _ => "",
                };
                self.saw_thought = true;
                self.thought.push_str(text);
                if let Some(signature) = signature {
                    append_signature(
                        &mut self.thought_signature,
                        &mut self.thought_signature_oversized,
                        signature,
                    );
                }
                self.check_held()?;
                if !text.is_empty() {
                    events.push(types::ModelEvent::ThinkingDelta(text.to_string()));
                }
            }
            "function_call" => {
                self.flush_reasoning(events);
                self.call_delta(delta, signature, payload, events)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// A function_call delta: whole arguments (an object) complete the call at once; arguments streamed as
    /// text open it, add to it, and complete it at its step's stop or the next item.
    fn call_delta(
        &mut self,
        delta: &Value,
        signature: Option<&str>,
        payload: &str,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let given = string(&delta["id"]);
        if given.len() > MAX_TOOL_CALL_ID_BYTES {
            return Err(bad_stream(
                "a function call's id is longer than 256 bytes, the most one may be",
            ));
        }
        let continues = self
            .call
            .as_ref()
            .is_some_and(|call| given.is_empty() || call.given_id == given);
        if !continues {
            self.finish_call(events)?;
            let name = string(&delta["name"]);
            if name.is_empty() {
                return Err(bad_stream("a function call has no name"));
            }
            let id = if given.is_empty() {
                self.synthesized_id()
            } else {
                given.to_string()
            };
            self.call = Some(InteractionCall {
                given_id: given.to_string(),
                id,
                name: name.to_string(),
                index: self.next_index,
                ..Default::default()
            });
            self.next_index = self.next_index.saturating_add(1);
        }
        let Some(call) = self.call.as_mut() else {
            return Ok(());
        };
        if let Some(signature) = signature {
            append_signature(
                &mut call.signature,
                &mut call.signature_oversized,
                signature,
            );
        }
        match delta.get("arguments").or_else(|| delta.get("args")) {
            Some(Value::String(fragment)) => {
                call.arguments.push_str(fragment);
                if !fragment.is_empty() {
                    events.push(events::tool_call_delta(
                        &call.id, call.index, &call.name, fragment,
                    ));
                }
                self.check_held()?;
            }
            Some(arguments) if arguments.is_object() => {
                let key = if delta.get("arguments").is_some() {
                    "arguments"
                } else {
                    "args"
                };
                let raw = json_text::raw(payload, &[Path::Key("delta"), Path::Key(key)])
                    .ok_or_else(|| bad_stream("a function call's arguments aren't JSON"))?;
                call.arguments = raw.to_string();
                self.finish_call(events)?;
            }
            Some(Value::Null) | None => {}
            Some(_) => {
                return Err(bad_stream(
                    "a function call's arguments aren't a JSON object",
                ));
            }
        }
        Ok(())
    }

    /// Complete the open function call, if any, its arguments canonical JSON.
    fn finish_call(
        &mut self,
        events: &mut Vec<types::ModelEvent>,
    ) -> Result<(), Box<types::ModelFailure>> {
        let Some(call) = self.call.take() else {
            return Ok(());
        };
        let arguments = call_arguments_object(&call.arguments)
            .map_err(|_| bad_stream("a function call's arguments aren't a JSON object"))?;
        events.push(events::tool_call(types::ToolCall {
            id: call.id,
            name: call.name,
            arguments,
            opaque: call.signature.into_bytes(),
            realm: self.realm.clone(),
            ..Default::default()
        }));
        Ok(())
    }
    fn complete(&mut self, reason: types::StopReason, events: &mut Vec<types::ModelEvent>) {
        if let Some(usage) = self.usage.take() {
            events.push(events::usage(usage));
        }
        events.push(events::done(reason));
        self.done = true;
    }
}
