//! Shared wire-level reasoning replay and `max_tokens` truncation guards.

use serde_json::{Value, json};

use crate::json_text::{self, Path};
use crate::openai_chat::step_kind;

/// Anthropic beta header enabling prefix-binding controls for replayed thinking blocks.
pub const ANTHROPIC_THINKING_BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";
/// The Messages beta that unlocks the `speed: "fast"` request field.
pub const ANTHROPIC_FAST_MODE_BETA: &str = "fast-mode-2026-02-01";

/// Anthropic beta header enabling extended 1-hour prompt cache TTL (`cache_control.ttl = "1h"`).
pub const ANTHROPIC_EXTENDED_CACHE_TTL_BETA: &str = "extended-cache-ttl-2025-04-11";

/// Anthropic beta header enabling inline tool additions/removals without busting prefix cache.
pub const ANTHROPIC_INLINE_TOOLS_BETA: &str = "inline-tools-2026-09-15";

/// Anthropic beta header enabling mid-conversation `output_config` effort changes without busting prefix cache.
pub const ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA: &str =
    "mid-conversation-output-config-2026-07-01";

/// Placeholder tool name declared with `defer_loading: true` on request #1 when inline tool updates are enabled.
pub const DEFERRED_TOOL_PLACEHOLDER_NAME: &str = "__toshi_deferred_tool_placeholder";

/// Maximum Unicode scalar count for a `prompt_cache_key` sent to providers.
pub const MAX_PROMPT_CACHE_KEY_CHARS: usize = 64;

/// Anthropic `thinking.block_binding.prefix_mismatch_behavior` value that drops mismatched blocks.
pub const ANTHROPIC_PREFIX_MISMATCH_DROP_BLOCK: &str = "drop_block";

/// Gemini sentinel signature injected only when a historical `functionCall` genuinely lacks a valid
/// Gemini signature (for example after compaction or cross-model migration).
pub const GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";

/// Clamps a raw prompt cache key candidate to [`MAX_PROMPT_CACHE_KEY_CHARS`] Unicode scalar values.
/// Returns `None` when the trimmed key is empty.
#[must_use]
pub fn clamp_prompt_cache_key(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.chars().take(MAX_PROMPT_CACHE_KEY_CHARS).collect())
}

/// Returns true when `arguments` parses as a complete JSON object without attempting JSON repair.
#[must_use]
pub fn is_complete_json_object(arguments: &str) -> bool {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        return false;
    }
    serde_json::from_str::<Value>(trimmed).is_ok_and(|value| value.is_object())
}

/// Returns `true` when an Anthropic HTTP 400 error indicates a thinking signature or prefix-binding
/// mismatch eligible for a single stateless retry.
#[must_use]
pub fn is_anthropic_thinking_binding_400(status: u32, body: &[u8]) -> bool {
    if status != 400 {
        return false;
    }
    let text = String::from_utf8_lossy(body).to_ascii_lowercase();
    (text.contains("thinking") || text.contains("redacted_thinking"))
        && (text.contains("signature")
            || text.contains("prefix")
            || text.contains("different conversation")
            || text.contains("block_binding")
            || text.contains("cannot be modified"))
}

/// Stateless 1-shot retry helper for Anthropic HTTP 400 thinking-signature/prefix-binding errors.
///
/// Strips `thinking` and `redacted_thinking` blocks from all non-active assistant messages (those
/// before the last real human `user` message — never treating a `tool_result` user message with
/// appended volatile notes or hoisted images as a human user turn) in an encoded Anthropic JSON
/// request body. Replaces only the top-level `"messages"` value span in place so raw `"tools"`
/// schemas and top-level key order stay byte-for-byte intact. Returns `Some(updated_body)` when at
/// least one block was stripped, or `None` when nothing could be stripped.
#[must_use]
pub fn strip_non_active_thinking_blocks(body: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(body).ok()?;
    let span = json_text::span(text, &[Path::Key("messages")])?;
    let mut messages: Vec<Value> = serde_json::from_str(&text[span.clone()]).ok()?;

    // A real human user turn has non-empty content and contains NO `tool_result` block.
    // A `tool_result` user message often has volatile notes (`<context_usage>`) or hoisted error
    // images appended to it; treating it as a human user turn would strip the active turn's
    // thinking block while `thinking: enabled` stays set.
    let last_human_user_idx = messages.iter().rposition(|msg| {
        if msg.get("role").and_then(Value::as_str) != Some("user") {
            return false;
        }
        match msg.get("content") {
            Some(Value::String(s)) => !s.is_empty(),
            Some(Value::Array(blocks)) => {
                !blocks.is_empty()
                    && !blocks.iter().any(|block| {
                        block.get("type").and_then(Value::as_str) == Some("tool_result")
                    })
            }
            _ => false,
        }
    });

    let mut stripped = false;
    for (idx, msg) in messages.iter_mut().enumerate() {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if last_human_user_idx.is_some_and(|user_idx| idx > user_idx) {
            continue;
        }
        let Some(blocks) = msg.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        let before = blocks.len();
        blocks.retain(|block| {
            !matches!(
                block.get("type").and_then(Value::as_str),
                Some("thinking" | "redacted_thinking")
            )
        });
        if blocks.len() < before {
            stripped = true;
        }
    }

    if !stripped {
        return None;
    }

    messages.retain(|msg| match msg.get("content") {
        Some(Value::Array(blocks)) => !blocks.is_empty(),
        _ => true,
    });

    let updated_messages = serde_json::to_vec(&messages).ok()?;
    let mut out = Vec::with_capacity(body.len() - span.len() + updated_messages.len());
    out.extend_from_slice(&body[..span.start]);
    out.extend_from_slice(&updated_messages);
    out.extend_from_slice(&body[span.end..]);
    Some(out)
}

/// Attaches `thinking.block_binding.prefix_mismatch_behavior = "drop_block"` to an Anthropic body.
///
/// Only a body whose `thinking` is already an object with a `type` other than `"disabled"` gets the
/// binding: a bare `{"block_binding": ...}` without `type` is a malformed thinking config, so a body
/// with no thinking config (or thinking disabled) is left unchanged.
pub fn attach_anthropic_prefix_binding(body: &mut Value) {
    let Some(thinking_obj) = body.get_mut("thinking").and_then(Value::as_object_mut) else {
        return;
    };
    let thinking_on = thinking_obj
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind != "disabled");
    if thinking_on {
        let binding = thinking_obj
            .entry("block_binding")
            .or_insert_with(|| json!({}));
        if !binding.is_object() {
            *binding = json!({});
        }
        if let Some(binding_obj) = binding.as_object_mut() {
            binding_obj.insert(
                "prefix_mismatch_behavior".to_owned(),
                json!(ANTHROPIC_PREFIX_MISMATCH_DROP_BLOCK),
            );
        }
    }
}

/// Computes effective total tokens for OpenAI Responses usage without double-counting encrypted
/// reasoning tokens (since `output_tokens` already includes `output_tokens_details.reasoning_tokens`).
#[must_use]
pub fn openai_responses_total_tokens(
    input_tokens: i64,
    output_tokens: i64,
    _reasoning_tokens: i64,
) -> i64 {
    input_tokens.max(0).saturating_add(output_tokens.max(0))
}

/// The stop reason recorded on `step`, trimmed, or `""` when it has none.
fn step_stop_reason(step: &Value) -> &str {
    step.get("stopReason")
        .or_else(|| step.get("stop_reason"))
        .or_else(|| step.pointer("/pluginState/replay/stop_reason"))
        .or_else(|| step.pointer("/pluginState/replay/stopReason"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
}

/// Returns `true` when `step` stopped before the model finished it: at the output limit, or on a
/// cancel or an interrupt.
pub(crate) fn step_is_cut_short(step: &Value) -> bool {
    matches!(
        step_stop_reason(step),
        "STOP_REASON_MAX_TOKENS"
            | "max_tokens"
            | "max_output_tokens"
            | "length"
            | "MAX_TOKENS"
            | "STOP_REASON_CANCELLED"
            | "cancelled"
            | "canceled"
            | "interrupted"
            | "aborted"
            | "incomplete"
    )
}

/// Returns the `prefix_epoch` recorded on a step (or `0` when absent).
pub(crate) fn step_prefix_epoch(step: &Value) -> u64 {
    step.get("prefixEpoch")
        .or_else(|| step.get("prefix_epoch"))
        .or_else(|| step.pointer("/pluginState/replay/prefix_epoch"))
        .or_else(|| step.pointer("/pluginState/replay/prefixEpoch"))
        .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|n| n as u64)))
        .unwrap_or(0)
}

/// Returns `true` when `step` is marked as compacted.
pub(crate) fn step_is_compacted(step: &Value) -> bool {
    step.get("compacted")
        .or_else(|| step.pointer("/pluginState/replay/compacted"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Returns the `prefix_epoch` recorded on a reasoning part, falling back to `step_epoch`.
pub(crate) fn reasoning_prefix_epoch(reasoning: &Value, step_epoch: u64) -> u64 {
    reasoning
        .get("prefixEpoch")
        .or_else(|| reasoning.get("prefix_epoch"))
        .and_then(Value::as_u64)
        .unwrap_or(step_epoch)
}

/// The call named `id` in `step["toolCalls"]`.
fn call_named<'a>(step: &'a Value, id: &str) -> Option<&'a Value> {
    let calls = step.get("toolCalls").and_then(Value::as_array)?;
    calls.iter().find(|call| call["id"].as_str() == Some(id))
}

/// The `TOOL` step that answers `call` of `steps[step_index]`. Call ids are reusable, so the search
/// ends at a later step that makes a call of the same id: what follows answers that one.
fn answer_to<'a>(steps: &'a [Value], step_index: usize, call: &Value) -> Option<&'a Value> {
    let id = call["id"].as_str().filter(|id| !id.is_empty())?;
    steps[step_index + 1..]
        .iter()
        .take_while(|step| call_named(step, id).is_none())
        .find(|step| step_kind(step) == "TOOL" && step["toolCallId"].as_str() == Some(id))
}

/// Whether `call` of `steps[step_index]` was cut off mid-arguments: its arguments are no complete JSON
/// object, and either its step was cut short or the call was closed as cancelled or incomplete. A
/// step often records no stop reason, so the closing `TOOL` step is often the only sign.
fn call_was_cut(steps: &[Value], step_index: usize, call: &Value) -> bool {
    let closed_unrun = || {
        answer_to(steps, step_index, call).is_some_and(|answer| {
            matches!(
                answer["status"].as_str(),
                Some("TASK_STATE_CANCELLED" | "TASK_STATE_INCOMPLETE_INPUT")
            )
        })
    };
    (step_is_cut_short(&steps[step_index]) || closed_unrun())
        && !is_complete_json_object(call["arguments"].as_str().unwrap_or_default())
}

/// Whether the `TOOL` step at `step_index` answers a call [`filter_step_tool_calls`] drops as cut off.
/// Its result must be left out with it: providers refuse a result that answers no call.
pub(crate) fn answers_cut_call(steps: &[Value], step_index: usize) -> bool {
    let Some(id) = steps[step_index]["toolCallId"]
        .as_str()
        .filter(|id| !id.is_empty())
    else {
        return false;
    };
    steps[..step_index]
        .iter()
        .enumerate()
        .rev()
        .find_map(|(at, step)| Some(call_was_cut(steps, at, call_named(step, id)?)))
        .unwrap_or(false)
}

/// Filters `step["toolCalls"]` applying the universal truncation guard for cut-short steps and
/// orphan-call pruning without ever attempting JSON repair on partial arguments.
///
/// Returns `(kept_calls, dropped_any)`.
pub(crate) fn filter_step_tool_calls<'a>(
    steps: &'a [Value],
    step_index: usize,
    step: &'a Value,
) -> (Vec<&'a Value>, bool) {
    let raw_calls: Vec<&Value> = step
        .get("toolCalls")
        .and_then(Value::as_array)
        .map(|calls| calls.iter().collect())
        .unwrap_or_default();
    if raw_calls.is_empty() {
        return (raw_calls, false);
    }

    let total = raw_calls.len();
    let needs_answer = step_is_cut_short(step) || step_index + 1 < steps.len();
    let kept: Vec<&Value> = raw_calls
        .into_iter()
        .filter(|call| !call_was_cut(steps, step_index, call))
        .filter(|call| !needs_answer || answer_to(steps, step_index, call).is_some())
        .collect();
    let dropped_any = kept.len() < total;
    (kept, dropped_any)
}

#[cfg(test)]
mod tests;
