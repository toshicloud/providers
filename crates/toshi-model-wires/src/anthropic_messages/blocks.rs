//! The Messages content blocks: tool choice, tools, media, tool results, user and assistant turns,
//! replayed reasoning, and cache breakpoints.

use super::context_mgmt::{
    COMPACTION_OPAQUE_STR, OMITTED_THINKING_OPAQUE_STR, REDACTED_THINKING_OPAQUE_STR,
    replay_compaction_block,
};
use super::encode::CacheRetention;

use crate::json_text;
use crate::media_uri::{base64_data_uri, is_image_media_type, is_safe_https_url};
use crate::openai_chat::{part_text, step_kind, text_parts};
use crate::replay;
use serde_json::{Value, json};
use std::borrow::Cow;

/// Map a wire-neutral `settings.tool_choice` onto Anthropic's `tool_choice` object.
pub(super) fn anthropic_tool_choice(choice: &Value) -> Option<Value> {
    if let Some(raw) = choice.as_str() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        return Some(match trimmed {
            "none" => json!({ "type": "none" }),
            "auto" => json!({ "type": "auto" }),
            "any" | "required" => json!({ "type": "any" }),
            name => json!({ "type": "tool", "name": name }),
        });
    }
    if choice.is_object() {
        if choice.get("type").and_then(Value::as_str).is_some() {
            return Some(choice.clone());
        }
        if let Some(name) = choice
            .pointer("/function/name")
            .or_else(|| choice.get("name"))
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
        {
            return Some(json!({ "type": "tool", "name": name }));
        }
    }
    None
}

/// One inline `tool_addition` / `tool_removal` block, with the step it follows when the caller
/// anchored it (`after_step_id`).
pub(super) struct InlineToolUpdate {
    pub(super) after_step_id: Option<String>,
    pub(super) block: Value,
}

/// Build inline `tool_addition` / `tool_removal` updates from `settings["tool_updates"]`, in order.
/// An entry may carry a non-empty `after_step_id` (or `afterStepId`) naming the step it follows.
pub(super) fn inline_tool_updates(settings: Option<&Value>) -> Vec<InlineToolUpdate> {
    let Some(updates) = settings
        .and_then(|s| s.get("tool_updates"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut blocks = Vec::new();
    for entry in updates {
        let after_step_id = entry
            .get("after_step_id")
            .or_else(|| entry.get("afterStepId"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_string);
        let kind = entry
            .get("type")
            .or_else(|| entry.get("op"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        match kind {
            "tool_addition" | "add" => {
                if let Some(tool) = entry.get("tool").filter(|t| t.is_object())
                    && let Ok(parsed) = serde_json::from_str::<Value>(&tool_spec_with(tool, None))
                {
                    blocks.push(InlineToolUpdate {
                        after_step_id,
                        block: json!({ "type": "tool_addition", "tool": parsed }),
                    });
                }
            }
            "tool_removal" | "remove" => {
                if let Some(name) = entry
                    .get("tool_name")
                    .or_else(|| entry.get("name"))
                    .and_then(Value::as_str)
                    .filter(|n| !n.is_empty())
                {
                    blocks.push(InlineToolUpdate {
                        after_step_id,
                        block: json!({ "type": "tool_removal", "tool_name": name }),
                    });
                }
            }
            _ => {}
        }
    }
    blocks
}

/// Deferred placeholder tool declared on request #1 when inline tools are enabled so subsequent
/// `tool_addition`/`tool_removal` updates never invalidate the prompt cache prefix. It never carries
/// `cache_control`: Anthropic answers HTTP 400 when a `defer_loading: true` tool does.
pub(super) fn deferred_tool_placeholder_spec() -> String {
    format!(
        r#"{{"name":{},"input_schema":{{"type":"object","properties":{{}}}},"description":"Placeholder enabling deferred inline tool loading without prefix cache invalidation.","defer_loading":true}}"#,
        json!(replay::DEFERRED_TOOL_PLACEHOLDER_NAME)
    )
}

/// Whether a request tool is declared with `defer_loading` (or `deferLoading`) `true`.
pub(super) fn is_deferred_tool(tool: &Value) -> bool {
    tool.get("defer_loading")
        .or_else(|| tool.get("deferLoading"))
        .and_then(Value::as_bool)
        == Some(true)
}

/// A request's tools entry, written as text. `cache` puts the default ephemeral breakpoint after
/// the tool, so the provider caches every tool before and including it.
#[cfg(test)]
pub(super) fn tool_spec(tool: &Value, cache: bool) -> String {
    tool_spec_with(tool, cache.then_some(r#"{"type":"ephemeral"}"#))
}

/// A request's tools entry, written as text, preserving raw `input_schema` key order and attaching
/// optional `defer_loading` and `cache_control`. A deferred tool never carries `cache_control`, which
/// Anthropic refuses with HTTP 400.
pub(super) fn tool_spec_with(tool: &Value, cache_control_json: Option<&str>) -> String {
    let name = tool.get("name").and_then(Value::as_str).unwrap_or_default();
    let description = crate::tool_description(tool);
    let schema = tool
        .get("inputSchema")
        .or_else(|| tool.get("input_schema"))
        .and_then(Value::as_str)
        .and_then(json_text::write)
        .filter(|schema| schema.starts_with('{'))
        .unwrap_or_else(|| "{\"type\":\"object\",\"properties\":{}}".to_string());
    let mut text = format!("{{\"name\":{},\"input_schema\":{schema}", json!(name));
    if !description.is_empty() {
        text.push_str(&format!(",\"description\":{}", json!(description)));
    }
    let deferred = is_deferred_tool(tool);
    if deferred {
        text.push_str(",\"defer_loading\":true");
    }
    if !deferred && let Some(cache_control) = cache_control_json {
        text.push_str(",\"cache_control\":");
        text.push_str(cache_control);
    }
    text.push('}');
    text
}

/// Encode a `Part` carrying media as an Anthropic `image` or `document` block: an inline `image`, or a
/// `blob` of an image or a PDF held as a base64 data URI or an `https://` URL. `None` for any other part.
fn media_block(part: &Value) -> Option<Value> {
    if let Some(image) = part.get("image").filter(|v| v.is_object()) {
        let media_type = image
            .get("mediaType")
            .or_else(|| image.get("media_type"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let data = image
            .get("data")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if is_image_media_type(media_type) && !data.is_empty() {
            return Some(json!({
                "type": "image",
                "source": { "type": "base64", "media_type": media_type, "data": data }
            }));
        }
    }
    let blob = part.get("blob").filter(|v| v.is_object())?;
    let field = |key: &str| {
        blob.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
    };
    let explicit = field("mediaType").or_else(|| field("media_type"));
    let uri = field("uri")?;
    let inline = base64_data_uri(uri).filter(|(_, data)| base64_decode(data).is_some());
    if inline.is_none() && !is_safe_https_url(uri) {
        return None;
    }
    let media_type = explicit.or_else(|| inline.as_ref().map(|(mime, _)| *mime))?;
    let pdf = media_type.eq_ignore_ascii_case("application/pdf");
    if !pdf && !is_image_media_type(media_type) {
        return None;
    }
    let source = match inline {
        Some((_, data)) => {
            let media_type = if pdf { "application/pdf" } else { media_type };
            json!({ "type": "base64", "media_type": media_type, "data": data })
        }
        None => json!({ "type": "url", "url": uri }),
    };
    let mut block = json!({ "type": if pdf { "document" } else { "image" }, "source": source });
    if pdf && let Some(title) = field("name") {
        block["title"] = json!(crate::untrusted::unfenced(&part["source"], title));
    }
    Some(block)
}

/// Encode a `STEP_KIND_TOOL` step into an Anthropic `tool_result` block.
///
/// Anthropic & Bedrock reject media blocks inside `is_error: true` tool results even when
/// `tool_result_media: true`, so error-result images and documents (and all of them when
/// `tool_result_media: false`) are split out into `hoisted_images` to follow the batch of
/// `tool_result` blocks in the same `user` message.
fn tool_result_block(
    step: &Value,
    allow_tool_result_media: bool,
    hoisted_images: &mut Vec<Value>,
) -> Value {
    let id = step
        .get("toolCallId")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let is_error = {
        let status = step
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or_default();
        (!status.is_empty() && status != "TASK_STATE_SUCCEEDED")
            || step
                .get("isError")
                .or_else(|| step.get("is_error"))
                .and_then(Value::as_bool)
                == Some(true)
    };
    let mut texts: Vec<String> = Vec::new();
    let mut media: Vec<Value> = Vec::new();
    for part in step
        .get("parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if part.get("text").and_then(Value::as_str).is_some() {
            texts.push(crate::untrusted::text(part).into_owned());
        } else if let Some(found) = media_block(part) {
            media.push(found);
        }
    }
    let joined_text = texts.join("\n");
    let mut block = json!({ "type": "tool_result", "tool_use_id": id });
    if is_error {
        block["is_error"] = json!(true);
    }
    if media.is_empty() {
        block["content"] = json!(joined_text);
    } else if !is_error && allow_tool_result_media {
        let mut content = Vec::new();
        if !joined_text.is_empty() {
            content.push(json!({ "type": "text", "text": joined_text }));
        }
        content.extend(media);
        block["content"] = Value::Array(content);
    } else {
        // Split media out of error tool results (or when tool_result_media is disabled) into
        // trailing blocks in the same user message right after the tool_result batch, each run of
        // one block type under its own label.
        let origin = if is_error { "failed tool call" } else { "call" };
        let label = |kind: &str| format!("[{kind} from {origin} {id}]");
        let kind_of = |block: &Value| {
            if block["type"] == "document" {
                "document"
            } else {
                "image"
            }
        };
        block["content"] = json!(if joined_text.is_empty() {
            label(kind_of(&media[0]))
        } else {
            joined_text
        });
        let mut labelled = "";
        for found in media {
            let kind = kind_of(&found);
            if kind != labelled {
                hoisted_images.push(json!({ "type": "text", "text": label(kind) }));
                labelled = kind;
            }
            hoisted_images.push(found);
        }
    }
    block
}

/// A user turn's blocks. Text alone stays one block of [text_parts]. With media or a file reference,
/// the blocks follow the parts' order, the text between them joined as [text_parts] joins it.
fn user_blocks(step: &Value) -> Vec<Value> {
    fn flush(blocks: &mut Vec<Value>, run: &mut Vec<Cow<'_, str>>) {
        let text = std::mem::take(run).join("\n");
        if !text.is_empty() {
            blocks.push(json!({ "type": "text", "text": text }));
        }
    }
    let mut blocks = Vec::new();
    let mut run = Vec::new();
    for part in step
        .get("parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(text) = part_text(part) {
            run.push(text);
        } else if let Some(block) = media_block(part).or_else(|| file_ref_block(part)) {
            flush(&mut blocks, &mut run);
            blocks.push(block);
        }
    }
    if blocks.is_empty() {
        return text_blocks(&text_parts(step));
    }
    flush(&mut blocks, &mut run);
    blocks
}

/// A `fileRef` part as a text block naming the file, inside the fence when its source is untrusted.
fn file_ref_block(part: &Value) -> Option<Value> {
    let file_ref = part
        .get("fileRef")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty())?;
    let named = json!({ "text": format!("[file: {file_ref}]"), "source": part["source"] });
    Some(json!({ "type": "text", "text": crate::untrusted::text(&named) }))
}

pub(super) struct StepEncodeOpts<'a> {
    pub realm: &'a str,
    pub current_epoch: u64,
    /// The request asks for thinking, manual or adaptive.
    pub thinking_active: bool,
    /// The step's thinking was signed in a mode this request left, or its model takes none: only its checkpoints replay.
    pub drop_thinking: bool,
    pub after_last_user: bool,
    pub keep_opaque: bool,
    pub allow_tool_result_media: bool,
}

/// One step as one Anthropic message, or None for a step kind this wire doesn't carry.
pub(super) fn step_message(
    steps: &[Value],
    step_index: usize,
    step: &Value,
    opts: &StepEncodeOpts<'_>,
    hoisted_images: &mut Vec<Value>,
) -> Option<(Value, bool)> {
    let kind = step_kind(step);
    let mut replayed_thinking = false;
    let content = match kind {
        "USER" | "NOTE" | "MESSAGE" => user_blocks(step),
        "TOOL" if replay::answers_cut_call(steps, step_index) => return None,
        "TOOL" => vec![tool_result_block(
            step,
            opts.allow_tool_result_media,
            hoisted_images,
        )],
        "AGENT" => {
            let (kept_calls, _) = replay::filter_step_tool_calls(steps, step_index, step);
            let is_active_tool_round = opts.after_last_user && !kept_calls.is_empty();
            let mut content = reasoning_blocks(step, opts, is_active_tool_round);
            replayed_thinking = content.iter().any(|b| {
                matches!(
                    b.get("type").and_then(Value::as_str),
                    Some("thinking" | "redacted_thinking")
                )
            });
            // Anthropic answers HTTP 400 to a whitespace-only text block.
            let text = text_parts(step);
            if !text.trim().is_empty() {
                content.push(json!({ "type": "text", "text": text }));
            }
            content.extend(tool_use_blocks(&kept_calls));
            if content.is_empty() {
                return None;
            }
            content
        }
        _ => return None,
    };
    Some((
        json!({ "role": if kind == "AGENT" { "assistant" } else { "user" }, "content": content }),
        replayed_thinking,
    ))
}

/// Replay this realm's thinking, redacted thinking and server compaction checkpoints.
///
/// Turns with `prefix_epoch < current_epoch` have their thinking blocks stripped, sparing only an
/// unmutated active tool-round turn while the request asks for thinking, manual or adaptive.
fn reasoning_blocks(
    step: &Value,
    opts: &StepEncodeOpts<'_>,
    is_active_tool_round: bool,
) -> Vec<Value> {
    let step_epoch = replay::step_prefix_epoch(step);
    let compacted = replay::step_is_compacted(step);
    let mut blocks = Vec::new();
    for part in step
        .get("parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(reasoning) = part.get("reasoning") else {
            continue;
        };
        if reasoning.get("realm").and_then(Value::as_str) != Some(opts.realm) {
            continue;
        }
        let Some(opaque) = replayed(
            reasoning
                .get("opaque")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        ) else {
            continue;
        };
        // Checkpoints survive prefix changes, but a malformed checkpoint is never redacted data.
        if let Some(block) = replay_compaction_block(&opaque) {
            blocks.push(block);
            continue;
        }
        if opaque.starts_with(COMPACTION_OPAQUE_STR) {
            continue;
        }
        if !opts.keep_opaque || opts.drop_thinking {
            continue;
        }
        let block_epoch = replay::reasoning_prefix_epoch(reasoning, step_epoch);
        if block_epoch < opts.current_epoch
            && !(opts.thinking_active && is_active_tool_round && !compacted)
        {
            continue;
        }
        if let Some(sig) = opaque.strip_prefix(OMITTED_THINKING_OPAQUE_STR) {
            if !sig.is_empty() {
                blocks.push(json!({ "type": "thinking", "thinking": "", "signature": sig }));
            }
            continue;
        }
        if let Some(data) = opaque.strip_prefix(REDACTED_THINKING_OPAQUE_STR) {
            if !data.is_empty() {
                blocks.push(json!({ "type": "redacted_thinking", "data": data }));
            }
            continue;
        }
        let text = reasoning
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if text.is_empty() {
            // A redacted thinking block carries its encrypted data instead of text.
            if !opaque.is_empty() {
                blocks.push(json!({ "type": "redacted_thinking", "data": opaque }));
            }
            continue;
        }
        let mut block = json!({ "type": "thinking", "thinking": text });
        if !opaque.is_empty() {
            block["signature"] = json!(opaque);
        }
        blocks.push(block);
    }
    blocks
}

/// The string a reasoning part's opaque holds: its JSON form, standard base64, decoded back to bytes and
/// read as UTF-8. None when it isn't base64 or the bytes aren't UTF-8.
pub(crate) fn replayed(encoded: &str) -> Option<String> {
    String::from_utf8(base64_decode(encoded)?).ok()
}

/// Standard base64, padded or not, decoded to bytes; None on any byte outside the alphabet.
pub(super) fn base64_decode(text: &str) -> Option<Vec<u8>> {
    use base64::Engine;
    use base64::engine::general_purpose::GeneralPurpose;
    use base64::engine::{DecodePaddingMode, GeneralPurposeConfig};

    const ENGINE: GeneralPurpose = GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );
    ENGINE.decode(text).ok()
}

/// The tool_use blocks of an assistant turn, each call's arguments parsed into input, an empty object when
/// it streamed none or isn't a JSON object.
fn tool_use_blocks(calls: &[&Value]) -> Vec<Value> {
    let mut blocks = Vec::new();
    for call in calls {
        let input = call
            .get("arguments")
            .and_then(Value::as_str)
            .and_then(|arguments| serde_json::from_str::<Value>(arguments).ok())
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": call.get("id").and_then(Value::as_str).unwrap_or_default(),
            "name": call.get("name").and_then(Value::as_str).unwrap_or_default(),
            "input": input,
        }));
    }
    blocks
}

/// One text block, for the user turns that carry no tool result.
fn text_blocks(text: &str) -> Vec<Value> {
    vec![json!({ "type": "text", "text": text })]
}

/// Put message after the messages so far, joining its blocks into the previous message's when both have
/// the same role: Anthropic requires the roles to alternate. A `tool_result` joins the ones already
/// there, ahead of any other block, such as a steering text that came between two results: Anthropic
/// requires every `tool_result` to come first.
pub(super) fn push_merged(messages: &mut Vec<Value>, message: Value) {
    let same = messages
        .last()
        .and_then(|last| last.get("role"))
        .and_then(Value::as_str)
        == message.get("role").and_then(Value::as_str);
    if same {
        let incoming = message
            .get("content")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if let Some(last) = messages
            .last_mut()
            .and_then(|last| last.get_mut("content"))
            .and_then(Value::as_array_mut)
        {
            let is_result = |block: &Value| block["type"] == "tool_result";
            let at = if incoming.iter().all(is_result) {
                last.iter().take_while(|block| is_result(block)).count()
            } else {
                last.len()
            };
            last.splice(at..at, incoming);
            return;
        }
    }
    messages.push(message);
}

/// Put the prompt-cache breakpoint on a block according to `retention`. Returns `true` when placed.
pub(super) fn mark_cache_with(block: &mut Value, retention: CacheRetention) -> bool {
    let Some(cache_control) = retention.cache_control_value() else {
        return false;
    };
    block["cache_control"] = cache_control;
    true
}

/// Put the prompt-cache breakpoint on the last cacheable block across `messages`: never a thinking
/// block, whose signature the cache would have to keep, and never a turn-local note. Walks backward
/// across messages so a thinking-only tail message still places the breakpoint on the preceding
/// cacheable block.
#[cfg(test)]
pub(super) fn mark_last_cacheable_message(messages: &mut [Value]) {
    mark_last_cacheable_message_with(messages, CacheRetention::Short);
}

#[cfg(test)]
pub(super) fn mark_last_cacheable_message_with(
    messages: &mut [Value],
    retention: CacheRetention,
) -> bool {
    if retention == CacheRetention::None {
        return false;
    }
    let Some((message, block)) = last_cacheable_block(messages) else {
        return false;
    };
    mark_cache_with(&mut messages[message]["content"][block], retention)
}

/// How many blocks back from a breakpoint the provider looks for an earlier cache hit.
pub(super) const ANTHROPIC_CACHE_LOOKBACK_BLOCKS: usize = 20;

/// The conversation's two breakpoints, at most: the last cacheable block of a strictly earlier
/// message (the penultimate), which keeps the pre-burst session prefix anchored, and the tail. The
/// tail is the last cacheable block across `messages` unless it sits at or past
/// `ANTHROPIC_CACHE_LOOKBACK_BLOCKS` in its message (a burst of tool results, say); then it moves to
/// the last cacheable block within that window, so the penultimate stays inside the provider's
/// lookback. With no earlier message, a burst tail keeps its own breakpoint and adds one within the
/// window. Returns `true` when the tail breakpoint is placed.
pub(super) fn mark_conversation_breakpoints_with(
    messages: &mut [Value],
    retention: CacheRetention,
) -> bool {
    if retention == CacheRetention::None {
        return false;
    }
    let Some((tail, tail_block)) = last_cacheable_block(messages) else {
        return false;
    };
    let windowed = (tail_block >= ANTHROPIC_CACHE_LOOKBACK_BLOCKS)
        .then(|| {
            messages[tail]
                .get("content")
                .and_then(Value::as_array)
                .and_then(|blocks| {
                    blocks[..ANTHROPIC_CACHE_LOOKBACK_BLOCKS]
                        .iter()
                        .rposition(is_cacheable_block)
                })
        })
        .flatten();
    if let Some((earlier, earlier_block)) = last_cacheable_block(&messages[..tail]) {
        mark_cache_with(&mut messages[earlier]["content"][earlier_block], retention);
        let block = windowed.unwrap_or(tail_block);
        return mark_cache_with(&mut messages[tail]["content"][block], retention);
    }
    if !mark_cache_with(&mut messages[tail]["content"][tail_block], retention) {
        return false;
    }
    if let Some(block) = windowed.filter(|block| *block != tail_block) {
        mark_cache_with(&mut messages[tail]["content"][block], retention);
    }
    true
}

/// The `(message, block)` index of the last block across `messages` that may carry a breakpoint,
/// as `is_cacheable_block` has it.
fn last_cacheable_block(messages: &[Value]) -> Option<(usize, usize)> {
    messages.iter().enumerate().rev().find_map(|(at, message)| {
        let blocks = message.get("content").and_then(Value::as_array)?;
        blocks
            .iter()
            .rposition(is_cacheable_block)
            .map(|block| (at, block))
    })
}

/// Breakpoints must not modify preserved thinking, compaction checkpoints or empty text blocks.
fn is_cacheable_block(block: &Value) -> bool {
    match block
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
    {
        "thinking" | "redacted_thinking" | "compaction" => false,
        "text" => !block
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|text| text.trim().is_empty()),
        _ => true,
    }
}
