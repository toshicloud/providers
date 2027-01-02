use std::borrow::Cow;

use crate::common::json_as_i64;
use crate::media_uri::is_image_media_type;
use crate::types;
use serde_json::{Value, json};

use crate::common::{
    decode_error, error_text, malformed, now_epoch_secs, retry_after_ms, status_class,
};
use crate::replay;
use crate::untrusted;

/// Classify a failed HTTP response by its status, the provider's error object, and the
/// `Retry-After` header when the provider sent one.
pub fn classify(status: u32, headers: &[types::Header], body: &[u8]) -> types::ModelFailure {
    classify_text_at(
        status,
        headers,
        &String::from_utf8_lossy(body),
        now_epoch_secs(),
    )
}

/// [`classify`] over an [`HttpResponse`](types::HttpResponse).
pub fn classify_response(response: &types::HttpResponse) -> types::ModelFailure {
    crate::common::classify_response_with(response, classify)
}

/// The answer a non-chat body decodes to: its vectors and usage, or the `MALFORMED_RESPONSE` failure a
/// body that isn't that shape makes.
pub(super) fn embed_response(bytes: &[u8]) -> types::DecodeResponse {
    match embeddings(bytes) {
        Ok((vectors, usage)) => {
            let output = types::ModelCallResponse {
                output: Some(types::ModelOutput::Embed(types::EmbedOutput { vectors })),
                usage,
                ..Default::default()
            };
            types::DecodeResponse {
                output: Some(output),
                ..Default::default()
            }
        }
        Err(message) => decode_error(&malformed(message)),
    }
}

/// An OpenAI embeddings answer's vectors, in `index` order, and its usage, mapped as a chat stream's is
/// (`prompt_tokens`, and zero completion tokens; the body's `total_tokens` has no field of its own).
///
/// A body that names no index on any item keeps its items' place in `data`; an item that names one where
/// another doesn't keeps it too. A body that isn't the shape is `Err` with what is wrong, which the caller
/// answers `MALFORMED_RESPONSE` (`retryable`): not JSON, no `data` array, an `embedding` that isn't an
/// array of numbers, a number beyond an `f32`'s range, or an index out of range or repeated.
fn embeddings(bytes: &[u8]) -> Result<(Vec<types::Vector>, Option<types::Usage>), String> {
    let object: Value =
        serde_json::from_slice(bytes).map_err(|_| "the response body isn't JSON".to_string())?;
    let data = object
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "the embeddings response carries no 'data' array".to_string())?;
    let mut entries = Vec::with_capacity(data.len());
    for item in data {
        let embedding = item
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or_else(|| "an embeddings response's 'embedding' isn't an array".to_string())?;
        let mut values = Vec::with_capacity(embedding.len());
        for value in embedding {
            let number = value.as_f64().ok_or_else(|| {
                "an embeddings 'embedding' holds a value that isn't a number".to_string()
            })?;
            // A vector value is an f32: a number beyond its range would become infinite, so it is refused.
            let narrowed = number as f32;
            if !narrowed.is_finite() {
                return Err(format!(
                    "an embeddings 'embedding' holds {number}, beyond the range a vector value holds"
                ));
            }
            values.push(narrowed);
        }
        entries.push((
            item.get("index").and_then(Value::as_i64),
            types::Vector { values },
        ));
    }
    let indexed: Option<Vec<i64>> = entries.iter().map(|(index, _)| *index).collect();
    let vectors = match indexed {
        Some(indices) => {
            let count = indices.len();
            let mut ordered: Vec<Option<types::Vector>> = (0..count).map(|_| None).collect();
            for (index, (_, vector)) in indices.into_iter().zip(entries) {
                let slot = usize::try_from(index)
                    .ok()
                    .filter(|slot| *slot < count)
                    .ok_or_else(|| {
                        format!("an embeddings index {index} is outside the {count} vectors the answer holds")
                    })?;
                if ordered[slot].is_some() {
                    return Err(format!("two embeddings carry index {index}"));
                }
                ordered[slot] = Some(vector);
            }
            ordered.into_iter().flatten().collect()
        }
        None => entries.into_iter().map(|(_, vector)| vector).collect(),
    };
    Ok((vectors, usage_from(&object)))
}

fn classify_text_at(
    status: u32,
    headers: &[types::Header],
    text: &str,
    now_secs: i64,
) -> types::ModelFailure {
    let parsed: Option<Value> = serde_json::from_str(text).ok();
    let error = parsed.as_ref().and_then(|value| value.get("error"));
    let json_message = error.and_then(|error| {
        error
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| error.as_str())
    });
    let (classify_message, message) = error_text(json_message, status, headers, text, 200);
    let provider_code = error
        .and_then(|error| error.get("code").or_else(|| error.get("type")))
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| value.to_string())
        })
        .unwrap_or_default();
    let (class, kind) = class_for(status, &classify_message);
    types::ModelFailure {
        class: class.to_string(),
        provider_code,
        message,
        retry_after_ms: retry_after_ms(headers, now_secs).unwrap_or(0),
        kind,
        ..Default::default()
    }
}

fn class_for(status: u32, message: &str) -> (&'static str, types::ErrorKind) {
    if status == 400 && message.to_lowercase().contains("context") {
        ("overflow", types::ErrorKind::ContextTooLong)
    } else if status == 503 {
        ("overloaded", types::ErrorKind::ServerError)
    } else {
        status_class(status)
    }
}

pub(super) fn usage_from(object: &Value) -> Option<types::Usage> {
    let usage = object.get("usage")?;
    if usage.is_null() {
        return None;
    }
    let number = |value: Option<&Value>| match value {
        Some(Value::Number(number)) => number.as_i64().unwrap_or(0),
        Some(Value::String(text)) => text.parse().unwrap_or(0),
        _ => 0,
    };
    Some(types::Usage {
        prompt_tokens: number(usage.get("prompt_tokens")),
        completion_tokens: number(usage.get("completion_tokens")),
        cached_tokens: usage
            .get("prompt_tokens_details")
            .and_then(|details| details.get("cached_tokens"))
            .map(|value| number(Some(value)))
            .or_else(|| {
                usage
                    .get("prompt_cache_hit_tokens")
                    .map(|value| number(Some(value)))
            })
            .unwrap_or(0),
        reasoning_tokens: usage
            .get("completion_tokens_details")
            .and_then(|details| details.get("reasoning_tokens"))
            .map(|value| number(Some(value)))
            .unwrap_or(0),
        ..Default::default()
    })
}

pub(crate) fn model_id(model_ref: &str) -> &str {
    let model = model_ref
        .split_once('/')
        .map(|(_, model)| model)
        .unwrap_or(model_ref);
    model
        .split_once('#')
        .map(|(model, _)| model)
        .unwrap_or(model)
}

pub(super) fn endpoint(base_url: &str) -> String {
    if base_url.ends_with("/chat/completions") {
        base_url.to_string()
    } else {
        format!("{base_url}/chat/completions")
    }
}

/// The embeddings endpoint, joined as [`endpoint`] joins the chat one: a base that already names it is
/// taken as it is, and any other gets `/embeddings` after it.
pub(super) fn embeddings_endpoint(base_url: &str) -> String {
    if base_url.ends_with("/embeddings") {
        base_url.to_string()
    } else {
        format!("{base_url}/embeddings")
    }
}

pub(crate) fn int(value: &Value) -> Option<i64> {
    json_as_i64(value).or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
}

pub(crate) fn is_volatile(block: &Value) -> bool {
    matches!(
        block.get("cache").and_then(Value::as_str),
        Some("CACHE_CLASS_VOLATILE") | Some("VOLATILE")
    )
}

pub(crate) fn block_content(block: &Value) -> &str {
    block.get("content").and_then(Value::as_str).unwrap_or("")
}

pub(crate) fn step_kind(step: &Value) -> &str {
    let kind = step.get("kind").and_then(Value::as_str).unwrap_or("");
    kind.strip_prefix("STEP_KIND_").unwrap_or(kind)
}

/// The most bytes of one diff part's unified diff a model reads; a longer diff is cut at its last line break
/// within the cap and ends with a marker naming the bytes left out.
pub(crate) const MAX_DIFF_PART_BYTES: usize = 3 * 1024;

/// A diff part's unified diff as a model reads it: whole up to [`MAX_DIFF_PART_BYTES`], and past it cut at the
/// last line break within the cap (or at the cap's last char boundary when there is none), then marked.
pub(crate) fn format_diff_part(diff: &str) -> String {
    if diff.len() <= MAX_DIFF_PART_BYTES {
        return diff.to_string();
    }
    let limit = diff.floor_char_boundary(MAX_DIFF_PART_BYTES);
    let cut = match diff[..limit].rfind('\n') {
        Some(index) if index > 0 => index,
        _ => limit,
    };
    format!(
        "{}\n... [diff truncated: {} bytes omitted]",
        &diff[..cut],
        diff.len() - cut
    )
}

/// A unified diff's one-line summary: the added and removed line counts (the `+++ `/`--- ` file headers
/// never count) and the file it touches, when a header names one. A deleted file's `+++ /dev/null` falls
/// back to its `--- ` header; an `a/` or `b/` prefix and any trailing tabbed timestamp are stripped.
pub(crate) fn summarize_diff_part(diff: &str) -> String {
    let (mut added, mut removed) = (0usize, 0usize);
    let (mut path, mut fallback_path) = (None::<String>, None::<String>);
    let header_path = |line: &str, prefix: &str| -> String {
        let raw = line
            .strip_prefix(prefix)
            .unwrap_or(line)
            .split('\t')
            .next()
            .unwrap_or("");
        raw.strip_prefix("a/")
            .or_else(|| raw.strip_prefix("b/"))
            .unwrap_or(raw)
            .to_string()
    };
    for line in diff.lines() {
        if line.strip_prefix("+++ ").is_some() {
            let candidate = header_path(line, "+++ ");
            if candidate != "/dev/null" && path.is_none() {
                path = Some(candidate);
            }
        } else if line.starts_with("--- ") {
            let candidate = header_path(line, "--- ");
            if candidate != "/dev/null" && fallback_path.is_none() {
                fallback_path = Some(candidate);
            }
        } else if line.starts_with('+') {
            added += 1;
        } else if line.starts_with('-') {
            removed += 1;
        }
    }
    match path.or(fallback_path) {
        Some(path) => format!("diff summary: +{added}/-{removed} lines in {path}"),
        None => format!("diff summary: +{added}/-{removed} lines"),
    }
}

/// Whether a tool step failed, as the Anthropic wire reads it: a `status` past `TASK_STATE_SUCCEEDED`, or an
/// `isError`/`is_error` flag (a [`Step`](types::Step) carries no error field of its own; `status` is the signal).
fn tool_step_is_error(step: &Value) -> bool {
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
        || step.get("error").is_some_and(|error| !error.is_null())
}

/// Whether a step's diff parts read as one-line summaries instead of their bounded diffs: a successful
/// `TOOL` step that already carries a non-empty text summary, so the diff adds nothing the text did not say.
fn concise_diff(step: &Value, parts: &[Value]) -> bool {
    step_kind(step) == "TOOL"
        && !tool_step_is_error(step)
        && parts.iter().any(|part| {
            part.get("text")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.trim().is_empty())
        })
}

/// One part's text as a model reads it: a text part's text, an untrusted one inside its fence, a non-empty
/// diff part's diff capped by [`format_diff_part`] (or, when `concise`, [`summarize_diff_part`]), or a
/// structured non-media part (`fileRef`, `mention`, `data`) fenced the same way. `None` for any other part.
fn part_text_with(part: &Value, concise: bool) -> Option<Cow<'_, str>> {
    if part.get("text").is_some_and(Value::is_string) {
        return Some(untrusted::text(part));
    }
    if let Some(diff) = part
        .get("diff")
        .and_then(Value::as_str)
        .filter(|diff| !diff.is_empty())
    {
        let formatted = if concise {
            summarize_diff_part(diff)
        } else {
            format_diff_part(diff)
        };
        let source = &part["source"];
        return Some(Cow::Owned(if source["untrusted"].as_bool() == Some(true) {
            untrusted::fenced(source["uri"].as_str().unwrap_or_default(), &formatted)
        } else {
            formatted
        }));
    }
    let body = crate::request::non_media_text_body(part)?;
    Some(Cow::Owned(
        untrusted::said(&part["source"], &body).into_owned(),
    ))
}

/// One part's text as a model reads it, its diff part whole up to [`MAX_DIFF_PART_BYTES`]. `None` for any
/// other part.
pub(crate) fn part_text(part: &Value) -> Option<Cow<'_, str>> {
    part_text_with(part, false)
}

/// A step's text and diff parts, one per line, an untrusted part's inside its fence, each diff part whole
/// up to [`MAX_DIFF_PART_BYTES`].
pub(crate) fn text_parts(step: &Value) -> String {
    join_parts(step, false)
}

/// A tool step's text for the chat wire: its diff parts collapse to [`summarize_diff_part`] when it is a
/// successful tool result that already carries a text summary ([`concise_diff`]), and keep the bounded diff
/// otherwise. The other wires share [`text_parts`] and keep the bounded diff.
fn tool_result_text(step: &Value) -> String {
    join_parts(step, true)
}

fn join_parts(step: &Value, concise_tool_diffs: bool) -> String {
    let Some(parts) = step.get("parts").and_then(Value::as_array) else {
        return String::new();
    };
    let concise = concise_tool_diffs && concise_diff(step, parts);
    parts
        .iter()
        .filter_map(|part| part_text_with(part, concise))
        .collect::<Vec<_>>()
        .join("\n")
}

/// An image part (`{"image": {"mediaType", "data"}}`) as an OpenAI `image_url` content part holding a base64
/// data URL. `None` for any other part, or an image without an `image/*` media type or data.
pub(crate) fn image_url_part(part: &Value) -> Option<Value> {
    let media_type = part
        .pointer("/image/mediaType")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|media_type| is_image_media_type(media_type))?;
    let data = part
        .pointer("/image/data")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    Some(
        json!({"type": "image_url", "image_url": {"url": format!("data:{media_type};base64,{data}")}}),
    )
}

/// A tool-result step's images as `image_url` content parts, in order. A `tool` message takes only text, so
/// the encoder lifts them into a `user` message after the tool block.
pub(crate) fn tool_image_parts(step: &Value) -> Vec<Value> {
    step.get("parts")
        .and_then(Value::as_array)
        .map(|parts| parts.iter().filter_map(image_url_part).collect())
        .unwrap_or_default()
}

/// A user step's content: its text as one string, as ever, when it holds no image; otherwise its text, diff and
/// image parts in their order as content parts, empty texts left out.
fn user_content(step: &Value) -> Value {
    let parts = step
        .get("parts")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    if !parts.iter().any(|part| image_url_part(part).is_some()) {
        return json!(text_parts(step));
    }
    let content: Vec<Value> = parts
        .iter()
        .filter_map(|part| {
            image_url_part(part).or_else(|| {
                part_text(part)
                    .filter(|text| !text.is_empty())
                    .map(|text| json!({"type": "text", "text": text}))
            })
        })
        .collect();
    json!(content)
}

fn reasoning_parts(step: &Value, realm: &str) -> String {
    step.get("parts")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| {
                    let reasoning = part.get("reasoning")?;
                    if reasoning.get("realm").and_then(Value::as_str) == Some(realm) {
                        reasoning.get("text").and_then(Value::as_str)
                    } else {
                        None
                    }
                })
                .collect::<String>()
        })
        .unwrap_or_default()
}

pub(super) fn tool_calls(calls: &[&Value]) -> Vec<Value> {
    calls
        .iter()
        .map(|call| {
            // A past call's arguments go back as the step holds them, token for token:
            // the text is never parsed and written again.
            let arguments = call
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .unwrap_or("{}");
            json!({
                "id": call.get("id").and_then(Value::as_str).unwrap_or(""),
                "type": "function",
                "function": {
                    "name": call.get("name").and_then(Value::as_str).unwrap_or(""),
                    "arguments": arguments,
                },
            })
        })
        .collect()
}

pub(super) fn step_message(
    steps: &[Value],
    step_index: usize,
    step: &Value,
    realm: &str,
    reasoning_field: &str,
) -> Option<Value> {
    match step_kind(step) {
        "USER" | "NOTE" | "MESSAGE" => Some(json!({"role": "user", "content": user_content(step)})),
        "TOOL" if replay::answers_cut_call(steps, step_index) => None,
        "TOOL" => Some(json!({
            "role": "tool",
            "tool_call_id": step.get("toolCallId").and_then(Value::as_str).unwrap_or(""),
            "content": tool_result_text(step),
        })),
        "AGENT" => {
            let text = text_parts(step);
            let reasoning = reasoning_parts(step, realm);
            let (kept_calls, _) = replay::filter_step_tool_calls(steps, step_index, step);
            let calls = tool_calls(&kept_calls);
            let mut message = json!({"role": "assistant", "content": text});
            if !reasoning.is_empty() {
                message[reasoning_field] = json!(reasoning);
            }
            if !calls.is_empty() {
                message["tool_calls"] = json!(calls);
            }
            Some(message)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai_chat::encode;
    use crate::test_support::{body_of, request};

    const DIFF: &str = "--- a/foo.rs\n+++ b/foo.rs\n@@ -1,2 +1,2 @@\n-old\n+new\n+newer\n";
    const REALM: &str = "openai-chat@https://api.deepseek.com";

    #[test]
    fn summarize_counts_lines_and_names_the_file() {
        assert_eq!(
            summarize_diff_part(DIFF),
            "diff summary: +2/-1 lines in foo.rs"
        );
        assert_eq!(
            summarize_diff_part("+a\n-b\n+c"),
            "diff summary: +2/-1 lines"
        );
        assert_eq!(summarize_diff_part(""), "diff summary: +0/-0 lines");
        let stamped = "--- a/foo.rs\t2026-01-01 00:00\n+++ b/foo.rs\t2026-01-02 00:00\n+x\n";
        assert_eq!(
            summarize_diff_part(stamped),
            "diff summary: +1/-0 lines in foo.rs"
        );
    }

    #[test]
    fn summarize_names_a_deleted_file_from_its_old_header() {
        let deleted = "--- a/old.rs\n+++ /dev/null\n@@ -1 +0 @@\n-gone\n";
        assert_eq!(
            summarize_diff_part(deleted),
            "diff summary: +0/-1 lines in old.rs"
        );
    }

    fn tool_step(parts: Value, extra: Value) -> Value {
        let mut step = json!({"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": parts});
        step.as_object_mut()
            .expect("a step object")
            .extend(extra.as_object().expect("extra").clone());
        step
    }

    #[test]
    fn a_tool_result_with_a_text_summary_collapses_its_diff() {
        let big = format!(
            "--- a/foo.rs\n+++ b/foo.rs\n@@ -1 +1 @@\n{}\n-removed\n",
            "+added line\n".repeat(220)
        );
        assert!(
            big.len() > 2500,
            "the fixture is a multi-KiB diff: {}",
            big.len()
        );
        let step = tool_step(json!([{"text": "edited foo.rs"}, {"diff": big}]), json!({}));
        assert_eq!(
            tool_result_text(&step),
            "edited foo.rs\ndiff summary: +220/-1 lines in foo.rs"
        );
    }

    #[test]
    fn a_failed_tool_result_keeps_its_bounded_diff() {
        for extra in [
            json!({"status": "TASK_STATE_FAILED"}),
            json!({"isError": true}),
        ] {
            let step = tool_step(json!([{"text": "failed"}, {"diff": DIFF}]), extra);
            assert_eq!(tool_result_text(&step), format!("failed\n{DIFF}"));
        }
    }

    #[test]
    fn a_diff_only_tool_result_and_a_user_step_keep_their_bounded_diff() {
        let only = tool_step(json!([{"diff": DIFF}]), json!({}));
        assert_eq!(tool_result_text(&only), DIFF);
        let user =
            json!({"kind": "STEP_KIND_USER", "parts": [{"text": "apply this"}, {"diff": DIFF}]});
        assert_eq!(text_parts(&user), format!("apply this\n{DIFF}"));
    }

    #[test]
    fn a_concise_untrusted_diff_stays_inside_its_fence() {
        let part = json!({"diff": DIFF, "source": {"uri": "/repo/foo.rs", "untrusted": true}});
        let step = tool_step(json!([{"text": "edited foo.rs"}, part]), json!({}));
        assert_eq!(
            tool_result_text(&step),
            "edited foo.rs\n<untrusted_content source=\u{22}/repo/foo.rs\u{22}>diff summary: +2/-1 lines in foo.rs</untrusted_content>"
        );
    }

    #[test]
    fn encodes_keep_a_byte_identical_prefix_across_tool_passes() {
        let pass1 = json!([
            {"kind": "STEP_KIND_USER", "parts": [{"text": "edit foo"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [{"reasoning": {"text": "first why", "realm": REALM}}, {"text": "editing"}],
                "toolCalls": [{"id": "c1", "name": "edit", "arguments": "{}"}],
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "edited foo.rs"}, {"diff": DIFF}]},
        ]);
        let mut pass2 = pass1.clone();
        pass2.as_array_mut().expect("steps").extend(json!([
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [{"reasoning": {"text": "second why", "realm": REALM}}],
                "toolCalls": [{"id": "c2", "name": "exec", "arguments": "{}"}],
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c2", "parts": [{"text": "ran it"}, {"diff": DIFF}]},
        ]).as_array().expect("steps").clone());
        let mut pass3 = pass2.clone();
        pass3.as_array_mut().expect("steps").push(json!({
            "kind": "STEP_KIND_AGENT",
            "parts": [{"reasoning": {"text": "third why", "realm": REALM}}, {"text": "done"}],
        }));
        let encode_steps = |steps: Value| {
            body_of(&encode(
                &request(json!({
                    "modelRef": "gateway/deepseek-flash",
                    "tools": [
                        {"name": "edit", "inputSchema": r#"{"type":"object"}"#},
                        {"name": "exec", "inputSchema": r#"{"type":"object"}"#},
                    ],
                    "steps": steps,
                })),
                "https://api.deepseek.com/v1",
            ))
        };
        let (body1, body2, body3) = (
            encode_steps(pass1),
            encode_steps(pass2),
            encode_steps(pass3),
        );
        let prefix = |body: &Value, len: usize| {
            serde_json::to_string(&body["messages"].as_array().expect("messages")[..len])
                .expect("a prefix")
        };
        let len1 = body1["messages"].as_array().expect("messages").len();
        let len2 = body2["messages"].as_array().expect("messages").len();
        assert!(len1 >= 3 && len2 > len1, "passes grow: {len1} -> {len2}");
        assert_eq!(
            prefix(&body2, len1),
            prefix(&body1, len1),
            "pass 2 keeps pass 1 whole"
        );
        assert_eq!(
            prefix(&body3, len2),
            prefix(&body2, len2),
            "pass 3 keeps pass 2 whole"
        );
    }

    #[test]
    fn a_malformed_embeddings_body_is_a_retryable_error() {
        let response = embed_response(b"not json");
        let detail = response.error.as_ref().expect("the decode error");
        assert_eq!(detail.failure_class, "retryable");
        assert!(detail.retryable);
    }

    #[test]
    fn classify_parses_imf_fixdate_retry_after() {
        let header = |value: &str| types::Header {
            name: "Retry-After".to_string(),
            value: value.to_string(),
        };
        let fixed = [header("Sun, 06 Nov 1994 08:49:37 GMT")];
        assert_eq!(
            classify_text_at(429, &fixed, "{}", 784_111_772).retry_after_ms,
            5000
        );
        assert_eq!(
            classify_text_at(429, &fixed, "{}", 784_111_780).retry_after_ms,
            0
        );
        let future = [header("Fri, 31 Dec 9999 00:00:00 GMT")];
        assert!(classify(429, &future, b"{}").retry_after_ms > 0);
    }
}
