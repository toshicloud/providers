use std::collections::BTreeSet;

use base64::Engine;
use serde_json::{Value, json};

use crate::common::{
    cache_retention_off, explicit_prompt_cache_key_override, is_rules_block, is_session_notes_block,
};
use crate::openai_chat::{format_diff_part, model_id, step_kind, text_parts};
use crate::request::{PartitionedBlocks, encode_error, header, lifted_media, post};
use crate::types;
use crate::{json_text, opaque_budget, replay, untrusted};

use super::*;

/// Encode a request for the Responses API. Credentials are the caller's to add.
pub fn encode(request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
    let base = base_url.trim().trim_end_matches('/');
    let Some(realm) = realm(base) else {
        return encode_error(
            "the provider's base_url is no http, https, ws or wss address with a host",
        );
    };
    if !matches!(request.kind.as_str(), "" | "chat") {
        return encode_error("this wire only encodes chat requests");
    }
    let Ok(request) = serde_json::to_value(request) else {
        return encode_error("the model request isn't JSON");
    };
    let settings = &request["settings"];
    let tools = list(&request["tools"]);
    let model = model_id(string(&request["modelRef"]));
    let custom_run_code = custom_tools::is_run_code_custom_active(settings, base, model, tools);
    let blocks = PartitionedBlocks::of(&request);
    let instructions = blocks
        .stable(|block| !is_rules_block(block) && !is_session_notes_block(block))
        .join("\n\n");
    let project_rules = blocks.stable(is_rules_block).join("\n\n");
    let session_notes = blocks.stable(is_session_notes_block).join("\n\n");
    let (mut input, mut inline_indices) = match input_items(&request, &realm, custom_run_code) {
        Ok(pair) => pair,
        Err(message) => return encode_error(message),
    };
    let conv_len = input.len();
    // The durable per-session notes ride as a raw user message (no wrapper tag, like the volatile
    // notes below) after the project rules and before the conversation steps, inserted first so the
    // rules and then the `developer` message land ahead of them at index 0.
    if !session_notes.is_empty() {
        input.insert(
            0,
            message("user", vec![text_content("input_text", session_notes)]),
        );
    }
    // The project rules ride as a durable user message after the `developer` message, so the developer prefix
    // stays the same across repositories and the rules stay inside the cached prefix.
    if !project_rules.is_empty() {
        let wrapped = format!("<project_rules>\n{project_rules}\n</project_rules>");
        input.insert(
            0,
            message("user", vec![text_content("input_text", wrapped)]),
        );
    }
    // Place stable system blocks in a leading `developer` message inside `input` rather than
    // top-level `instructions` so GPT-5/6.2 prefix caching covers the full system prompt.
    if !instructions.is_empty() {
        input.insert(
            0,
            message("developer", vec![text_content("input_text", instructions)]),
        );
    }
    let prefix_shift = input.len() - conv_len;
    if prefix_shift > 0 && !inline_indices.is_empty() {
        inline_indices = inline_indices
            .into_iter()
            .map(|idx| idx + prefix_shift)
            .collect();
    }
    let siwc = siwc::is_siwc(settings);
    let cache_disabled = cache_writes_disabled(settings);
    if !cache_disabled && !siwc && breakpoint_before_block(settings).is_some() {
        // Mark the end of the stable prefix before the volatile notes message (block 8) joins it,
        // skipping synthetic inline tool items so Turn-1's marked item stays invariant across WS deltas.
        mark_prompt_cache_breakpoint_skipping(&mut input, &inline_indices);
    }
    let notes = blocks.notes().join("\n\n");
    if !notes.is_empty() {
        input.push(message("user", vec![text_content("input_text", notes)]));
    }
    // SIWC can continue only on the same socket. An HTTP fallback needs the full input.
    let websocket = websocket_mode(settings, base);
    let previous_response_id = if siwc && !websocket {
        None
    } else {
        continued_response(settings, &mut input)
    };
    let mut body = json!({ "model": model, "input": input });
    // A WebSocket `response.create` event takes neither `stream` nor `background`.
    if !websocket {
        body["stream"] = json!(true);
    }
    for key in ["temperature", "top_p"] {
        if let Some(value) = settings[key].as_f64() {
            body[key] = json!(value);
        }
    }
    if let Some(max) =
        setting_int(&settings["max_output_tokens"]).or_else(|| setting_int(&settings["max_tokens"]))
    {
        body["max_output_tokens"] = json!(max);
    }
    if custom_run_code {
        body["parallel_tool_calls"] = json!(false);
    } else if let Some(parallel) = settings["parallel_tool_calls"]
        .as_bool()
        .or_else(|| settings["compatibility"]["parallel_tool_calls"].as_bool())
        .or_else(|| {
            setting_int(&settings["compatibility"]["max_parallel_tool_calls"]).map(|max| max > 1)
        })
    {
        body["parallel_tool_calls"] = json!(parallel);
    }
    if let Some(choice) = settings.get("tool_choice") {
        body["tool_choice"] = tool_choice(choice, custom_run_code);
    }
    match reasoning::member(settings) {
        Ok(Some(reasoning)) => body["reasoning"] = reasoning,
        Ok(None) => {}
        Err(message) => return encode_error(message),
    }
    if let Some(opts) = settings["stream_options"].as_object() {
        let mut out = opts.clone();
        if let Some(delivery) = non_empty(&settings["reasoning_summary_delivery"]) {
            out.insert("reasoning_summary_delivery".into(), json!(delivery));
        } else if out
            .get("reasoning_summary_delivery")
            .is_some_and(|v| non_empty(v).is_none())
        {
            out.remove("reasoning_summary_delivery");
        }
        if !out.is_empty() {
            body["stream_options"] = Value::Object(out);
        }
    } else if let Some(delivery) = non_empty(&settings["reasoning_summary_delivery"]) {
        body["stream_options"] = json!({ "reasoning_summary_delivery": delivery });
    }
    let verbosity = non_empty(&settings["text_verbosity"])
        .or_else(|| non_empty(&settings["text"]["verbosity"]));
    if let Some(verbosity) = verbosity {
        if body["text"].is_object() {
            body["text"]["verbosity"] = json!(verbosity);
        } else {
            body["text"] = json!({ "verbosity": verbosity });
        }
    }
    if let Some(tier) = settings["service_tier"].as_str() {
        body["service_tier"] = json!(tier);
    }
    if !cache_disabled {
        if let Some(retention) = settings["prompt_cache_retention"].as_str() {
            body["prompt_cache_retention"] = json!(retention);
        } else if settings["extended_prompt_cache_retention"].as_bool() == Some(true) {
            body["prompt_cache_retention"] = json!("24h");
        }
        let ttl = non_empty(&settings["prompt_cache_ttl"]);
        let prewarm = settings["prompt_cache_prewarm"].as_bool() == Some(true);
        if ttl.is_some() || prewarm {
            let mut opts = serde_json::Map::new();
            if let Some(ttl) = ttl {
                opts.insert("ttl".into(), json!(ttl));
            }
            if prewarm {
                opts.insert("prewarm".into(), json!(true));
            }
            body["prompt_cache_options"] = Value::Object(opts);
        }
    }
    // `disable_prompt_cache_writes` keeps the key: a cache-safe fork still reads its parent's warm
    // cache. Only `cache_retention: "none"` or an explicit opt-out drops it.
    if supports_prompt_cache_key(settings)
        && !cache_retention_off(settings)
        && let Some(key) = settings["prompt_cache_key"]
            .as_str()
            .and_then(replay::clamp_prompt_cache_key)
    {
        body["prompt_cache_key"] = json!(key);
    }
    if let Some(store) = settings["store"].as_bool() {
        body["store"] = json!(store);
    }
    if preserve(settings) {
        body["include"] = json!(["reasoning.encrypted_content"]);
    }
    if let Some(id) = previous_response_id {
        body["previous_response_id"] = json!(id);
    }
    if let Some(id) = non_empty(&settings["comparison_response_id"]) {
        body["comparison_response_id"] = json!(id);
    }
    // Over HTTP the request names its image context compression; a WebSocket session keeps the one it opened with.
    if !websocket && let Some(compression) = non_empty(&settings["image_context_compression"]) {
        body["image"]["context_compression"] = json!(compression);
    }
    // The WebSocket mode sends one flat `response.create` event: the same members less `stream`,
    // previous_response_id included, beside its type and the stream id the transport session opened the
    // socket with.
    if websocket {
        body["type"] = json!("response.create");
        if let Some(stream_id) = settings["stream_id"]
            .as_str()
            .filter(|id| !id.trim().is_empty())
        {
            body["stream_id"] = json!(stream_id);
        }
    }
    if let Some(cm) = context_mgmt::parse_context_management(settings) {
        body["context_management"] = cm;
    }
    if siwc {
        siwc::enforce(&mut body);
    }
    let mut body = body.to_string();
    let native_web_search = crate::web_search::active_for_request(Some(settings), tools);
    if !tools.is_empty() || native_web_search.is_some() {
        // Splice schema text into the body rather than round-tripping its numbers and property order.
        body.pop();
        body.push_str(",\"tools\":[");
        let custom = custom_run_code.then_some(custom_tools::RUN_CODE_TOOL_NAME);
        if let Err(message) = context_mgmt::append_tools(&mut body, tools, settings, custom) {
            return encode_error(message);
        }
        if let Some(ws) = native_web_search {
            if !tools.is_empty() {
                body.push(',');
            }
            body.push_str(&ws.openai_responses_tool_json());
        }
        body.push_str("]}");
    }
    let (url, accept) = if websocket {
        (ws_endpoint(base), "application/json")
    } else {
        // A `ws(s)://` entry sent over HTTP (`transport: "http"`) goes to its `http(s)://` form.
        (endpoint(&http_form(base)), "text/event-stream")
    };
    let mut headers = Vec::new();
    // Each candidate is checked on its own, so an invalid `session_id` falls through to the affinity
    // headers, and with none usable and caching not off, to the clamped `prompt_cache_key`.
    let usable = |id: &str| !id.contains(['\r', '\n']);
    let session_id = [
        "session_id",
        "session_affinity_header",
        "prompt_cache_affinity_header",
    ]
    .into_iter()
    .filter_map(|key| non_empty(&settings[key]))
    .find(|id| usable(id))
    .map(str::to_owned)
    .or_else(|| {
        if cache_retention_off(settings) {
            return None;
        }
        settings["prompt_cache_key"]
            .as_str()
            .and_then(replay::clamp_prompt_cache_key)
            .filter(|id| usable(id))
    });
    if let Some(id) = &session_id {
        headers.push(header("session-id", id));
        // A SIWC backend also keys the request's thread/client by the same id; an API-key request
        // keeps the one `session-id` header above.
        if siwc {
            if !headers
                .iter()
                .any(|h| h.name.eq_ignore_ascii_case("session_id"))
            {
                headers.push(header("session_id", id));
            }
            if !headers
                .iter()
                .any(|h| h.name.eq_ignore_ascii_case("thread-id"))
            {
                headers.push(header("thread-id", id));
            }
            if !headers
                .iter()
                .any(|h| h.name.eq_ignore_ascii_case("x-client-request-id"))
            {
                headers.push(header("x-client-request-id", id));
            }
        }
    }
    post(url, accept, headers, body)
}

/// The `previous_response_id` to send, after cutting from `input` what that response already holds.
///
/// `previous_response_input_offset` is the number of leading encoded `input` items already sent. It indexes
/// those items, not the request's steps, so it counts the leading `developer` and `<project_rules>`
/// messages. It must be a whole number with `1 <= offset < input.len()`. An invalid or stale offset fails
/// closed: no id is returned and the full `input` is sent. Without the setting, the caller has already sliced
/// the request, so the id goes with `input` as it is.
fn continued_response<'a>(settings: &'a Value, input: &mut Vec<Value>) -> Option<&'a str> {
    let id = settings["previous_response_id"]
        .as_str()
        .filter(|id| !id.is_empty())?;
    let Some(raw) = settings.get("previous_response_input_offset") else {
        return Some(id);
    };
    // A caller may hold even whole numbers as doubles, such as `2.0`.
    let offset = raw
        .as_u64()
        .and_then(|offset| usize::try_from(offset).ok())
        .or_else(|| {
            raw.as_f64()
                .filter(|f| {
                    f.is_finite() && f.fract() == 0.0 && *f >= 1.0 && *f < input.len() as f64
                })
                .map(|f| f as usize)
        })?;
    if !(1..input.len()).contains(&offset) {
        return None;
    }
    input.drain(..offset);
    Some(id)
}

/// A setting's trimmed text, when it is a string with more than whitespace.
fn non_empty(value: &Value) -> Option<&str> {
    value
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

/// The block a prompt cache breakpoint goes before: `prompt_cache_breakpoint_before_block` as `N` or `{"before_block": N}`.
fn breakpoint_before_block(settings: &Value) -> Option<i64> {
    let setting = &settings["prompt_cache_breakpoint_before_block"];
    setting_int(setting).or_else(|| setting_int(&setting["before_block"]))
}

/// Mark the last eligible input content block (`input_text`, `input_image`, `input_file`) in
/// `input`. Never marks assistant `output_text` or non-content items such as `function_call_output`.
#[cfg(test)]
pub(super) fn mark_prompt_cache_breakpoint(input: &mut [Value]) {
    mark_prompt_cache_breakpoint_skipping(input, &BTreeSet::new());
}

fn mark_prompt_cache_breakpoint_skipping(input: &mut [Value], skip_indices: &BTreeSet<usize>) {
    for (idx, item) in input.iter_mut().enumerate().rev() {
        if skip_indices.contains(&idx) {
            continue;
        }
        let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in content.iter_mut().rev() {
            let eligible = part
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| matches!(kind, "input_text" | "input_image" | "input_file"));
            if eligible && let Some(obj) = part.as_object_mut() {
                obj.insert(
                    "prompt_cache_breakpoint".into(),
                    json!({"mode": "explicit"}),
                );
                return;
            }
        }
    }
}

/// Whether every write-side cache directive is off: `disable_prompt_cache_writes` or caching off.
fn cache_writes_disabled(settings: &Value) -> bool {
    settings["disable_prompt_cache_writes"].as_bool() == Some(true) || cache_retention_off(settings)
}

/// Whether the target takes `prompt_cache_key`: an explicit `supports_prompt_cache_key` or
/// `compatibility.prompt_cache_key` bool, or else yes, as the Responses API does.
fn supports_prompt_cache_key(settings: &Value) -> bool {
    explicit_prompt_cache_key_override(settings).unwrap_or(true)
}

pub(super) fn endpoint(base: &str) -> String {
    if base.ends_with("/responses") {
        base.into()
    } else {
        format!("{base}/responses")
    }
}

fn tool_choice(choice: &Value, custom_run_code: bool) -> Value {
    let name = choice
        .as_str()
        .filter(|name| !matches!(*name, "auto" | "none" | "required"))
        .or_else(|| choice["function"]["name"].as_str());
    if let Some(name) = name {
        let kind = if custom_run_code && name == custom_tools::RUN_CODE_TOOL_NAME {
            "custom"
        } else {
            "function"
        };
        return json!({ "type": kind, "name": name });
    }
    if custom_run_code
        && choice["type"] == "function"
        && choice["name"] == custom_tools::RUN_CODE_TOOL_NAME
    {
        return json!({ "type": "custom", "name": custom_tools::RUN_CODE_TOOL_NAME });
    }
    choice.clone()
}

pub(super) fn tool_spec(tool: &Value, settings: &Value) -> Result<String, &'static str> {
    let schema = tool["inputSchema"]
        .as_str()
        .filter(|schema| !schema.is_empty())
        .unwrap_or("{}");
    if !schema.trim_start().starts_with('{') || json_text::write(schema).is_none() {
        return Err("a tool's input schema isn't a JSON object");
    }
    let mut text = format!(
        r#"{{"type":"function","name":{},"description":{},"parameters":{schema}"#,
        json!(string(&tool["name"])),
        json!(crate::tool_description(tool))
    );
    let strict = tool["strict"]
        .as_bool()
        .or_else(|| {
            settings["strict"]
                .as_bool()
                .or_else(|| settings["strict_tools"].as_bool())
        })
        .unwrap_or(false);
    text.push_str(&format!(r#", "strict":{strict}"#));
    text.push('}');
    Ok(text)
}

fn message(role: &str, content: Vec<Value>) -> Value {
    json!({ "role": role, "content": content })
}

fn text_content(kind: &str, text: impl AsRef<str>) -> Value {
    json!({ "type": kind, "text": text.as_ref() })
}

/// A text part's text, or a non-empty diff part's diff capped by [`format_diff_part`]; `None` for an empty
/// diff or any other part.
fn part_body(part: &Value) -> Option<String> {
    if let Some(text) = part["text"].as_str() {
        return Some(text.to_string());
    }
    part["diff"]
        .as_str()
        .filter(|diff| !diff.is_empty())
        .map(format_diff_part)
}

/// `text`, a part's body, as a model reads it: as it is when the part has no source, and otherwise fenced when
/// the source is untrusted, then followed by the source's numbered entry.
fn sourced_value(part: &Value, text: String, next: &mut usize) -> String {
    let source = &part["source"];
    if !source.is_object() {
        return text;
    }
    *next += 1;
    // An untrusted part's fence stays in the text, not in the provider's metadata.
    format!(
        "{}\n\n{}",
        untrusted::said(source, &text),
        untrusted::numbered_entry(source, *next)
    )
}

fn media(part: &Value) -> Result<Value, &'static str> {
    let image = &part["image"];
    let blob = &part["blob"];
    let (media_type, uri, data) = if image.is_object() {
        (string(&image["mediaType"]), "", string(&image["data"]))
    } else {
        (string(&blob["mediaType"]), string(&blob["uri"]), "")
    };
    let inline = || {
        if !data.is_empty() {
            Some(format!("data:{media_type};base64,{data}"))
        } else {
            None
        }
    };
    let url = || {
        inline()
            .or_else(|| (!uri.is_empty()).then(|| uri.to_string()))
            .ok_or("a media part has no data or URL")
    };
    if media_type.starts_with("image/") {
        return Ok(json!({ "type": "input_image", "image_url": url()? }));
    }
    if media_type == "application/pdf" {
        let mut file = json!({ "type": "input_file" });
        let url = url()?;
        file[if url.starts_with("data:") {
            "file_data"
        } else {
            "file_url"
        }] = json!(url);
        if let Some(name) = blob["name"].as_str().filter(|name| !name.is_empty()) {
            file["filename"] = json!(untrusted::unfenced(&part["source"], name));
        }
        return Ok(file);
    }
    if let Some(format) = match media_type {
        "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
        "audio/mp3" | "audio/mpeg" => Some("mp3"),
        _ => None,
    } {
        let data = if data.is_empty() {
            uri.strip_prefix("data:")
                .and_then(|uri| uri.split_once(";base64,"))
                .map(|(_, data)| data)
                .unwrap_or("")
        } else {
            data
        };
        if !data.is_empty() {
            return Ok(
                json!({ "type": "input_audio", "input_audio": { "data": data, "format": format } }),
            );
        }
    }
    Err("a media part has no form in the Responses API")
}

fn input_items(
    request: &Value,
    realm: &str,
    custom_run_code: bool,
) -> Result<(Vec<Value>, BTreeSet<usize>), &'static str> {
    let mut custom_call_ids = BTreeSet::<String>::new();
    let mut inline_indices = BTreeSet::<usize>::new();
    let mut items = Vec::new();
    let mut lifted = Vec::new();
    let mut pending_inline_tools = Vec::new();
    let mut next_source = 0;
    let settings = &request["settings"];
    let tool_media = settings["tool_result_media"]
        .as_bool()
        .or_else(|| settings["features"]["tool_result_media"].as_bool())
        .or_else(|| settings["compatibility"]["tool_result_media"].as_bool())
        .unwrap_or(false);
    let steps = list(&request["steps"]);
    let tools = list(&request["tools"]);
    let mut inline_updates =
        inline_tools::AnchoredToolUpdates::from_request(settings, tools, steps);
    let keep_opaque =
        opaque_budget::kept_opaque_step_mask(steps, realm, opaque_budget::MAX_REQUEST_OPAQUE_BYTES);
    for (step_index, step) in steps.iter().enumerate() {
        let kind = step_kind(step);
        let step_id = string(&step["id"]);
        if kind == "TOOL" {
            let id = string(&step["toolCallId"]);
            let is_custom = custom_call_ids.contains(id)
                || (custom_run_code
                    && string(&step["toolName"]) == custom_tools::RUN_CODE_TOOL_NAME);
            if !replay::answers_cut_call(steps, step_index) {
                tool_result(
                    step,
                    tool_media,
                    &mut next_source,
                    &mut items,
                    &mut lifted,
                    is_custom,
                )?;
            }
            if let Some(specs) = inline_updates.take_anchored(step_id) {
                pending_inline_tools.extend(specs);
            }
            continue;
        }
        if !lifted.is_empty() {
            items.push(message("user", std::mem::take(&mut lifted)));
        }
        inline_tools::flush_developer_item(
            &mut items,
            &mut pending_inline_tools,
            &mut inline_indices,
        );
        if matches!(kind, "USER" | "NOTE" | "MESSAGE") {
            let mut content = Vec::new();
            for part in list(&step["parts"]) {
                if part["reasoning"].is_object() {
                    continue;
                }
                if part["text"].is_string() || part["diff"].is_string() {
                    // A diff reads as text, capped, with the same source handling; an empty one is left out.
                    if let Some(body) = part_body(part) {
                        content.push(text_content(
                            "input_text",
                            sourced_value(part, body, &mut next_source),
                        ));
                    }
                } else {
                    content.push(media(part)?);
                }
            }
            flush_message(&mut items, "user", &mut content);
        } else if kind == "AGENT" {
            let (kept_calls, dropped_any_call) =
                replay::filter_step_tool_calls(steps, step_index, step);
            let mut step_items = assistant_step_items(
                step,
                &kept_calls,
                settings,
                realm,
                &mut next_source,
                custom_run_code,
                Some(&mut custom_call_ids),
                keep_opaque[step_index],
            )?;
            // Sealed reasoning that stands alone in its step replays as it is; only a dropped call orphans it.
            if dropped_any_call {
                reasoning::strip_dangling(&mut step_items);
            }
            items.extend(step_items);
        }
        if let Some(mut specs) = inline_updates.take_anchored(step_id) {
            inline_tools::flush_developer_item(&mut items, &mut specs, &mut inline_indices);
        }
    }
    if !lifted.is_empty() {
        items.push(message("user", lifted));
    }
    inline_tools::flush_developer_item(&mut items, &mut pending_inline_tools, &mut inline_indices);
    let mut unanchored = inline_updates.take_unanchored();
    inline_tools::flush_developer_item(&mut items, &mut unanchored, &mut inline_indices);
    Ok((items, inline_indices))
}

/// Encode the continuation baseline with the same tool mode as the full request.
pub fn encode_assistant_step_items(
    step: &Value,
    settings: &Value,
    realm: &str,
    custom_run_code: bool,
) -> Result<Vec<Value>, &'static str> {
    let calls: Vec<&Value> = list(&step["toolCalls"]).iter().collect();
    assistant_step_items(
        step,
        &calls,
        settings,
        realm,
        &mut 0,
        custom_run_code,
        None,
        true,
    )
}

/// An agent step's items: its reasoning (in its own realm, when preserved), its text as one assistant message per
/// run, a sourced text part as a user message, then the kept tool calls.
#[expect(
    clippy::too_many_arguments,
    reason = "full requests and continuations share the step encoder"
)]
fn assistant_step_items(
    step: &Value,
    calls: &[&Value],
    settings: &Value,
    realm: &str,
    next_source: &mut usize,
    custom_run_code: bool,
    mut custom_call_ids: Option<&mut BTreeSet<String>>,
    keep_opaque: bool,
) -> Result<Vec<Value>, &'static str> {
    let mut step_items = Vec::new();
    let mut content = Vec::new();
    for part in list(&step["parts"]) {
        if part["reasoning"].is_object() {
            let reasoning = &part["reasoning"];
            if reasoning["realm"].as_str() != Some(realm) {
                // An unsigned summary cannot be verified on a later Responses continuation.
                continue;
            }
            let opaque = string(&reasoning["opaque"]);
            if !opaque.is_empty() {
                if let Some(bytes) = unbase64(opaque) {
                    if let Some(item) = context_mgmt::replay_compaction_item(&bytes) {
                        flush_message(&mut step_items, "assistant", &mut content);
                        step_items.push(item);
                        continue;
                    }
                    if keep_opaque
                        && preserve(settings)
                        && let Some(encrypted) =
                            context_mgmt::decode_opaque_encrypted_content(&bytes)
                    {
                        flush_message(&mut step_items, "assistant", &mut content);
                        let mut summary = Vec::new();
                        let text = string(&reasoning["summary"]);
                        if !text.is_empty() {
                            summary.push(text_content("summary_text", text));
                        }
                        step_items.push(json!({ "type": "reasoning", "encrypted_content": encrypted, "summary": summary }));
                    }
                } else if preserve(settings) {
                    return Err("a reasoning part's opaque content isn't base64");
                }
            }
        } else if part["text"].is_string() || part["diff"].is_string() {
            // A diff reads as text, capped, with the same source handling; an empty one is left out.
            let Some(body) = part_body(part) else {
                continue;
            };
            if part["source"].is_object() {
                flush_message(&mut step_items, "assistant", &mut content);
                step_items.push(message(
                    "user",
                    vec![text_content(
                        "input_text",
                        sourced_value(part, body, next_source),
                    )],
                ));
            } else {
                content.push(text_content(
                    "output_text",
                    sourced_value(part, body, next_source),
                ));
            }
        } else {
            return Err("an assistant part has no form in the Responses API");
        }
    }
    flush_message(&mut step_items, "assistant", &mut content);
    for call in calls {
        let raw = call["arguments"].as_str();
        if custom_run_code && string(&call["name"]) == custom_tools::RUN_CODE_TOOL_NAME {
            if let Some(ids) = custom_call_ids.as_deref_mut() {
                ids.insert(string(&call["id"]).to_owned());
            }
            step_items.push(json!({
                "type": "custom_tool_call", "call_id": call["id"], "name": custom_tools::RUN_CODE_TOOL_NAME,
                "input": custom_tools::encode_custom_run_code_input(raw)
            }));
            continue;
        }
        let arguments = custom_tools::sanitize_function_call_arguments(raw);
        step_items.push(json!({ "type": "function_call", "call_id": call["id"], "name": call["name"], "arguments": arguments }));
    }
    Ok(step_items)
}

fn flush_message(items: &mut Vec<Value>, role: &str, content: &mut Vec<Value>) {
    if !content.is_empty() {
        items.push(message(role, std::mem::take(content)));
    }
}

fn tool_result(
    step: &Value,
    tool_media: bool,
    next_source: &mut usize,
    items: &mut Vec<Value>,
    lifted: &mut Vec<Value>,
    is_custom: bool,
) -> Result<(), &'static str> {
    let id = string(&step["toolCallId"]);
    let parts = list(&step["parts"]);
    let plain = parts.iter().all(|part| {
        (part["text"].is_string() || part["diff"].is_string()) && !part["source"].is_object()
    });
    let output = if plain {
        json!(text_parts(step))
    } else {
        let mut output = Vec::new();
        for part in parts {
            if part["text"].is_string() || part["diff"].is_string() {
                if let Some(body) = part_body(part) {
                    output.push(text_content(
                        "input_text",
                        sourced_value(part, body, next_source),
                    ));
                }
                continue;
            }
            let media = media(part)?;
            if tool_media {
                output.push(media);
            } else {
                let (label, stand_in) = lifted_media(part, id);
                output.push(text_content("input_text", stand_in));
                lifted.push(text_content("input_text", label));
                lifted.push(media);
            }
        }
        if !tool_media && output.iter().all(|part| part["type"] == "input_text") {
            json!(
                output
                    .iter()
                    .map(|part| string(&part["text"]))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        } else {
            json!(output)
        }
    };
    let kind = if is_custom {
        "custom_tool_call_output"
    } else {
        "function_call_output"
    };
    items.push(json!({ "type": kind, "call_id": id, "output": output }));
    Ok(())
}

// Legacy sealed reasoning uses URL-safe base64; a request's JSON uses the standard alphabet.
pub(super) fn base64_url(bytes: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE.encode(bytes)
}

pub(super) fn unbase64(text: &str) -> Option<Vec<u8>> {
    use base64::engine::general_purpose::GeneralPurpose;
    use base64::engine::{DecodePaddingMode, GeneralPurposeConfig};

    const ENGINE: GeneralPurpose = GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
    );
    let data = text.trim_end_matches('=');
    let padding = text.len() - data.len();
    if padding != 0 && (padding > 2 || !text.len().is_multiple_of(4)) {
        return None;
    }
    // Both alphabets spell the same bytes; the engine rejects non-zero bits past the last whole byte.
    let mapped;
    let data_to_decode: &str = if data.contains(['-', '_']) {
        mapped = data.replace('-', "+").replace('_', "/");
        &mapped
    } else {
        data
    };
    ENGINE.decode(data_to_decode).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_url_round_trips_through_unbase64() {
        for bytes in [
            &b""[..],
            b"a",
            b"ab",
            b"abc",
            b"abcd",
            &[0xff, 0xfe, 0xfd][..],
        ] {
            assert_eq!(
                unbase64(&base64_url(bytes)).as_deref(),
                Some(bytes),
                "{bytes:?}"
            );
        }
        // The standard alphabet and unpadded spellings read the same bytes.
        assert_eq!(unbase64("YQ"), Some(b"a".to_vec()));
        assert_eq!(unbase64("YWI="), Some(b"ab".to_vec()));
        assert_eq!(unbase64("__4="), Some(vec![0xff, 0xfe]));
        // A lone digit, junk, and non-zero bits past the last whole byte are refused.
        assert_eq!(unbase64("Y"), None);
        assert_eq!(unbase64("YQ==!"), None);
        assert_eq!(unbase64("YR"), None);
    }
}
