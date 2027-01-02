//! The Generative Language request: generateContent and the Interactions API, their bodies, tool choice,
//! and generation config.

use super::parts::{
    call_names, call_part, chosen_tool_mode, endpoint, first_call_signature,
    generation_config_for_model, media_fields, media_part, reasoning_fields, reasoning_part,
    replayed_arguments, result_failed, result_text, sourced_body, text_part, tool_config,
    tool_result, tool_schema, tool_spec,
};
use super::{Body, list, realm, setting_int, string};

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::opaque_budget::{MAX_REQUEST_OPAQUE_BYTES, kept_opaque_step_mask};
use crate::openai_chat::{model_id, origin, step_kind};
use crate::replay;
use crate::request::{PartitionedBlocks, encode_error, is_media_part, post, text_part_body};
use crate::types;

/// Encode a request for the Generative Language API. Credentials are the caller's to add.
pub fn encode(request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
    let base = base_url.trim().trim_end_matches('/');
    let Some(realm) = realm(base) else {
        return encode_error("the provider's base_url is no http or https address with a host");
    };
    if !matches!(request.kind.as_str(), "" | "chat") {
        return encode_error("this wire only encodes chat requests");
    }
    let Ok(request) = serde_json::to_value(request) else {
        return encode_error("the model request isn't JSON");
    };
    let settings = &request["settings"];
    if interactions_mode(settings, base) {
        return interactions_request(&request, base, &realm);
    }
    let model = model_id(string(&request["modelRef"])).to_string();
    let steps = list(&request["steps"]);
    let keep_opaque = kept_opaque_step_mask(steps, &realm, MAX_REQUEST_OPAQUE_BYTES);
    let names = call_names(steps);
    let mut body = Body::default();
    let mut lifted: Vec<String> = Vec::new();
    let mut next_source = 0usize;
    for (step_index, step) in steps.iter().enumerate() {
        let kind = step_kind(step);
        if kind == "TOOL" {
            if replay::answers_cut_call(steps, step_index) {
                continue;
            }
            let part = match tool_result(step, &names, &mut lifted, &mut next_source) {
                Ok(part) => part,
                Err(message) => return encode_error(message),
            };
            body.add("user", part);
            continue;
        }
        for part in std::mem::take(&mut lifted) {
            body.add("user", part);
        }
        if !matches!(kind, "USER" | "NOTE" | "MESSAGE" | "AGENT") {
            continue;
        }
        let role = if kind == "AGENT" { "model" } else { "user" };
        for part in list(&step["parts"]) {
            if part["reasoning"].is_object() {
                if role == "model"
                    && let Some(encoded) = reasoning_part(part, &realm, keep_opaque[step_index])
                {
                    body.add(role, encoded);
                }
            } else if is_media_part(part) {
                if role == "user" {
                    match media_part(part) {
                        Ok(part) => body.add(role, part),
                        Err(message) => return encode_error(message),
                    }
                } else {
                    return encode_error("an assistant part has no form in the Gemini API");
                }
            } else if let Some(text) = text_part_body(part) {
                let encoded = text_part(&sourced_body(part, &text, &mut next_source));
                if role == "model" && part["source"].is_object() {
                    body.add("user", encoded);
                } else {
                    body.add(role, encoded);
                }
            }
        }
        let (kept_calls, _) = replay::filter_step_tool_calls(steps, step_index, step);
        let step_compacted = replay::step_is_compacted(step);
        for (call_index, call) in kept_calls.iter().enumerate() {
            match call_part(
                call,
                &realm,
                call_index == 0,
                step_compacted,
                &model,
                keep_opaque[step_index],
            ) {
                Ok(part) => body.add(role, part),
                Err(message) => return encode_error(message),
            }
        }
    }
    for part in lifted {
        body.add("user", part);
    }
    let blocks = PartitionedBlocks::of(&request);
    let instructions = blocks.stable(|_| true).join("\n\n");
    let notes = blocks.notes().join("\n\n");
    if !notes.is_empty() {
        body.add("user", text_part(&notes));
    }
    if is_vertex(base) {
        body.separate_function_responses();
    }
    let mut text = String::from(r#"{"contents":"#);
    text.push_str(&body.render());
    if !instructions.is_empty() {
        text.push_str(r#","systemInstruction":{"parts":[{"text":"#);
        text.push_str(&json!(instructions).to_string());
        text.push_str("}]}");
    }
    let tools = list(&request["tools"]);
    let native_web_search = crate::web_search::active_for_request(Some(settings), tools);
    let combined_server_and_fn = !tools.is_empty() && native_web_search.is_some();
    if !tools.is_empty() || native_web_search.is_some() {
        text.push_str(r#","tools":["#);
        if !tools.is_empty() {
            let mut declarations = String::new();
            for (at, tool) in tools.iter().enumerate() {
                if at > 0 {
                    declarations.push(',');
                }
                match tool_spec(tool) {
                    Ok(spec) => declarations.push_str(&spec),
                    Err(message) => return encode_error(message),
                }
            }
            text.push_str(r#"{"functionDeclarations":["#);
            text.push_str(&declarations);
            text.push_str("]}");
            if native_web_search.is_some() {
                text.push(',');
            }
        }
        if let Some(ws) = native_web_search {
            text.push_str(ws.google_tool_json());
        }
        text.push(']');
    }
    if let Some(mut config) = tool_config(settings, tools) {
        if combined_server_and_fn {
            // Gemini tool-combination forbids `mode: "AUTO"` with `includeServerSideToolInvocations`.
            config = config.replacen(r#""mode":"AUTO""#, r#""mode":"VALIDATED""#, 1);
            config.pop();
            config.push_str(r#","includeServerSideToolInvocations":true}"#);
        }
        text.push_str(r#","toolConfig":"#);
        text.push_str(&config);
    } else if combined_server_and_fn {
        text.push_str(r#","toolConfig":{"includeServerSideToolInvocations":true}"#);
    }
    match generation_config_for_model(settings, &model) {
        Ok(Some(config)) => {
            text.push_str(r#","generationConfig":"#);
            text.push_str(&config);
        }
        Ok(None) => {}
        Err(message) => return encode_error(message),
    }
    if settings["store"].as_bool() == Some(false) {
        text.push_str(r#","store":false"#);
    }
    text.push('}');
    post(
        endpoint(base, &model),
        "text/event-stream",
        Vec::new(),
        text,
    )
}

/// Whether base_url is a Vertex AI host: `aiplatform.googleapis.com`, or a regional
/// `<region>-aiplatform.googleapis.com` or `aiplatform.<region>.rep.googleapis.com`.
fn is_vertex(base: &str) -> bool {
    origin(base).is_some_and(|origin| {
        let host = origin.split_once("://").map_or("", |(_, host)| host);
        let host = host.split(':').next().unwrap_or_default();
        host.strip_suffix(".googleapis.com")
            .and_then(|name| name.split('.').next())
            .is_some_and(|label| label == "aiplatform" || label.ends_with("-aiplatform"))
    })
}

/// Whether a request goes to the Interactions API: the settings ask for it (`api_mode: "interactions"`) or the
/// base_url already names its `/interactions` endpoint. Otherwise it is the `streamGenerateContent` request.
fn interactions_mode(settings: &Value, base: &str) -> bool {
    settings["api_mode"].as_str() == Some("interactions")
        || base.trim_end_matches('/').ends_with("/interactions")
}

/// The Interactions API endpoint: `/interactions` under the base_url, unless it already ends in it.
fn interactions_endpoint(base: &str) -> String {
    let base = base.trim_end_matches('/');
    if base.ends_with("/interactions") {
        base.to_string()
    } else {
        format!("{base}/interactions")
    }
}

/// Without a cursor the caller already sliced the input. A stale cursor instead needs full replay.
fn continued_interaction(settings: &Value, step_count: usize) -> (Option<&str>, usize) {
    let Some(id) = settings["previous_interaction_id"]
        .as_str()
        .map(str::trim)
        .filter(|id| !id.is_empty())
    else {
        return (None, 0);
    };
    let Some(raw) = settings
        .get("previous_interaction_step_offset")
        .or_else(|| settings.get("continuation_from_step"))
    else {
        return (Some(id), 0);
    };
    // A caller may hold even whole numbers as doubles.
    let offset = raw
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .or_else(|| {
            raw.as_f64()
                .filter(|n| {
                    n.is_finite() && n.fract() == 0.0 && *n >= 1.0 && *n < step_count as f64
                })
                .map(|n| n as usize)
        });
    match offset {
        Some(n) if (1..step_count).contains(&n) => (Some(id), n),
        _ => (None, 0),
    }
}

fn interaction_turns(
    steps: &[Value],
    step_offset: usize,
    names: &HashMap<String, String>,
    realm: &str,
    model: &str,
) -> Result<Body, &'static str> {
    let mut turns = Body::default();
    let keep_opaque = kept_opaque_step_mask(steps, realm, MAX_REQUEST_OPAQUE_BYTES);
    let mut lifted: Vec<String> = Vec::new();
    let mut next_source = 0usize;
    for (step_index, step) in steps.iter().enumerate().skip(step_offset) {
        let kind = step_kind(step);
        if kind == "TOOL" {
            if replay::answers_cut_call(steps, step_index) {
                continue;
            }
            let item = interaction_tool_result(step, names, &mut lifted, &mut next_source)?;
            turns.add("user", item);
            continue;
        }
        for item in std::mem::take(&mut lifted) {
            turns.add("user", item);
        }
        if !matches!(kind, "USER" | "NOTE" | "MESSAGE" | "AGENT") {
            continue;
        }
        let role = if kind == "AGENT" { "model" } else { "user" };
        for part in list(&step["parts"]) {
            if part["reasoning"].is_object() {
                if role == "model"
                    && let Some(item) = interaction_thought(part, realm, keep_opaque[step_index])
                {
                    turns.add(role, item);
                }
            } else if is_media_part(part) {
                if role == "user" {
                    turns.add(role, interaction_media(part)?);
                } else {
                    return Err("an assistant part has no form in the Gemini API");
                }
            } else if let Some(text) = text_part_body(part) {
                let item = interaction_text(&sourced_body(part, &text, &mut next_source));
                turns.add(
                    if role == "model" && part["source"].is_object() {
                        "user"
                    } else {
                        role
                    },
                    item,
                );
            }
        }
        let (kept_calls, _) = replay::filter_step_tool_calls(steps, step_index, step);
        let step_compacted = replay::step_is_compacted(step);
        for (call_index, call) in kept_calls.iter().enumerate() {
            let item = interaction_call(
                call,
                realm,
                call_index == 0,
                step_compacted,
                model,
                keep_opaque[step_index],
            )?;
            turns.add(role, item);
        }
    }
    for item in lifted {
        turns.add("user", item);
    }
    Ok(turns)
}

fn interactions_request(request: &Value, base: &str, realm: &str) -> types::EncodeResponse {
    let settings = &request["settings"];
    let model_owned = model_id(string(&request["modelRef"])).to_string();
    let model = model_owned.strip_prefix("models/").unwrap_or(&model_owned);
    let steps = list(&request["steps"]);
    // A delta can start with a result whose call is in the previous interaction.
    let names = call_names(steps);
    let (mut previous_id, mut step_offset) = continued_interaction(settings, steps.len());
    // A slice that would leave out the result of a cut call continues an interaction that never settled:
    // drop the cursor and its slice together, and replay in full.
    if step_offset > 0 && (step_offset..steps.len()).any(|at| replay::answers_cut_call(steps, at)) {
        (previous_id, step_offset) = (None, 0);
    }
    let mut turns = loop {
        match interaction_turns(steps, step_offset, &names, realm, model) {
            Ok(turns) if step_offset > 0 && turns.contents.is_empty() => {
                previous_id = None;
                step_offset = 0;
            }
            Ok(turns) => break turns,
            Err(message) => return encode_error(message),
        }
    };
    let blocks = PartitionedBlocks::of(request);
    let instructions = blocks.stable(|_| true).join("\n\n");
    let notes = blocks.notes().join("\n\n");
    if !notes.is_empty() {
        turns.add("user", interaction_text(&notes));
    }
    let mut text = format!(r#"{{"model":{},"input":"#, json!(model));
    text.push_str(&turns.render_with("content"));
    if !instructions.is_empty() {
        text.push_str(r#","system_instruction":"#);
        text.push_str(&json!(instructions).to_string());
    }
    let tools = list(&request["tools"]);
    // Interactions cannot enforce domain restrictions, so never send a filtered search unfiltered.
    let search = crate::web_search::active_for_request(Some(settings), tools)
        .is_some_and(|cfg| cfg.allowed_domains.is_empty() && cfg.blocked_domains.is_empty());
    if !tools.is_empty() || search {
        text.push_str(r#","tools":["#);
        for (at, tool) in tools.iter().enumerate() {
            if at > 0 {
                text.push(',');
            }
            let schema = match tool_schema(tool) {
                Ok(schema) => schema,
                Err(message) => return encode_error(message),
            };
            text.push_str(&format!(
                r#"{{"type":"function","name":{},"description":{},"parameters":{schema}}}"#,
                json!(string(&tool["name"])),
                json!(crate::tool_description(tool))
            ));
        }
        if search {
            if !tools.is_empty() {
                text.push(',');
            }
            text.push_str(r#"{"type":"google_search"}"#);
        }
        text.push(']');
    }
    if let Some(id) = previous_id {
        text.push_str(r#","previous_interaction_id":"#);
        text.push_str(&json!(id).to_string());
    }
    match interaction_generation_config(settings, tools, model) {
        Ok(Some(config)) => {
            text.push_str(r#","generation_config":"#);
            text.push_str(&config.to_string());
        }
        Ok(None) => {}
        Err(message) => return encode_error(message),
    }
    if settings["store"].as_bool() == Some(false) {
        text.push_str(r#","store":false"#);
    }
    text.push_str(r#","stream":true}"#);
    post(
        interactions_endpoint(base),
        "text/event-stream",
        Vec::new(),
        text,
    )
}

fn interaction_text(text: &str) -> String {
    format!(r#"{{"type":"text","text":{}}}"#, json!(text))
}

fn interaction_media(part: &Value) -> Result<String, &'static str> {
    let (media_type, uri, data) = media_fields(part)?;
    let kind = match media_type.split('/').next().unwrap_or_default() {
        "image" => "image",
        "audio" => "audio",
        "video" => "video",
        _ => "document",
    };
    let mut item = json!({ "type": kind, "mime_type": media_type });
    if !data.is_empty() {
        item["data"] = json!(data);
    } else if !uri.is_empty() {
        item["uri"] = json!(uri);
    } else {
        return Err("a media part has no data or URL");
    }
    Ok(item.to_string())
}

/// A reasoning part of this realm as a thought item: its signature, and its text as the summary.
fn interaction_thought(part: &Value, realm: &str, keep_opaque: bool) -> Option<String> {
    let (text, signature) = reasoning_fields(part, realm, keep_opaque)?;
    let mut item = String::from(r#"{"type":"thought""#);
    if let Some(signature) = signature {
        item.push_str(&format!(r#","signature":{}"#, json!(signature)));
    }
    if !text.is_empty() {
        item.push_str(&format!(r#","summary":[{}]"#, interaction_text(text)));
    }
    item.push('}');
    Some(item)
}

/// A replayed call as a function_call item, its arguments as written. The signature replays as it does on
/// the generateContent wire: on the first call of a batch only.
fn interaction_call(
    call: &Value,
    realm: &str,
    is_first_in_batch: bool,
    step_compacted: bool,
    model: &str,
    keep_opaque: bool,
) -> Result<String, &'static str> {
    let arguments = replayed_arguments(call)?;
    let mut item = String::from(r#"{"type":"function_call""#);
    let id = string(&call["id"]);
    if !id.is_empty() {
        item.push_str(&format!(r#","id":{}"#, json!(id)));
    }
    item.push_str(&format!(
        r#","name":{},"arguments":{arguments}"#,
        json!(string(&call["name"]))
    ));
    if is_first_in_batch
        && let Some(signature) =
            first_call_signature(call, realm, step_compacted, model, keep_opaque)
    {
        item.push_str(&format!(r#","signature":{}"#, json!(signature)));
    }
    item.push('}');
    Ok(item)
}

fn interaction_tool_result(
    step: &Value,
    names: &HashMap<String, String>,
    lifted: &mut Vec<String>,
    next_source: &mut usize,
) -> Result<String, &'static str> {
    let id = string(&step["toolCallId"]);
    let name = names
        .get(id)
        .ok_or("a tool result names no call in the steps")?;
    let result = result_text(
        step,
        lifted,
        next_source,
        interaction_text,
        interaction_media,
    )?;
    let mut item =
        json!({ "type": "function_result", "call_id": id, "name": name, "result": result });
    if result_failed(step) {
        item["is_error"] = json!(true);
    }
    Ok(item.to_string())
}

fn interaction_generation_config(
    settings: &Value,
    tools: &[Value],
    model: &str,
) -> Result<Option<Value>, String> {
    let mut config = serde_json::Map::new();
    if let Some((mode, forced)) = chosen_tool_mode(settings, tools) {
        let choice = match forced {
            Some(name) => json!({ "allowed_tools": { "mode": "any", "tools": [name] } }),
            None => json!(mode.to_ascii_lowercase()),
        };
        config.insert("tool_choice".into(), choice);
    }
    if let Some(temperature) = settings["temperature"].as_f64() {
        config.insert("temperature".into(), json!(temperature));
    }
    if let Some(max) = setting_int(&settings["max_output_tokens"])
        .or_else(|| setting_int(&settings["max_tokens"]))
        .filter(|max| *max > 0)
    {
        config.insert("max_output_tokens".into(), json!(max));
    }
    if let Some(level) = super::thinking::interactions_level(settings, model)? {
        config.insert("thinking_level".into(), json!(level));
    }
    Ok((!config.is_empty()).then_some(Value::Object(config)))
}
