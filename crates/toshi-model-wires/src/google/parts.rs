//! Request parts: the endpoint, text and media, calls, tool results, tools, and the generation and thinking
//! config.

use super::{list, setting_int, string};

use std::collections::HashMap;

use crate::anthropic_messages::replayed;
use crate::events::{BadArguments, call_arguments_object};
use crate::json_text;
use crate::openai_chat::model_id;
use crate::replay;
use crate::request::{is_media_part, lifted_media, text_part_body};
use crate::untrusted;
use serde_json::{Value, json};

pub(super) fn endpoint(base: &str, model: &str) -> String {
    if base.contains(":streamGenerateContent") {
        base.to_string()
    } else {
        format!("{base}/models/{model}:streamGenerateContent?alt=sse")
    }
}

pub(super) fn text_part(text: &str) -> String {
    format!("{{\"text\":{}}}", json!(text))
}

pub(super) fn sourced_body(part: &Value, body: &str, next: &mut usize) -> String {
    let source = &part["source"];
    if !source.is_object() {
        return body.to_owned();
    }
    *next += 1;
    format!(
        "{}\n\n{}",
        untrusted::said(source, body),
        untrusted::numbered_entry(source, *next)
    )
}

/// A media part's type, uri and base64 data, the data an inline image's or a `data:` uri's, empty when it has none.
pub(super) fn media_fields(part: &Value) -> Result<(&str, &str, &str), &'static str> {
    let image = &part["image"];
    let blob = &part["blob"];
    let (media_type, uri, data) = if image.is_object() {
        (string(&image["mediaType"]), "", string(&image["data"]))
    } else if blob.is_object() {
        (string(&blob["mediaType"]), string(&blob["uri"]), "")
    } else {
        return Err("a part has no form in the Gemini API");
    };
    let data = if data.is_empty() {
        uri.strip_prefix("data:")
            .and_then(|uri| uri.split_once(";base64,"))
            .map_or("", |(_, data)| data)
    } else {
        data
    };
    Ok((media_type, uri, data))
}

pub(super) fn media_part(part: &Value) -> Result<String, &'static str> {
    let (media_type, _, data) = media_fields(part)?;
    if data.is_empty() {
        return Err("a media part has no inline data");
    }
    Ok(format!(
        r#"{{"inlineData":{{"mimeType":{},"data":{}}}}}"#,
        json!(media_type),
        json!(data)
    ))
}

pub(super) fn call_names(steps: &[Value]) -> HashMap<String, String> {
    let mut names = HashMap::new();
    for step in steps {
        for call in list(&step["toolCalls"]) {
            let id = string(&call["id"]);
            if !id.is_empty() {
                names
                    .entry(id.to_string())
                    .or_insert_with(|| string(&call["name"]).to_string());
            }
        }
    }
    names
}

pub(super) fn reasoning_fields<'a>(
    part: &'a Value,
    realm: &str,
    keep_opaque: bool,
) -> Option<(&'a str, Option<String>)> {
    let reasoning = &part["reasoning"];
    if reasoning["realm"].as_str() != Some(realm) {
        return None;
    }
    let text = string(&reasoning["text"]);
    if !keep_opaque {
        return (!text.is_empty()).then_some((text, None));
    }
    let opaque = string(&reasoning["opaque"]);
    let signature = if opaque.is_empty() {
        None
    } else {
        Some(replayed(opaque)?)
    };
    Some((text, signature))
}

pub(super) fn reasoning_part(part: &Value, realm: &str, keep_opaque: bool) -> Option<String> {
    let (text, signature) = reasoning_fields(part, realm, keep_opaque)?;
    let mut part = format!(r#"{{"text":{},"thought":true"#, json!(text));
    if let Some(signature) = signature {
        part.push_str(&format!(r#","thoughtSignature":{}"#, json!(signature)));
    }
    part.push('}');
    Some(part)
}

pub(super) fn first_call_signature(
    call: &Value,
    realm: &str,
    step_compacted: bool,
    model: &str,
    keep_opaque: bool,
) -> Option<String> {
    let call_realm = call["realm"].as_str().unwrap_or_default();
    let compacted = step_compacted || call["compacted"].as_bool().unwrap_or(false);
    let signature = if keep_opaque && call_realm == realm {
        let opaque = string(&call["opaque"]);
        (!opaque.is_empty()).then(|| replayed(opaque)).flatten()
    } else {
        None
    };
    signature.or_else(|| {
        let cross_model = !call_realm.is_empty() && call_realm != realm;
        (cross_model || uses_thinking_level(model) || compacted)
            .then(|| replay::GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR.to_string())
    })
}

/// A replayed call's arguments, as the model wrote them.
pub(super) fn replayed_arguments(call: &Value) -> Result<String, &'static str> {
    call_arguments_object(string(&call["arguments"])).map_err(BadArguments::message)
}

pub(super) fn call_part(
    call: &Value,
    realm: &str,
    is_first_in_batch: bool,
    step_compacted: bool,
    model: &str,
    keep_opaque: bool,
) -> Result<String, &'static str> {
    let arguments = replayed_arguments(call)?;
    let mut part = String::from(r#"{"functionCall":{"#);
    let id = string(&call["id"]);
    if !id.is_empty() {
        part.push_str(&format!(r#""id":{},"#, json!(id)));
    }
    part.push_str(&format!(
        r#""name":{},"args":{}"#,
        json!(string(&call["name"])),
        arguments
    ));
    part.push('}');
    // Replay thoughtSignature strictly on the FIRST functionCall in a parallel batch; never copy
    // to sibling functionCall parts.
    if is_first_in_batch
        && let Some(signature) =
            first_call_signature(call, realm, step_compacted, model, keep_opaque)
    {
        part.push_str(&format!(r#","thoughtSignature":{}"#, json!(signature)));
    }
    part.push('}');
    Ok(part)
}

/// A tool result's text, each media part's stand-in in its place. The media goes to `lifted` under its label, both
/// written as the request's form writes them: `text` and `media`.
pub(super) fn result_text(
    step: &Value,
    lifted: &mut Vec<String>,
    next_source: &mut usize,
    text: fn(&str) -> String,
    media: fn(&Value) -> Result<String, &'static str>,
) -> Result<String, &'static str> {
    let mut texts = Vec::new();
    for part in list(&step["parts"]) {
        if part["reasoning"].is_object() {
            continue;
        }
        if is_media_part(part) {
            let item = media(part)?;
            let (label, stand_in) = lifted_media(part, string(&step["toolCallId"]));
            texts.push(stand_in);
            lifted.push(text(&label));
            lifted.push(item);
        } else if let Some(body) = text_part_body(part) {
            texts.push(sourced_body(part, &body, next_source));
        }
    }
    Ok(texts.join("\n"))
}

pub(super) fn result_failed(step: &Value) -> bool {
    !matches!(string(&step["status"]), "" | "TASK_STATE_SUCCEEDED")
}

pub(super) fn tool_result(
    step: &Value,
    names: &HashMap<String, String>,
    lifted: &mut Vec<String>,
    next_source: &mut usize,
) -> Result<String, &'static str> {
    let id = string(&step["toolCallId"]);
    let name = names
        .get(id)
        .ok_or("a tool result names no call in the steps")?;
    let result = result_text(step, lifted, next_source, text_part, media_part)?;
    let field = if result_failed(step) {
        "error"
    } else {
        "output"
    };
    let mut part = format!(r#"{{"functionResponse":{{"name":{},"#, json!(name));
    if !id.is_empty() {
        part.push_str(&format!(r#""id":{},"#, json!(id)));
    }
    part.push_str(r#""response":{"#);
    part.push_str(&json!(field).to_string());
    part.push(':');
    part.push_str(&json!(result).to_string());
    part.push_str("}}}");
    Ok(part)
}

/// A tool's input schema as JSON text, its keys in the order given.
pub(super) fn tool_schema(tool: &Value) -> Result<String, &'static str> {
    let schema = tool["inputSchema"]
        .as_str()
        .filter(|schema| !schema.is_empty())
        .unwrap_or("{}");
    json_text::write(schema)
        .filter(|schema| schema.starts_with('{'))
        .ok_or("a tool's input schema isn't a JSON object")
}

pub(super) fn tool_spec(tool: &Value) -> Result<String, &'static str> {
    let schema = tool_schema(tool)?;
    Ok(format!(
        r#"{{"name":{},"description":{},"parametersJsonSchema":{schema}}}"#,
        json!(string(&tool["name"])),
        json!(crate::tool_description(tool))
    ))
}

pub(super) fn tool_config(settings: &Value, tools: &[Value]) -> Option<String> {
    let (mode, forced) = chosen_tool_mode(settings, tools)?;
    let mut config = format!(r#"{{"functionCallingConfig":{{"mode":"{mode}""#);
    if let Some(name) = forced {
        config.push_str(&format!(r#","allowedFunctionNames":[{}]"#, json!(name)));
    }
    config.push_str("}}");
    Some(config)
}

/// The request's `tool_choice` as a mode and, when it forces one tool, that tool's name. `None` when it
/// chooses nothing or the request declares no tool.
pub(super) fn chosen_tool_mode<'a>(
    settings: &'a Value,
    tools: &[Value],
) -> Option<(&'static str, Option<&'a str>)> {
    let choice = settings
        .get("tool_choice")
        .filter(|choice| !choice.is_null())?;
    if tools.is_empty() {
        return None;
    }
    let name = choice
        .as_str()
        .filter(|name| !matches!(*name, "" | "auto" | "none" | "required" | "any"))
        .or_else(|| choice["function"]["name"].as_str())
        .or_else(|| choice["name"].as_str());
    let mode = match choice.as_str() {
        Some("none") => "NONE",
        Some("required" | "any") => "ANY",
        Some(name) if !name.is_empty() && name != "auto" => "ANY",
        _ if name.is_some() => "ANY",
        _ => "AUTO",
    };
    Some((mode, name.filter(|_| mode == "ANY")))
}

pub(super) fn generation_config_for_model(
    settings: &Value,
    model: &str,
) -> Result<Option<String>, String> {
    let mut members = Vec::new();
    if let Some(max) = setting_int(&settings["max_tokens"])
        .or_else(|| setting_int(&settings["max_output_tokens"]))
        .filter(|max| *max > 0)
    {
        members.push(format!(r#""maxOutputTokens":{max}"#));
    }
    if let Some(temperature) = settings["temperature"].as_f64() {
        members.push(format!(r#""temperature":{}"#, json!(temperature)));
    }
    if let Some(top_p) = settings["top_p"].as_f64() {
        members.push(format!(r#""topP":{}"#, json!(top_p)));
    }
    if let Some(thinking) = super::thinking::config(settings, model)? {
        members.push(format!(r#""thinkingConfig":{thinking}"#));
    }
    Ok((!members.is_empty()).then(|| format!("{{{}}}", members.join(","))))
}

/// Whether the model's family takes a thinking level, for a model nothing else says it of.
pub fn uses_thinking_level(model: &str) -> bool {
    let m = model_id(model).to_ascii_lowercase();
    let m = m.strip_prefix("models/").unwrap_or(&m);
    m.starts_with("gemini-3") || m.starts_with("gemini-4")
}

pub(super) fn supports_minimal_thinking_level(model: &str) -> bool {
    let m = model_id(model).to_ascii_lowercase();
    let m = m.strip_prefix("models/").unwrap_or(&m);
    m.starts_with("gemini-3") && m.contains("flash")
}
