//! Encode Responses text, media and tool result parts.

use serde_json::{Value, json};

use super::{list, string, text_content};
use crate::openai_chat::{format_diff_part, text_parts};
use crate::request::lifted_media;
use crate::untrusted;

/// A text part's text, or a non-empty diff part's diff capped by [`format_diff_part`]; `None` for an empty
/// diff or any other part.
pub(super) fn part_body(part: &Value) -> Option<String> {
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
pub(super) fn sourced_value(part: &Value, text: String, next: &mut usize) -> String {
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

pub(super) fn media(part: &Value) -> Result<Value, &'static str> {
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

pub(super) fn tool_result(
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
