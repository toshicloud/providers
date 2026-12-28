//! Opt-in tool loading, context compaction and WebSocket steering for Responses.

use serde_json::{Value, json};

use super::{custom_tools, list, string, tool_spec};
use crate::common::reasoning;
use crate::types;

// Compaction and verbatim reasoning share the opaque carrier with legacy decoded bytes.
const COMPACTION_OPAQUE_PREFIX: &[u8] = b"\0toshi:responses:compaction:v1\0";
const VERBATIM_REASONING_OPAQUE_PREFIX: &[u8] = b"\0toshi:responses:encrypted:v1\0";

pub(super) fn encode_opaque_encrypted_content(raw: &str) -> Vec<u8> {
    if raw.is_empty() || !crate::opaque_budget::within_item_budget(raw.len()) {
        return Vec::new();
    }
    // Keep the legacy representation only if replay is lossless and unambiguous.
    if let Some(bytes) = super::unbase64(raw)
        && !bytes.starts_with(VERBATIM_REASONING_OPAQUE_PREFIX)
        && !bytes.starts_with(COMPACTION_OPAQUE_PREFIX)
        && super::encode::base64_url(&bytes) == raw
    {
        return bytes;
    }
    [VERBATIM_REASONING_OPAQUE_PREFIX, raw.as_bytes()].concat()
}

pub(super) fn decode_opaque_encrypted_content(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() || bytes.starts_with(COMPACTION_OPAQUE_PREFIX) {
        return None;
    }
    if let Some(raw) = bytes.strip_prefix(VERBATIM_REASONING_OPAQUE_PREFIX) {
        return str::from_utf8(raw)
            .ok()
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
    Some(super::encode::base64_url(bytes))
}

pub(super) fn reasoning_item_event(item: &Value, realm: &str) -> types::ModelEvent {
    let opaque = encode_opaque_encrypted_content(string(&item["encrypted_content"]));
    let join = |parts| {
        list(parts)
            .iter()
            .map(|part| string(&part["text"]))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let summary = join(&item["summary"]);
    let text = if summary.is_empty() {
        join(&item["content"])
    } else {
        summary.clone()
    };
    let mut event = reasoning(text, realm, opaque);
    if let types::ModelEvent::Reasoning(part) = &mut event {
        part.summary = summary;
    }
    event
}

pub(super) fn defer_loading_enabled(settings: &Value) -> bool {
    settings["defer_loading"].as_bool() == Some(true)
}

pub(super) fn is_deferred_tool(tool: &Value) -> bool {
    tool["deferred"].as_bool() == Some(true)
        || tool["defer_loading"].as_bool() == Some(true)
        || tool["deferLoading"].as_bool() == Some(true)
        || tool["exposure"].as_str() == Some("EXPOSURE_DEFERRED")
}

pub(super) fn has_tool_search_declared(tools: &[Value]) -> bool {
    tools
        .iter()
        .any(|tool| tool["name"] == "tool_search" || tool["type"] == "tool_search")
}

pub(super) fn append_tools(
    body: &mut String,
    tools: &[Value],
    settings: &Value,
    custom: Option<&str>,
) -> Result<(), &'static str> {
    let enabled = defer_loading_enabled(settings);
    let mut emitted_deferred_tool = false;
    for (at, tool) in tools.iter().enumerate() {
        if at != 0 {
            body.push(',');
        }
        if custom == Some(string(&tool["name"])) {
            body.push_str(&custom_tools::run_code_tool_json(tool));
            continue;
        }
        body.push_str(&tool_spec(tool, settings)?);
        if enabled && is_deferred_tool(tool) {
            // Extend the function object without reserializing its schema.
            body.pop();
            body.push_str(r#","defer_loading":true}"#);
            emitted_deferred_tool = true;
        }
    }
    if emitted_deferred_tool && !has_tool_search_declared(tools) {
        body.push_str(r#",{"type":"tool_search"}"#);
    }
    Ok(())
}

pub(super) fn parse_context_management(settings: &Value) -> Option<Value> {
    let mut value = settings.get("context_management")?.clone();
    let entries = value.as_array_mut()?;
    if entries.is_empty() {
        return None;
    }
    for entry in entries {
        if entry.get("type")?.as_str() != Some("compaction") {
            return None;
        }
        if let Some(threshold) = entry.get_mut("compact_threshold") {
            if let Some(integer) = threshold.as_u64() {
                if integer == 0 {
                    return None;
                }
                continue;
            }
            // A caller may hold even whole numbers as doubles.
            let number = threshold.as_f64()?;
            if number <= 0.0 || number >= u64::MAX as f64 || number.fract() != 0.0 {
                return None;
            }
            *threshold = Value::from(number as u64);
        }
    }
    Some(value)
}

pub(super) fn compaction_event(item: &Value, realm: &str) -> Option<types::ModelEvent> {
    let encrypted = string(&item["encrypted_content"]);
    let summary = string(&item["summary"]);
    if encrypted.is_empty() && summary.is_empty() {
        return None;
    }
    let opaque = if encrypted.is_empty() {
        Vec::new()
    } else {
        [COMPACTION_OPAQUE_PREFIX, encrypted.as_bytes()].concat()
    };
    let mut event = reasoning(summary.to_owned(), realm, opaque);
    if let types::ModelEvent::Reasoning(part) = &mut event {
        part.summary = summary.to_owned();
    }
    Some(event)
}

pub(super) fn replay_compaction_item(opaque: &[u8]) -> Option<Value> {
    let content = str::from_utf8(opaque.strip_prefix(COMPACTION_OPAQUE_PREFIX)?).ok()?;
    if content.is_empty() {
        return None;
    }
    Some(json!({"type": "compaction", "encrypted_content": content}))
}

/// Build a WebSocket steer event for an active response.
pub fn encode_steer_frame(response_id: &str, input: &[Value]) -> Result<Value, &'static str> {
    let response_id = response_id.trim();
    if response_id.is_empty() {
        return Err("response.steer requires a non-blank response_id");
    }
    if input.is_empty() {
        return Err("response.steer requires at least one input item");
    }
    Ok(json!({"type": "response.steer", "response_id": response_id, "input": input}))
}
