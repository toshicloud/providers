//! Sign in with ChatGPT (SIWC) on the Responses wire: the subscription backend takes a narrower request
//! than the public API. Neither transport stores responses, but a WebSocket can continue a response
//! on the same connection. HTTP SSE always sends the full input.

use std::borrow::Cow;

use serde_json::{Value, json};

use crate::types;

/// The top-level request members a SIWC backend refuses.
pub(crate) const DISALLOWED_PARAMS: &[&str] = &[
    "image",
    "max_output_tokens",
    "max_tool_calls",
    "temperature",
    "top_p",
    "top_logprobs",
    "metadata",
    "truncation",
    "prompt_cache_retention",
    "background",
    "conversation",
    "moderation",
    "multi_agent",
    "prompt",
    "safety_identifier",
    "user",
];

/// `prompt_cache_options` members that set a retention, which SIWC refuses with the rest.
const RETENTION_OPTIONS: &[&str] = &["ttl", "retention", "prompt_cache_retention"];

/// Whether the settings ask for a SIWC request: the `chatgpt` auth type, the `subscription` plan or `siwc: true`.
pub(crate) fn is_siwc(settings: &Value) -> bool {
    settings.get("auth_type").and_then(Value::as_str) == Some("chatgpt")
        || settings.get("plan").and_then(Value::as_str) == Some("subscription")
        || settings.get("siwc").and_then(Value::as_bool) == Some(true)
}

/// Strips any nested `prompt_cache_breakpoint` fields from an `input` array's items and their
/// `content` blocks, returning whether any field was removed.
fn strip_input_breakpoints(input: &mut Value) -> bool {
    let Some(items) = input.as_array_mut() else {
        return false;
    };
    let mut removed = false;
    for item in items {
        if let Some(obj) = item.as_object_mut() {
            removed |= obj.remove("prompt_cache_breakpoint").is_some();
            if let Some(content) = obj.get_mut("content").and_then(Value::as_array_mut) {
                for part in content {
                    if let Some(part_obj) = part.as_object_mut() {
                        removed |= part_obj.remove("prompt_cache_breakpoint").is_some();
                    }
                }
            }
        }
    }
    removed
}

/// Only a WebSocket event can continue a response, and only HTTP takes `stream`.
pub(super) fn enforce(body: &mut Value) {
    let Some(map) = body.as_object_mut() else {
        return;
    };
    for key in DISALLOWED_PARAMS {
        map.remove(*key);
    }
    map.remove("comparison_response_id");
    if let Some(options) = map
        .get_mut("prompt_cache_options")
        .and_then(Value::as_object_mut)
    {
        for key in RETENTION_OPTIONS {
            options.remove(*key);
        }
        if options.is_empty() {
            map.remove("prompt_cache_options");
        }
    }
    if let Some(input) = map.get_mut("input") {
        strip_input_breakpoints(input);
    }
    map.insert("store".into(), json!(false));
    if map.get("type").and_then(Value::as_str) == Some("response.create") {
        map.remove("stream");
    } else {
        map.remove("previous_response_id");
        map.insert("stream".into(), json!(true));
    }
}

/// Restore the SIWC shape of an HTTP body or WebSocket event after a provider or model `body` overlay.
///
/// The body's own text is kept: a body that already complies is left untouched, and one that doesn't is
/// rewritten member by member, each kept member copied as written, so the wire's `tools` keep their schemas'
/// key order. A body that isn't one JSON object is left as it is.
pub fn sanitize_http_body(request: &mut types::HttpRequest) {
    let Ok(text) = std::str::from_utf8(&request.body) else {
        return;
    };
    // The type can come last. Scan borrowed members first; only allocate a new body for a rewrite.
    let mut ws_frame = false;
    let mut store = false;
    let mut stream = false;
    let mut previous = false;
    let mut stream_id = false;
    let mut compliant = true;
    let Some(()) = visit_members(text, |key, value| match key {
        "type" => ws_frame |= decoded_string(value).as_deref() == Some("response.create"),
        "stream_id" => stream_id = true,
        "store" => {
            store = true;
            compliant &= value == "false";
        }
        "stream" => {
            stream = true;
            compliant &= value == "true";
        }
        "previous_response_id" => previous = true,
        "comparison_response_id" => compliant = false,
        "prompt_cache_options" => compliant &= options_clean(value),
        "input" => compliant &= input_clean(value),
        other => compliant &= !DISALLOWED_PARAMS.contains(&other),
    }) else {
        return;
    };
    // The URL scheme decides the transport: a body overlay cannot turn an HTTP SSE
    // request into a WebSocket frame by injecting a `response.create` type. Only an
    // unknown scheme (e.g. a bare body in tests) falls back to the body's own type.
    let websocket = match super::scheme(&request.url).as_deref() {
        Some("ws" | "wss") => true,
        Some("http" | "https") => false,
        _ => ws_frame,
    };
    if !websocket {
        compliant &= !ws_frame && !stream_id;
    }
    let transport_clean = if websocket {
        !stream
    } else {
        stream && !previous
    };
    if compliant && store && transport_clean {
        return;
    }
    let mut out = String::from("{");
    let mut push = |key: &str, value: &str| {
        if out.len() > 1 {
            out.push(',');
        }
        out.push_str(&json!(key).to_string());
        out.push(':');
        out.push_str(value);
    };
    let Some(()) = visit_members(text, |key, value| match key {
        "store" | "stream" | "comparison_response_id" => {}
        "previous_response_id" if !websocket => {}
        "stream_id" if !websocket => {}
        "type" if !websocket && decoded_string(value).as_deref() == Some("response.create") => {}
        other if DISALLOWED_PARAMS.contains(&other) => {}
        "prompt_cache_options" => {
            let Ok(Value::Object(mut options)) = serde_json::from_str::<Value>(value) else {
                return;
            };
            for name in RETENTION_OPTIONS {
                options.remove(*name);
            }
            if !options.is_empty() {
                push(key, &Value::Object(options).to_string());
            }
        }
        "input" if !input_clean(value) => {
            if let Ok(mut input) = serde_json::from_str::<Value>(value) {
                strip_input_breakpoints(&mut input);
                push(key, &input.to_string());
            } else {
                push(key, value);
            }
        }
        _ => push(key, value),
    }) else {
        return;
    };
    push("store", "false");
    if !websocket {
        push("stream", "true");
    }
    out.push('}');
    request.body = out.into_bytes();
}

/// Whether a `prompt_cache_options` value sets no retention.
fn options_clean(text: &str) -> bool {
    let mut clean = true;
    visit_members(text, |key, _| clean &= !RETENTION_OPTIONS.contains(&key)).is_none() || clean
}

/// Whether an `input` array carries no nested `prompt_cache_breakpoint` object keys.
fn input_clean(text: &str) -> bool {
    if !text.contains("prompt_cache_breakpoint") {
        return true;
    }
    serde_json::from_str::<Value>(text)
        .map_or(true, |mut input| !strip_input_breakpoints(&mut input))
}

/// Borrow ordinary wire strings; only escaped strings need decoding into an owned buffer.
fn decoded_string(text: &str) -> Option<Cow<'_, str>> {
    serde_json::from_str::<&str>(text)
        .map(Cow::Borrowed)
        .or_else(|_| serde_json::from_str::<String>(text).map(Cow::Owned))
        .ok()
}

/// Visit the top-level members of `text`: each key, decoded, and its value's own text. `None` when
/// `text` isn't exactly one JSON object.
fn visit_members(text: &str, mut visit: impl FnMut(&str, &str)) -> Option<()> {
    let bytes = text.as_bytes();
    let mut at = skip_space(bytes, 0);
    if bytes.get(at) != Some(&b'{') {
        return None;
    }
    at = skip_space(bytes, at + 1);
    if bytes.get(at) == Some(&b'}') {
        return (skip_space(bytes, at + 1) == bytes.len()).then_some(());
    }
    loop {
        if bytes.get(at) != Some(&b'"') {
            return None;
        }
        let key_end = string_end(bytes, at)?;
        let key = decoded_string(&text[at..key_end])?;
        at = skip_space(bytes, key_end);
        if bytes.get(at) != Some(&b':') {
            return None;
        }
        at = skip_space(bytes, at + 1);
        let start = at;
        let mut depth = 0usize;
        loop {
            match *bytes.get(at)? {
                b'"' => {
                    at = string_end(bytes, at)?;
                    continue;
                }
                b'{' | b'[' => depth += 1,
                b'}' | b']' if depth == 0 => break,
                b'}' | b']' => depth -= 1,
                b',' if depth == 0 => break,
                _ => {}
            }
            at += 1;
        }
        visit(&key, text[start..at].trim_end());
        match bytes[at] {
            b',' => at = skip_space(bytes, at + 1),
            b'}' => return (skip_space(bytes, at + 1) == bytes.len()).then_some(()),
            _ => return None,
        }
    }
}

fn skip_space(bytes: &[u8], mut at: usize) -> usize {
    while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
        at += 1;
    }
    at
}

/// The index just past the string literal that opens at `at`.
fn string_end(bytes: &[u8], at: usize) -> Option<usize> {
    let mut i = at + 1;
    while let Some(&byte) = bytes.get(i) {
        match byte {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}
