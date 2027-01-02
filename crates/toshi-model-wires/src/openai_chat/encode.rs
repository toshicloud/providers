use serde_json::{Value, json};

use crate::common::{cache_retention_off, explicit_prompt_cache_key_override, is_rules_block};
use crate::reasoning_policy::{ReasoningPolicy, apply_reasoning_policy_for_field};
use crate::replay;
use crate::request::{PartitionedBlocks, encode_error, header, post};
use crate::types;

use super::*;

/// The endpoint's origin: its scheme and host in lower case, then its port when it isn't the scheme's default
/// (so `https://host` and `https://host:443` are one origin). Userinfo, path, query and fragment are never
/// part of it. `None` for an address with no
/// `http` or `https` scheme or no host.
pub fn origin(base_url: &str) -> Option<String> {
    let (scheme, rest) = base_url.trim().split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    let default = match scheme.as_str() {
        "http" => "80",
        "https" => "443",
        _ => return None,
    }
    .to_string();
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    // A WHATWG parser ends an http(s) authority at a backslash too, so this host and the one a request reaches
    // could differ: such an address has no origin, rather than a guess at the parser's reading.
    if authority.contains('\\') {
        return None;
    }
    let hostport = authority
        .rsplit_once('@')
        .map_or(authority, |(_, hostport)| hostport)
        .to_ascii_lowercase();
    // a bracketed IPv6 literal keeps its colons: the port is what follows the closing bracket
    let (host, port) = match hostport.strip_prefix('[') {
        Some(inner) => {
            let (address, tail) = inner.split_once(']')?;
            (
                format!("[{address}]"),
                if tail.is_empty() {
                    ""
                } else {
                    tail.strip_prefix(':')?
                },
            )
        }
        None => match hostport.split_once(':') {
            Some((host, port)) => (host.to_string(), port),
            None => (hostport.clone(), ""),
        },
    };
    // digits only: no sign, no space
    if !port.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port = if port.is_empty() {
        default.clone()
    } else {
        port.parse::<u16>().ok().filter(|&n| n != 0)?.to_string()
    };
    if host.is_empty() || host == "[]" || host.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    Some(if port == default {
        format!("{scheme}://{host}")
    } else {
        format!("{scheme}://{host}:{port}")
    })
}

/// The realm reasoning is replayed to: `wire` and the endpoint's origin.
pub(crate) fn realm_as(wire: &str, base_url: &str) -> Option<String> {
    origin(base_url).map(|origin| format!("{wire}@{origin}"))
}

/// The realm reasoning is replayed to: the wire and the endpoint's origin.
pub fn realm(base_url: &str) -> Option<String> {
    realm_as(WIRE, base_url)
}

/// Encode one model request into the provider's `POST .../chat/completions` request, or for a
/// `request.kind` of `embedding` into its `POST .../embeddings` one.
///
/// The caller adds the credential after this call; the wire never sees it and never sends
/// an `Authorization` header. `settings` maps the documented knobs: `thinking: false` (DeepSeek's
/// off switch), `temperature`, `top_p`, `max_tokens`/`max_output_tokens` and
/// `reasoning_effort`.
pub fn encode(request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
    if request.kind == EMBEDDING {
        return encode_embedding(request, base_url);
    }
    // Any other kind is a chat request.
    encode_as(CHAT, request, base_url)
}

/// The model kind this wire encodes besides chat: the oneof `embed` input, and an `embed` answer.
pub const EMBEDDING: &str = "embedding";

/// Encode one `embedding` model request into the provider's `POST .../embeddings` request.
///
/// The body is the model id and the `embed` input's `texts`, plus `dimensions` only when it is
/// above zero; `input_type` has no OpenAI field, so it goes nowhere. An embedding answer is one JSON
/// document, never a stream, so the body has no `stream` member and the headers are the chat encoder's
/// `content-type` with `accept: application/json` in place of its event stream. A request that can't be
/// sent is an in-band `EncodeResponse.error`, as every encode failure is.
fn encode_embedding(request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return encode_error("the provider's base_url is empty");
    }
    if origin(base).is_none() {
        return encode_error("the provider's base_url has no http or https origin");
    }
    let Some(types::ModelInput::Embed(embed)) = request.input.as_ref() else {
        return encode_error("a request of kind 'embedding' carries no 'embed' input");
    };
    if embed.texts.is_empty() {
        return encode_error("an 'embedding' request carries no texts");
    }
    let mut body = json!({
        "model": model_id(&request.model_ref),
        "input": &embed.texts,
    });
    if embed.dimensions > 0 {
        body["dimensions"] = json!(embed.dimensions);
    }
    let body = match serde_json::to_string(&body) {
        Ok(body) => body,
        Err(error) => return encode_error(format!("the request body doesn't encode: {error}")),
    };
    post(
        embeddings_endpoint(base),
        "application/json",
        Vec::new(),
        body,
    )
}

/// The reasoning policy a request gets when its settings don't name one:
/// [`ReasoningPolicy::EchoAllWhenToolsPresent`] for the DeepSeek provider and for a thinking model family that
/// requires its mid-turn reasoning back (DeepSeek, Kimi, QwQ, Qwen3 and Qwen thinking models), whoever hosts it.
/// With tools present it keeps every prior turn's `reasoning_content` too, so the conversation prefix stays
/// byte-stable across turns for the provider's KV cache and DeepSeek Thinking Mode gets no HTTP 400 for a missing
/// echo; without tools it strips `reasoning_content`. `settings.reasoning_policy = "retain_within_turn_tools"`
/// still selects the within-turn-only policy.
fn default_reasoning_policy(provider_id: &str, model: &str) -> Option<ReasoningPolicy> {
    let lower = model.to_ascii_lowercase();
    let thinking_family = lower.contains("deepseek")
        || lower.contains("kimi")
        || lower.contains("qwq")
        || lower.contains("qwen3")
        || (lower.contains("qwen") && lower.contains("thinking"));
    (provider_id.eq_ignore_ascii_case("deepseek") || thinking_family)
        .then_some(ReasoningPolicy::EchoAllWhenToolsPresent)
}

/// Encode one model request as `flavor`, whose own reasoning alone is replayed, in its own field,
/// applying [`ReasoningPolicy`] rules.
pub(crate) fn encode_as(
    flavor: Flavor,
    request: &types::ModelRequest,
    base_url: &str,
) -> types::EncodeResponse {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return encode_error("the provider's base_url is empty");
    }
    let request = match serde_json::to_value(request) {
        Ok(value) => value,
        Err(error) => return encode_error(format!("the request doesn't encode: {error}")),
    };
    let model_ref = request
        .get("modelRef")
        .and_then(Value::as_str)
        .unwrap_or("");
    let provider_id = model_ref
        .split_once('/')
        .map_or("", |(provider, _)| provider);
    let model = model_id(model_ref);
    let Some(realm) = realm_as(flavor.wire, base_url) else {
        return encode_error("the provider's base_url has no http or https origin");
    };
    let reasoning_field = flavor.reasoning;

    let tools: Vec<String> = request
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(tool_spec)
        .collect();
    let has_tools = !tools.is_empty();

    let mut messages = Vec::new();

    let blocks = PartitionedBlocks::of(&request);
    let system = blocks.stable(|block| !is_rules_block(block)).join("\n\n");
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    // The project rules follow the system message as a durable user message: never volatile, never dropped, so
    // the system prefix stays the same across repositories and the rules stay in the cached prefix.
    let project_rules = blocks.stable(is_rules_block).join("\n\n");
    if !project_rules.is_empty() {
        messages.push(json!({"role": "user", "content": format!("<project_rules>\n{project_rules}\n</project_rules>")}));
    }
    // A tool message takes only text, so each contiguous tool block's images are lifted into one user message
    // after the block, at the index noted here; it is spliced in only after the reasoning policy has run, so it
    // never reads to the policy as a new user turn.
    let mut tool_image_bridges: Vec<(usize, Vec<Value>)> = Vec::new();
    if let Some(steps) = request.get("steps").and_then(Value::as_array) {
        let mut lifted_tool_images = Vec::new();
        for (idx, step) in steps.iter().enumerate() {
            let is_tool = step_kind(step) == "TOOL";
            if is_tool {
                lifted_tool_images.extend(tool_image_parts(step));
            } else if !lifted_tool_images.is_empty() {
                tool_image_bridges.push((messages.len(), std::mem::take(&mut lifted_tool_images)));
            }
            if let Some(message) = step_message(steps, idx, step, &realm, reasoning_field) {
                messages.push(message);
            }
        }
        if !lifted_tool_images.is_empty() {
            tool_image_bridges.push((messages.len(), lifted_tool_images));
        }
    }
    // The reasoning policy reads the conversation's own last user message, so it runs before the
    // turn-local notes are appended: a trailing notes user message would otherwise make every
    // mid-turn tool pass look like a finished turn and strip its reasoning (busting the KV cache).
    let settings_policy = request
        .get("settings")
        .and_then(|s| s.get("reasoning_policy"))
        .and_then(Value::as_str)
        .and_then(ReasoningPolicy::parse);
    let effective_policy = settings_policy.or_else(|| default_reasoning_policy(provider_id, model));
    if let Some(policy) = effective_policy {
        apply_reasoning_policy_for_field(&mut messages, has_tools, policy, reasoning_field);
    }
    if flavor.wire == WIRE && is_mistral_target(provider_id, base) {
        fold_mistral_thinking(&mut messages, reasoning_field);
    }
    // Last first, so each noted index still points where its tool block ended.
    for (insert_at, images) in tool_image_bridges.into_iter().rev() {
        let mut content = Vec::with_capacity(images.len() + 1);
        content.push(json!({"type": "text", "text": "[Attached image(s) from tool result]"}));
        content.extend(images);
        messages.insert(insert_at, json!({"role": "user", "content": content}));
    }

    let notes = blocks.notes().join("\n\n");
    if !notes.is_empty() {
        messages.push(json!({"role": "user", "content": notes}));
    }

    let mut body = json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    if let Some(settings) = request
        .get("settings")
        .filter(|settings| settings.is_object())
    {
        if let Err(message) = reasoning::set_members(&mut body, settings, flavor.wire) {
            return encode_error(message);
        }
        for key in ["temperature", "top_p"] {
            if let Some(number) = settings.get(key).and_then(Value::as_f64) {
                body[key] = json!(number);
            }
        }
        if let Some(tokens) = settings
            .get("max_tokens")
            .and_then(int)
            .or_else(|| settings.get("max_output_tokens").and_then(int))
            .filter(|&tokens| tokens > 0)
        {
            body["max_tokens"] = json!(clamp_max_tokens_to_room(
                tokens, settings, &messages, &tools
            ));
        }
        if has_tools && let Some(choice) = settings.get("tool_choice").filter(|v| !v.is_null()) {
            body["tool_choice"] = chat_tool_choice(choice);
        }
        // `disable_prompt_cache_writes` keeps the key: a cache-safe fork still reads its parent's
        // warm cache. Only `cache_retention: "none"` turns the key off.
        if supports_prompt_cache_key(flavor, provider_id, base, settings)
            && !cache_retention_off(settings)
            && let Some(key) = settings
                .get("prompt_cache_key")
                .and_then(Value::as_str)
                .and_then(replay::clamp_prompt_cache_key)
        {
            body["prompt_cache_key"] = json!(key);
        }
    }
    let mut body = match serde_json::to_string(&body) {
        Ok(body) => body,
        Err(error) => return encode_error(format!("the request body doesn't encode: {error}")),
    };
    // The tools are written as text, after the body's other members: a schema's JSON text goes in
    // token for token, and a `Value` would sort its keys. `body` is an object's text with
    // members, so its last character is the closing brace.
    if has_tools {
        body.pop();
        body.push_str(",\"tools\":[");
        body.push_str(&tools.join(","));
        body.push_str("]}");
    }

    let affinity = session_affinity_id(&request["settings"]).map(|id| header("x-session-id", &id));
    let mut headers = affinity.into_iter().collect();
    if flavor.wire == WIRE {
        crate::xai::append_headers(&mut headers, provider_id, base, &request["settings"]);
    }
    post(endpoint(base), "text/event-stream", headers, body)
}

/// The session id sent as the `x-session-id` affinity header, so a server that routes by it
/// (Ollama, vLLM, SGLang fronts) keeps a session's passes on the replica that holds its KV cache.
/// Precedence: an explicit `prompt_cache_affinity_header` / `session_affinity_header` override;
/// then, when caching is not off, the clamped `prompt_cache_key` — so a parent and every
/// same-model child inheriting the root key share one replica affinity even though each carries
/// its own `session_id`; then `session_id` as the fallback when the key is absent or caching
/// is off. A value with a line break is never a header value, so it is skipped. The header is
/// sent to every server, including those that never get `prompt_cache_key` in the body.
fn session_affinity_id(settings: &Value) -> Option<String> {
    let usable = |id: &str| !id.is_empty() && !id.contains(['\r', '\n']);
    ["prompt_cache_affinity_header", "session_affinity_header"]
        .into_iter()
        .filter_map(|key| settings.get(key).and_then(Value::as_str))
        .map(str::trim)
        .find(|id| usable(id))
        .map(str::to_owned)
        .or_else(|| {
            if cache_retention_off(settings) {
                return None;
            }
            settings
                .get("prompt_cache_key")
                .and_then(Value::as_str)
                .and_then(replay::clamp_prompt_cache_key)
                .filter(|id| usable(id))
        })
        .or_else(|| {
            settings
                .get("session_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| usable(id))
                .map(str::to_owned)
        })
}

/// Whether an `openai-chat` target is Mistral's Chat Completions API (which rejects
/// `reasoning_content` with `422 extra_forbidden` and instead accepts structured `thinking` parts
/// inside `content`).
fn is_mistral_target(provider_id: &str, base_url: &str) -> bool {
    let provider = provider_id
        .split_once('@')
        .map_or(provider_id, |(provider, _)| provider);
    if provider.eq_ignore_ascii_case("mistral") {
        return true;
    }
    let Some((_, rest)) = base_url.trim().split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') || base_url.contains('\\') {
        return false;
    }
    origin(base_url).is_some_and(|origin| {
        let host = origin
            .split_once("://")
            .map_or(origin.as_str(), |(_, rest)| rest)
            .split(':')
            .next()
            .unwrap_or("");
        host == "mistral.ai" || host.ends_with(".mistral.ai")
    })
}

/// Move replayed assistant reasoning from `reasoning_field` into Mistral's native `content`
/// part array (`[{"type": "thinking", "thinking": [{"type": "text", "text": ...}]}, ...]`).
fn fold_mistral_thinking(messages: &mut [Value], reasoning_field: &str) {
    for message in messages {
        let Some(obj) = message.as_object_mut() else {
            continue;
        };
        if obj.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(reasoning) = obj.remove(reasoning_field) else {
            continue;
        };
        let Some(thought) = reasoning.as_str().filter(|text| !text.is_empty()) else {
            continue;
        };
        let mut parts = vec![json!({
            "type": "thinking",
            "thinking": [{"type": "text", "text": thought}],
        })];
        match obj.get("content") {
            Some(Value::String(text)) if !text.is_empty() => {
                parts.push(json!({"type": "text", "text": text}));
            }
            Some(Value::Array(existing)) => {
                parts.extend(existing.iter().cloned());
            }
            _ => {}
        }
        obj.insert("content".to_string(), Value::Array(parts));
    }
}

/// Whether an `openai-chat` target accepts OpenAI's `prompt_cache_key` parameter.
///
/// Many third-party OpenAI-compatible Chat Completions endpoints (DeepSeek, local runners, stubs)
/// reject or do not expect `prompt_cache_key`, so emit it only for OpenAI, Azure OpenAI, xAI or
/// when explicitly enabled via `compatibility.prompt_cache_key` / `supports_prompt_cache_key`.
fn supports_prompt_cache_key(
    flavor: Flavor,
    provider_id: &str,
    base_url: &str,
    settings: &Value,
) -> bool {
    if flavor.wire != WIRE {
        return false;
    }
    if let Some(explicit) = explicit_prompt_cache_key_override(settings) {
        return explicit;
    }
    if provider_id.eq_ignore_ascii_case("openai")
        || crate::xai::is_xai_target(provider_id, base_url)
    {
        return true;
    }
    origin(base_url).is_some_and(|origin| {
        let host = origin
            .split_once("://")
            .map_or(origin.as_str(), |(_, rest)| rest)
            .split(':')
            .next()
            .unwrap_or("");
        host == "api.openai.com" || host.ends_with(".openai.azure.com")
    })
}

/// Map a wire-neutral `settings.tool_choice` onto OpenAI Chat Completions' `tool_choice`.
fn chat_tool_choice(choice: &Value) -> Value {
    if let Some(name) = choice
        .as_str()
        .filter(|name| !matches!(*name, "auto" | "none" | "required"))
    {
        return json!({ "type": "function", "function": { "name": name } });
    }
    choice.clone()
}

/// Clamp `tokens` to the room a declared context window leaves, and only then.
///
/// With no positive `context_window` / `context_window_tokens`, the value passes through verbatim, however
/// large it is. With a window, the input is the declared `estimated_input_tokens` when there is one, or else a
/// conservative four-bytes-a-token estimate over the encoded messages and tools plus a small margin; when the
/// requested output doesn't fit in what is left, the room is the answer.
fn clamp_max_tokens_to_room(
    tokens: i64,
    settings: &Value,
    messages: &[Value],
    tools: &[String],
) -> i64 {
    let Some(window) = settings
        .get("context_window")
        .and_then(int)
        .or_else(|| settings.get("context_window_tokens").and_then(int))
        .filter(|&window| window > 0)
    else {
        return tokens;
    };
    let remaining = match settings
        .get("estimated_input_tokens")
        .and_then(int)
        .filter(|&n| n >= 0)
    {
        Some(estimated) => window.saturating_sub(estimated),
        None => {
            let input_bytes = serde_json::to_string(messages).map_or(0, |text| text.len()) as i64
                + tools.iter().map(|tool| tool.len() as i64).sum::<i64>();
            let estimated = input_bytes / 4;
            let margin = 1_024_i64.min(window / 16);
            window.saturating_sub(estimated.saturating_add(margin))
        }
    };
    if remaining > 0 && tokens > remaining {
        remaining
    } else {
        tokens
    }
}

/// One tool as the provider reads it, as JSON. The members stand in the order a `Value` writes
/// them, and `parameters` is the schema's own text. A tool with no schema, or with a text
/// that isn't a JSON object, takes no arguments.
fn tool_spec(tool: &Value) -> String {
    let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
    let description = crate::tool_description(tool);
    let parameters = tool
        .get("inputSchema")
        .and_then(Value::as_str)
        .filter(|text| matches!(serde_json::from_str::<Value>(text), Ok(Value::Object(_))))
        .unwrap_or("{\"properties\":{},\"type\":\"object\"}");
    let description = match description.as_str() {
        "" => String::new(),
        description => format!("\"description\":{},", json!(description)),
    };
    format!(
        "{{\"function\":{{{description}\"name\":{},\"parameters\":{parameters}}},\"type\":\"function\"}}",
        json!(name)
    )
}
