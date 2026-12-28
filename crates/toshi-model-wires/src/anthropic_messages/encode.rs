//! The Messages request: system and conversation blocks, tools, cache_control breakpoints, the thinking
//! budget, and the endpoint.

use super::blocks::{
    StepEncodeOpts, anthropic_tool_choice, deferred_tool_placeholder_spec, inline_tool_updates,
    is_deferred_tool, mark_cache_with, mark_conversation_breakpoints_with, push_merged,
    step_message, tool_spec_with,
};
use super::decode::setting_int;
use super::{ANTHROPIC_VERSION, WIRE, context_mgmt, thinking};

use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

use crate::openai_chat;
use crate::openai_chat::{model_id, step_kind};
use crate::request::{PartitionedBlocks, encode_error, header, post};
use crate::types;
use crate::{opaque_budget, replay};

/// Whether a request's settings ask for automatic prompt caching (`prompt_cache_mode: "automatic"` or
/// `automatic_caching: true`) in place of explicit per-block breakpoints.
pub(super) fn automatic_caching(settings: Option<&Value>) -> bool {
    settings.is_some_and(|settings| {
        settings.get("prompt_cache_mode").and_then(Value::as_str) == Some("automatic")
            || settings.get("automatic_caching").and_then(Value::as_bool) == Some(true)
    })
}

/// The realm this wire tags reasoning with: the wire id and the endpoint's origin.
pub fn realm(base_url: &str) -> Option<String> {
    openai_chat::origin(base_url).map(|origin| format!("{WIRE}@{origin}"))
}

/// Checks that every preserved thinking block in a request body's messages can be replayed: each
/// `thinking` block carries a non-empty `signature` and each `redacted_thinking` block non-empty `data`.
/// The error names the first block that can't.
pub fn validate_preserved_thinking_blocks(body: &Value) -> Result<(), String> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    for (message_index, message) in messages.iter().enumerate() {
        let blocks = message
            .get("content")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        for (block_index, block) in blocks.iter().enumerate() {
            let non_empty = |key: &str| {
                block
                    .get(key)
                    .and_then(Value::as_str)
                    .is_some_and(|value| !value.is_empty())
            };
            match block.get("type").and_then(Value::as_str) {
                Some("thinking") if !non_empty("signature") => {
                    return Err(format!(
                        "messages[{message_index}].content[{block_index}]: a thinking block has no signature"
                    ));
                }
                Some("redacted_thinking") if !non_empty("data") => {
                    return Err(format!(
                        "messages[{message_index}].content[{block_index}]: a redacted_thinking block has no data"
                    ));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// The Messages API endpoint for a provider base_url: `/v1/messages` under it, `/messages` when it already ends
/// in `/v1`, and untouched when it already names `/v1/messages`.
pub(super) fn endpoint(base_url: &str) -> String {
    if base_url.ends_with("/v1/messages") {
        base_url.to_string()
    } else if base_url.ends_with("/v1") {
        format!("{base_url}/messages")
    } else {
        format!("{base_url}/v1/messages")
    }
}

/// Prompt-cache retention policy for `cache_control` breakpoints on Anthropic requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheRetention {
    /// Default 5-minute ephemeral cache: `{"type": "ephemeral"}`.
    #[default]
    Short,
    /// Extended 1-hour ephemeral cache: `{"type": "ephemeral", "ttl": "1h"}`.
    Long,
    /// Suppress all `cache_control` breakpoints (for one-shot calls such as titlers/summaries).
    None,
}

impl CacheRetention {
    fn from_settings(settings: Option<&Value>, model: &str, base_url: &str) -> Self {
        let Some(settings) = settings else {
            return Self::Short;
        };
        if settings
            .get("disable_prompt_cache_writes")
            .and_then(Value::as_bool)
            == Some(true)
        {
            return Self::None;
        }
        let setting = |snake: &str, camel: &str| {
            settings
                .get(snake)
                .or_else(|| settings.get(camel))
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
        };
        let ttl = |snake: &str, camel: &str| match setting(snake, camel).as_deref() {
            Some("5m") => Some(Self::Short),
            Some("1h") => Some(Self::Long),
            _ => None,
        };
        let raw = setting("cache_retention", "cacheRetention");
        if matches!(raw.as_deref(), Some("none" | "off" | "disabled")) {
            return Self::None;
        }
        // Turn cadence, not session kind: a machine-paced run sends its turns back to back and ends
        // soon, so a 1h write would cost twice the 5m one for no later hit.
        let machine_paced = settings
            .get("machine_paced")
            .or_else(|| settings.get("machinePaced"))
            .and_then(Value::as_bool)
            == Some(true)
            || matches!(
                setting("turn_pacing", "turnPacing").as_deref(),
                Some("machine" | "machine_paced")
            );
        let mut parsed = if machine_paced {
            ttl(
                "machine_paced_prompt_cache_ttl",
                "machinePacedPromptCacheTtl",
            )
            .unwrap_or(Self::Short)
        } else {
            match raw.as_deref() {
                Some("long" | "1h") => Self::Long,
                Some("short" | "5m") => Self::Short,
                _ => ttl("prompt_cache_ttl", "promptCacheTtl").unwrap_or_else(|| {
                    if setting("cache_ttl", "cacheTtl").as_deref() == Some("1h")
                        || settings
                            .get("extended_prompt_cache_retention")
                            .and_then(Value::as_bool)
                            == Some(true)
                    {
                        Self::Long
                    } else {
                        Self::Short
                    }
                }),
            }
        };
        // Legacy Claude 3.5 models on Bedrock do not support 1h TTL; downgrade cleanly to 5m.
        if parsed == Self::Long && is_legacy_bedrock_model(model, base_url) {
            parsed = Self::Short;
        }
        parsed
    }

    pub(super) fn cache_control_value(self) -> Option<Value> {
        match self {
            Self::Short => Some(json!({ "type": "ephemeral" })),
            Self::Long => Some(json!({ "type": "ephemeral", "ttl": "1h" })),
            Self::None => None,
        }
    }

    fn cache_control_json(self) -> Option<&'static str> {
        match self {
            Self::Short => Some(r#"{"type":"ephemeral"}"#),
            Self::Long => Some(r#"{"type":"ephemeral","ttl":"1h"}"#),
            Self::None => None,
        }
    }
}

/// Write `tools` as a JSON array onto `text`. A Value would sort each tool's keys and rewrite its
/// schema, so each goes in as text, written as it was given, the last non-deferred one carrying
/// `cache_control` after it: Anthropic refuses `cache_control` on a `defer_loading: true` tool with
/// HTTP 400, and with every tool deferred there is no tools breakpoint. The deferred placeholder,
/// when appended, never carries one either. Returns `true` when the breakpoint is written.
#[cfg(test)]
pub(super) fn write_tools(
    text: &mut String,
    tools: &[&Value],
    cache_control: Option<&str>,
    append_deferred_placeholder: bool,
) -> bool {
    write_tools_with_extra(
        text,
        tools,
        cache_control,
        append_deferred_placeholder,
        None,
    )
}

fn write_tools_with_extra(
    text: &mut String,
    tools: &[&Value],
    cache_control: Option<&str>,
    append_deferred_placeholder: bool,
    extra_tool_json: Option<&str>,
) -> bool {
    let last_non_deferred = tools.iter().rposition(|tool| !is_deferred_tool(tool));
    text.push('[');
    for (at, tool) in tools.iter().enumerate() {
        if at > 0 {
            text.push(',');
        }
        let cache_control = cache_control.filter(|_| last_non_deferred == Some(at));
        text.push_str(&tool_spec_with(tool, cache_control));
    }
    let mut wrote = !tools.is_empty();
    if append_deferred_placeholder {
        if wrote {
            text.push(',');
        }
        text.push_str(&deferred_tool_placeholder_spec());
        wrote = true;
    }
    if let Some(extra) = extra_tool_json {
        if wrote {
            text.push(',');
        }
        text.push_str(extra);
    }
    text.push(']');
    cache_control.is_some() && last_non_deferred.is_some()
}

fn is_legacy_bedrock_model(model: &str, base_url: &str) -> bool {
    let base = base_url.to_ascii_lowercase();
    if !base.contains("amazonaws.com") && !base.contains("bedrock") {
        return false;
    }
    let m = model.to_ascii_lowercase();
    m.contains("claude-3-5") || m.contains("claude-3.5") || m.contains("claude-3-haiku")
}

/// Whether the model is a Gemini model routed through a non-Anthropic gateway (such as OpenRouter).
/// Gemini caches only the last breakpoint and rewrites every step if a conversation-tail breakpoint
/// is emitted.
fn is_gemini_model(model_ref: &str, model: &str) -> bool {
    model.to_ascii_lowercase().contains("gemini")
        || model_ref.to_ascii_lowercase().contains("gemini")
}

/// Whether to place a conversation-tail `cache_control` breakpoint on `messages`.
fn should_mark_conversation_tail(
    model_ref: &str,
    model: &str,
    settings: Option<&Value>,
    retention: CacheRetention,
) -> bool {
    if retention == CacheRetention::None {
        return false;
    }
    if let Some(settings) = settings
        && (settings
            .get("cache_tail_breakpoint")
            .and_then(Value::as_bool)
            == Some(false)
            || settings
                .get("disable_tail_cache_breakpoint")
                .and_then(Value::as_bool)
                == Some(true))
    {
        return false;
    }
    !is_gemini_model(model_ref, model)
}

/// Encode request into the HTTP request a provider's base_url serves. A request that can't be encoded
/// comes back in-band as the response's `error`, of kind `ClientError`.
///
/// The body's members are model, max_tokens, messages, stream, an optional system array of the stable
/// blocks, and tools spliced as JSON text last, each tool's schema as it was written.
pub fn encode(request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
    let base = base_url.trim().trim_end_matches('/');
    let Some(realm) = realm(base) else {
        return encode_error("the provider's base_url is no http or https address with a host");
    };
    let Ok(request) = serde_json::to_value(request) else {
        return encode_error("the model request isn't JSON");
    };
    let model_ref = request
        .get("modelRef")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let model = model_id(model_ref).to_string();
    let settings = request
        .get("settings")
        .filter(|settings| settings.is_object());
    let cache_retention = CacheRetention::from_settings(settings, &model, base);
    // Automatic caching puts one top-level cache_control on the body and no per-block breakpoints.
    let automatic_caching = automatic_caching(settings);
    let breakpoint_retention = if automatic_caching {
        CacheRetention::None
    } else {
        cache_retention
    };

    // The stable blocks are the system prompt: each its own text block, the last one the cache's end.
    let blocks = PartitionedBlocks::of(&request);
    let mut system: Vec<Value> = blocks
        .stable(|_| true)
        .into_iter()
        .map(|text| json!({ "type": "text", "text": text }))
        .collect();
    let mut emitted_cache_breakpoint = false;
    if let Some(last) = system.last_mut()
        && mark_cache_with(last, breakpoint_retention)
    {
        emitted_cache_breakpoint = true;
    }

    // The volatile blocks are notes for this turn only: they follow the conversation, never cached.
    let notes: Vec<Value> = blocks
        .notes()
        .into_iter()
        .map(|note| json!({ "type": "text", "text": note }))
        .collect();

    let plan = match thinking::plan(settings) {
        Ok(plan) => plan,
        Err(message) => return encode_error(message),
    };
    let current_epoch = settings
        .and_then(|settings| settings.get("prefix_epoch"))
        .and_then(|value| {
            value
                .as_u64()
                .or_else(|| setting_int(value).and_then(|v| u64::try_from(v).ok()))
        })
        .unwrap_or(0);
    let allow_tool_result_media = settings
        .and_then(|s| {
            s.get("tool_result_media")
                .and_then(Value::as_bool)
                .or_else(|| {
                    s.pointer("/features/tool_result_media")
                        .and_then(Value::as_bool)
                })
                .or_else(|| {
                    s.pointer("/compatibility/tool_result_media")
                        .and_then(Value::as_bool)
                })
        })
        .unwrap_or(true);

    // Inline tool additions/removals (`inline-tools-2026-09-15`): emit deltas inside messages so
    // top-level `tools` stays frozen without busting the prefix cache. An update whose
    // `after_step_id` names a step in this request is emitted right after that step, so the
    // prefix stays byte-identical on later turns; any other update goes to the tail.
    let inline_updates = inline_tool_updates(settings);
    let inline_tool_updates_present = !inline_updates.is_empty();
    let step_ids: HashSet<&str> = request
        .get("steps")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|step| step.get("id").and_then(Value::as_str))
        .collect();
    let mut anchored_updates: HashMap<String, Vec<Value>> = HashMap::new();
    let mut unanchored_updates: Vec<Value> = Vec::new();
    for update in inline_updates {
        match update.after_step_id {
            Some(id) if step_ids.contains(id.as_str()) => {
                anchored_updates.entry(id).or_default().push(update.block);
            }
            _ => unanchored_updates.push(update.block),
        }
    }

    let mut messages: Vec<Value> = Vec::new();
    let mut hoisted_images: Vec<Value> = Vec::new();
    let mut pending_anchored_updates: Vec<Value> = Vec::new();
    let flush_pending = |messages: &mut Vec<Value>, pending: &mut Vec<Value>| {
        if !pending.is_empty() {
            push_merged(
                messages,
                json!({ "role": "user", "content": std::mem::take(pending) }),
            );
        }
    };
    if let Some(steps) = request.get("steps").and_then(Value::as_array) {
        let keep_opaque = opaque_budget::kept_opaque_step_mask(
            steps,
            &realm,
            opaque_budget::MAX_REQUEST_OPAQUE_BYTES,
        );
        let last_user_idx = steps
            .iter()
            .rposition(|step| matches!(step_kind(step), "USER" | "NOTE" | "MESSAGE"));
        let stale = thinking::Stale::of(settings, steps);
        for (idx, step) in steps.iter().enumerate() {
            let kind = step_kind(step);
            if kind != "TOOL" {
                // Keep every tool_result of a parallel wave ahead of anchored tool additions.
                flush_pending(&mut messages, &mut pending_anchored_updates);
                flush_pending(&mut messages, &mut hoisted_images);
            }
            let opts = StepEncodeOpts {
                realm: &realm,
                current_epoch,
                thinking_active: plan.active,
                drop_thinking: plan.non_reasoning || stale.covers(idx, step),
                after_last_user: last_user_idx.is_none_or(|user_idx| idx > user_idx),
                keep_opaque: keep_opaque[idx],
                allow_tool_result_media,
            };
            if let Some((message, _)) = step_message(steps, idx, step, &opts, &mut hoisted_images) {
                push_merged(&mut messages, message);
            }
            if let Some(blocks) = step
                .get("id")
                .and_then(Value::as_str)
                .and_then(|id| anchored_updates.remove(id))
            {
                if kind == "TOOL" {
                    pending_anchored_updates.extend(blocks);
                } else {
                    push_merged(&mut messages, json!({ "role": "user", "content": blocks }));
                }
            }
        }
    }
    flush_pending(&mut messages, &mut pending_anchored_updates);
    flush_pending(&mut messages, &mut hoisted_images);

    let inline_tools_active = inline_tool_updates_present
        || settings.is_some_and(|s| {
            s.get("inline_tools").and_then(Value::as_bool) == Some(true)
                || s.pointer("/features/inline_tools").and_then(Value::as_bool) == Some(true)
        });
    if !unanchored_updates.is_empty() {
        push_merged(
            &mut messages,
            json!({ "role": "user", "content": unanchored_updates }),
        );
    }

    // The third and fourth breakpoints: the last cacheable conversation block before the turn-local
    // notes, walking backward past thinking-only tail messages so a cache breakpoint is still placed,
    // and the last cacheable block of an earlier message, so the previous turn's tail stays a cache
    // hit when this turn adds more than the provider's lookback window of blocks. With the system and
    // tools breakpoints that is at most `MAX_CACHE_BREAKPOINTS` (4).
    // Disabled when `cache_retention == "none"` or for Gemini routed through non-Anthropic gateways.
    if should_mark_conversation_tail(model_ref, &model, settings, breakpoint_retention)
        && mark_conversation_breakpoints_with(&mut messages, breakpoint_retention)
    {
        emitted_cache_breakpoint = true;
    }

    // Mid-conversation effort updates (`mid-conversation-output-config-2026-07-01`): emit a
    // zero-content system turn carrying `output_config` while keeping top-level `output_config` frozen.
    if let Some(ref mid_cfg) = plan.mid_conversation {
        messages.push(json!({
            "role": "system",
            "content": [],
            "output_config": mid_cfg,
        }));
    }

    if !notes.is_empty() {
        push_merged(&mut messages, json!({ "role": "user", "content": notes }));
    }

    let tools: Vec<&Value> = request
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| tools.iter().collect())
        .unwrap_or_default();
    let native_web_search_json = crate::web_search::active_for_request(settings, &tools)
        .map(|cfg| cfg.anthropic_tool_json());
    let has_deferred_tool = tools.iter().any(|tool| is_deferred_tool(tool));
    let inline_tools_beta = inline_tools_active || has_deferred_tool;
    let append_deferred_placeholder =
        inline_tools_active && !tools.is_empty() && !has_deferred_tool;

    let mut body = json!({
        "model": model,
        "max_tokens": plan.max_tokens,
        "messages": messages,
        "stream": true,
    });
    if !system.is_empty() {
        body["system"] = Value::Array(system);
    }
    if let Some(cfg) = &plan.output_config {
        body["output_config"] = cfg.clone();
    }
    if automatic_caching && let Some(cache_control) = cache_retention.cache_control_value() {
        body["cache_control"] = cache_control;
        emitted_cache_breakpoint = true;
    }
    // Cache diagnostics: the provider explains a miss against the message this one should have hit.
    if let Some(previous) = settings.and_then(|settings| {
        [
            "previous_message_id",
            "cache_diagnostics_previous_message_id",
        ]
        .iter()
        .filter_map(|key| settings.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .find(|id| !id.is_empty())
    }) {
        body["diagnostics"] = json!({ "previous_message_id": previous });
    }
    let context_mgmt = context_mgmt::parse(settings);
    if let Some(cm) = &context_mgmt {
        body["context_management"] = cm.value.clone();
    }
    if let Some(settings) = settings {
        if !plan.active {
            if let Some(temperature) = settings.get("temperature").and_then(Value::as_f64) {
                body["temperature"] = json!(temperature);
            }
            if let Some(top_p) = settings.get("top_p").and_then(Value::as_f64) {
                body["top_p"] = json!(top_p);
            }
        }
        if let Some(speed) = settings
            .get("speed")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|speed| !speed.is_empty())
        {
            body["speed"] = json!(speed);
        }
        if let Some(thinking) = &plan.thinking {
            body["thinking"] = thinking.clone();
        }
        if (!tools.is_empty() || native_web_search_json.is_some())
            && let Some(choice) = settings.get("tool_choice").filter(|v| !v.is_null())
            && let Some(mapped) = anthropic_tool_choice(choice)
        {
            body["tool_choice"] = mapped;
        }
    }
    // Derived only from the request-level thinking config, never from whether this turn happens to
    // replay a thinking block: otherwise turn 1 (nothing replayed) and turn 2 (a replayed block) would
    // differ in `thinking` and `anthropic-beta`, which invalidates the prompt cache mid-session.
    let thinking_replay_active = body
        .get("thinking")
        .and_then(|thinking| thinking.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| kind != "disabled");
    if thinking_replay_active {
        replay::attach_anthropic_prefix_binding(&mut body);
    }

    if let Err(error) = validate_preserved_thinking_blocks(&body) {
        return encode_error(format!("preserved thinking can't replay: {error}"));
    }

    let Ok(mut text) = serde_json::to_string(&body) else {
        return encode_error("the model request isn't JSON");
    };
    if !tools.is_empty() || native_web_search_json.is_some() {
        text.pop();
        text.push_str(",\"tools\":");
        if write_tools_with_extra(
            &mut text,
            &tools,
            breakpoint_retention.cache_control_json(),
            append_deferred_placeholder,
            native_web_search_json.as_deref(),
        ) {
            emitted_cache_breakpoint = true;
        }
        text.push('}');
    }
    let mut headers = vec![header("anthropic-version", ANTHROPIC_VERSION)];
    let mut betas: Vec<&'static str> = Vec::new();
    if thinking_replay_active {
        betas.push(replay::ANTHROPIC_THINKING_BINDING_BETA);
    }
    if cache_retention == CacheRetention::Long && emitted_cache_breakpoint {
        betas.push(replay::ANTHROPIC_EXTENDED_CACHE_TTL_BETA);
    }
    if inline_tools_beta {
        betas.push(replay::ANTHROPIC_INLINE_TOOLS_BETA);
    }
    if plan.mid_conversation.is_some() {
        betas.push(replay::ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA);
    }
    if body
        .get("speed")
        .and_then(Value::as_str)
        .is_some_and(|speed| {
            let speed = speed.trim();
            !speed.is_empty() && !speed.eq_ignore_ascii_case("standard")
        })
        && !betas.contains(&replay::ANTHROPIC_FAST_MODE_BETA)
    {
        betas.push(replay::ANTHROPIC_FAST_MODE_BETA);
    }
    if let Some(cm) = &context_mgmt {
        context_mgmt::merge_betas(&mut betas, cm);
    }
    context_mgmt::merge_replayed_betas(&mut betas, &body);
    if !betas.is_empty() {
        headers.push(header("anthropic-beta", &betas.join(",")));
    }
    post(endpoint(base), "text/event-stream", headers, text)
}
