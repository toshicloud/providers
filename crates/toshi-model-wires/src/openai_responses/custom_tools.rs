//! Translate between Responses freeform input and the runtime's JSON tool arguments.

use serde_json::{Value, json};

use super::{http_form, siwc, string};
use crate::openai_chat::model_id;
use crate::types;

pub(super) const RUN_CODE_TOOL_NAME: &str = "run_code";
const DESCRIPTION_PREFIX: &str = "// @desc:";

pub(super) fn run_code_custom_enabled(settings: &Value, base_url: &str, model: &str) -> bool {
    settings["custom_freeform_tools"]
        .as_bool()
        .unwrap_or_else(|| is_native_openai_endpoint(base_url, settings))
        && model_supports_custom_tools(model)
}

fn is_native_openai_endpoint(base_url: &str, settings: &Value) -> bool {
    if siwc::is_siwc(settings) {
        return true;
    }
    let url = http_form(base_url.trim());
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    if rest.contains(['?', '#', '\\', '@']) || rest.contains(char::is_whitespace) {
        return false;
    }
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    if path.contains('%') || path.split('/').any(|segment| matches!(segment, "." | "..")) {
        return false;
    }
    let host = authority.strip_suffix(":443").unwrap_or(authority);
    host.eq_ignore_ascii_case("api.openai.com") || host.eq_ignore_ascii_case("chatgpt.com")
}

fn model_supports_custom_tools(model: &str) -> bool {
    let model = model.trim().to_ascii_lowercase();
    ["gpt-5", "gpt-6"].iter().any(|family| {
        model
            .strip_prefix(family)
            .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(['.', '-', '_']))
    })
}

pub(super) fn is_run_code_custom_active(
    settings: &Value,
    base_url: &str,
    model: &str,
    tools: &[Value],
) -> bool {
    run_code_custom_enabled(settings, base_url, model)
        && tools
            .iter()
            .any(|tool| string(&tool["name"]) == RUN_CODE_TOOL_NAME)
}

/// Match the full encoder's tool selection when committing a WebSocket turn.
pub fn is_run_code_custom_active_request(
    request: &types::ModelRequest,
    settings: &Value,
    base_url: &str,
) -> bool {
    let base = base_url.trim().trim_end_matches('/');
    let model = model_id(&request.model_ref);
    run_code_custom_enabled(settings, base, model)
        && request
            .tools
            .iter()
            .any(|tool| tool.name == RUN_CODE_TOOL_NAME)
}

pub fn body_has_custom_tool(body: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return false;
    };
    value
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools
                .iter()
                .any(|tool| tool.get("type").and_then(Value::as_str) == Some("custom"))
        })
}

pub(super) fn run_code_tool_json(tool: &Value) -> String {
    let base = crate::tool_description(tool);
    let suffix = "Input format: send raw JavaScript source text directly (not JSON, quoted strings, or markdown code fences). Start every script with a concise first-line comment `// <short 3-8 word summary>` describing the batch (e.g. `// Search wait parity and read state.ts`).";
    let description = if base.is_empty() {
        suffix.to_owned()
    } else {
        format!("{base}\n\n{suffix}")
    };
    json!({"type": "custom", "name": RUN_CODE_TOOL_NAME, "description": description, "format": {"type": "text"}}).to_string()
}

pub(super) fn encode_custom_run_code_input(raw_args: Option<&str>) -> String {
    let Ok(args) = serde_json::from_str::<Value>(raw_args.unwrap_or_default()) else {
        return String::new();
    };
    let Some(code) = args["code"].as_str() else {
        return String::new();
    };
    let desc = string(&args["description"]).trim();
    if desc.is_empty() || code.trim_start().starts_with(DESCRIPTION_PREFIX) {
        return code.to_owned();
    }
    let desc = desc.replace("\r\n", " ").replace(['\r', '\n'], " ");
    if code.is_empty() {
        format!("{DESCRIPTION_PREFIX} {desc}")
    } else {
        format!("{DESCRIPTION_PREFIX} {desc}\n{code}")
    }
}

/// A damaged historical call must not make every subsequent request invalid.
pub(super) fn sanitize_function_call_arguments(raw: Option<&str>) -> &str {
    raw.filter(|text| {
        !text.is_empty() && crate::json_text::write(text).is_some_and(|t| t.starts_with('{'))
    })
    .unwrap_or("{}")
}

/// Strip only a single enclosing block, never a fence inside JavaScript or between blocks.
fn fenced_body(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("```") || !trimmed.ends_with("```") {
        return None;
    }
    let (first, rest) = trimmed.split_once('\n')?;
    let info = first[3..].trim();
    if info.contains('`') || info.contains(char::is_whitespace) {
        return None;
    }
    let (body, last) = rest.rsplit_once('\n').unwrap_or(("", rest));
    if last.trim() != "```" || body.lines().any(|line| line.trim() == "```") {
        return None;
    }
    Some(
        body.strip_suffix('\r')
            .unwrap_or(body)
            .replace("\r\n", "\n"),
    )
}

pub(super) fn normalize_run_code_input(raw: &str) -> String {
    let body = fenced_body(raw);
    let code = body.as_deref().unwrap_or(raw);
    let candidate = code.trim();
    if candidate.starts_with('{')
        && candidate.ends_with('}')
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate)
        && let Some(inner) = map.get("code").and_then(Value::as_str)
        && map
            .keys()
            .all(|key| matches!(key.as_str(), "code" | "description"))
        && map
            .get("description")
            .is_none_or(|value| value.is_string() || value.is_null())
    {
        if let Some(desc) = map
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return json!({"code": inner, "description": desc}).to_string();
        }
        return with_description(inner);
    }
    with_description(code)
}

const DESCRIPTION_MAX_CHARS: usize = 120;

fn clamp_description(text: &str) -> String {
    let clamped: String = text.chars().take(DESCRIPTION_MAX_CHARS).collect();
    clamped.trim_end().to_owned()
}

fn is_directive_or_pragma(candidate: &str) -> bool {
    if candidate.starts_with('@') {
        return true;
    }
    let lower = candidate.to_ascii_lowercase();
    const PREFIXES: &[&str] = &[
        "eslint-",
        "eslint ",
        "prettier-",
        "deno-",
        "biome-",
        "oxlint-",
        "istanbul ",
        "c8 ",
        "v8 ",
        "#",
        "http://",
        "https://",
    ];
    if PREFIXES.iter().any(|prefix| lower.starts_with(prefix)) {
        return true;
    }
    lower == "region"
        || lower == "endregion"
        || lower.starts_with("region ")
        || lower.starts_with("region:")
        || lower.starts_with("endregion ")
        || lower.starts_with("endregion:")
}

fn is_commented_out_code(candidate: &str) -> bool {
    if candidate.ends_with([';', '{', '}']) {
        return true;
    }
    const PREFIXES: &[&str] = &[
        "const ",
        "let ",
        "var ",
        "await ",
        "return ",
        "function ",
        "function(",
        "async ",
        "import ",
        "export ",
        "if ",
        "if(",
        "for ",
        "for(",
        "while ",
        "while(",
        "try ",
        "try{",
        "throw ",
        "tools.",
        "tools[",
        "codemode.",
        "codemode[",
        "console.",
    ];
    PREFIXES.iter().any(|prefix| candidate.starts_with(prefix))
}

fn with_description(code: &str) -> String {
    let (first, rest) = code.split_once('\n').unwrap_or((code, ""));
    let first = first.strip_suffix('\r').unwrap_or(first);
    if first.contains(['\r', '\u{2028}', '\u{2029}']) {
        return json!({"code": code}).to_string();
    }
    let trimmed = first.trim();
    if let Some(after) = trimmed.strip_prefix(DESCRIPTION_PREFIX) {
        let desc = clamp_description(after.trim());
        if !desc.is_empty() {
            return json!({"code": rest, "description": desc}).to_string();
        }
        return json!({"code": rest}).to_string();
    }
    if rest.trim().is_empty() {
        return json!({"code": code}).to_string();
    }
    if let Some(after_slashes) = trimmed.strip_prefix("//") {
        if after_slashes.starts_with(['/', '!', '#']) {
            return json!({"code": code}).to_string();
        }
        let candidate = after_slashes.trim();
        if !candidate.is_empty()
            && !is_directive_or_pragma(candidate)
            && !is_commented_out_code(candidate)
        {
            let desc = clamp_description(candidate);
            if !desc.is_empty() {
                return json!({"code": rest, "description": desc}).to_string();
            }
        }
    }
    json!({"code": code}).to_string()
}

pub(super) fn normalize_custom_call_input(name: &str, raw: &str) -> String {
    if name == RUN_CODE_TOOL_NAME {
        normalize_run_code_input(raw)
    } else {
        json!({"input": raw}).to_string()
    }
}
