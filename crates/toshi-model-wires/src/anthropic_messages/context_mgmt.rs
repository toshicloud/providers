//! Opt-in context edits, their beta headers and opaque checkpoints for Messages replay.

use serde_json::{Value, json};

pub(super) const CONTEXT_MANAGEMENT_BETA: &str = "context-management-2025-06-27";
pub(super) const COMPACT_BETA: &str = "compact-2026-09-04";
pub(super) const COMPACT_20260112_BETA: &str = "compact-2026-01-12";

// Legacy signatures and redacted data are untagged. NUL separates these tags from wire base64.
pub(super) const OMITTED_THINKING_OPAQUE_STR: &str = "\0toshi:anthropic:omitted:v1\0";
pub(super) const OMITTED_THINKING_OPAQUE_PREFIX: &[u8] = OMITTED_THINKING_OPAQUE_STR.as_bytes();
pub(super) const REDACTED_THINKING_OPAQUE_STR: &str = "\0toshi:anthropic:redacted:v1\0";
// Only fixtures write this tag: the decoder must keep emitting legacy raw redacted data.
#[cfg_attr(not(test), expect(dead_code))]
pub(super) const REDACTED_THINKING_OPAQUE_PREFIX: &[u8] = REDACTED_THINKING_OPAQUE_STR.as_bytes();
pub(super) const COMPACTION_OPAQUE_STR: &str = "\0toshi:anthropic:compaction:v1\0";
pub(super) const COMPACTION_OPAQUE_PREFIX: &[u8] = COMPACTION_OPAQUE_STR.as_bytes();

fn compaction_fields(content: &str, signature: &str, encrypted_content: &str) -> Option<Value> {
    if content.is_empty() && encrypted_content.is_empty() {
        return None;
    }
    let mut fields = json!({});
    for (key, value) in [
        ("content", content),
        ("signature", signature),
        ("encrypted_content", encrypted_content),
    ] {
        if !value.is_empty() {
            fields[key] = json!(value);
        }
    }
    Some(fields)
}

pub(super) fn encode_compaction_opaque(
    content: &str,
    signature: &str,
    encrypted_content: &str,
) -> Option<Vec<u8>> {
    let fields = compaction_fields(content, signature, encrypted_content)?;
    let mut opaque = COMPACTION_OPAQUE_PREFIX.to_vec();
    serde_json::to_writer(&mut opaque, &fields).ok()?;
    Some(opaque)
}

pub(super) fn replay_compaction_block(opaque: &str) -> Option<Value> {
    let payload = opaque.strip_prefix(COMPACTION_OPAQUE_STR)?;
    let fields: Value = serde_json::from_str(payload).ok()?;
    let field = |key: &str| fields[key].as_str().unwrap_or_default();
    let mut block = compaction_fields(
        field("content"),
        field("signature"),
        field("encrypted_content"),
    )?;
    block["type"] = json!("compaction");
    Some(block)
}

// Convenience key, wire edit type and required beta, in convenience edit order.
const EDITS: [(&str, &str, &str); 4] = [
    (
        "clear_tool_uses",
        "clear_tool_uses_20250919",
        CONTEXT_MANAGEMENT_BETA,
    ),
    (
        "clear_thinking",
        "clear_thinking_20251015",
        CONTEXT_MANAGEMENT_BETA,
    ),
    ("server_compaction", "compact_20260904", COMPACT_BETA),
    (
        "compact_20260112",
        "compact_20260112",
        COMPACT_20260112_BETA,
    ),
];

fn is_compact_kind(kind: &str) -> bool {
    matches!(kind, "compact_20260904" | "compact_20260112")
}

fn is_enabled_flag(flag: Option<&Value>) -> bool {
    !matches!(flag, None | Some(Value::Bool(false)))
}

pub(super) struct ContextManagement {
    pub value: Value,
    pub betas: Vec<&'static str>,
}

fn whole_u64(v: &Value, min: u64) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return (n >= min).then_some(n);
    }
    // A caller may hold every settings number as a double.
    let f = v.as_f64()?;
    (f.is_finite() && f.fract() == 0.0 && f >= min as f64 && f <= u64::MAX as f64)
        .then_some(f as u64)
}

fn checked_edit(kind: &str, options: &Value) -> Option<Value> {
    let mut edit = options.clone();
    for (key, min) in [("trigger", 1), ("keep", 0), ("clear_at_least", 1)] {
        let Some(bound) = edit.get_mut(key) else {
            continue;
        };
        if key == "keep" && bound.as_str() == Some("all") {
            continue;
        }
        if kind == "compact_20260112"
            && key == "trigger"
            && bound.get("type").and_then(Value::as_str) != Some("input_tokens")
        {
            return None;
        }
        let value = bound.get_mut("value")?;
        let n = whole_u64(value, min)?;
        *value = json!(n);
    }
    if let Some(pause) = edit.get("pause_after_compaction")
        && !pause.is_boolean()
    {
        return None;
    }
    if let Some(instructions) = edit.get("instructions")
        && !instructions.is_string()
    {
        return None;
    }
    Some(edit)
}

pub(super) fn parse(settings: Option<&Value>) -> Option<ContextManagement> {
    let cm = settings?.get("context_management")?.as_object()?;
    let mut edits: Vec<Value> = Vec::new();
    if let Some(explicit) = cm.get("edits") {
        for edit in explicit.as_array()? {
            let kind = edit.get("type")?.as_str()?;
            if !EDITS.iter().any(|&(_, ty, _)| ty == kind) {
                return None;
            }
            if is_compact_kind(kind)
                && edits.iter().any(|e| {
                    let existing = e["type"].as_str().unwrap_or_default();
                    is_compact_kind(existing) && existing != kind
                })
            {
                return None;
            }
            let edit = checked_edit(kind, edit)?;
            if !edits.iter().any(|e| e["type"] == kind) {
                edits.push(edit);
            }
        }
    }

    let has_compact_edit = edits
        .iter()
        .any(|e| is_compact_kind(e["type"].as_str().unwrap_or_default()));
    if !has_compact_edit
        && is_enabled_flag(cm.get("server_compaction"))
        && is_enabled_flag(cm.get("compact_20260112"))
    {
        return None;
    }

    let mut betas = Vec::new();
    for (flag, kind, beta) in EDITS {
        let has_kind = edits.iter().any(|e| e["type"] == kind);
        let skip_other_compact = is_compact_kind(kind)
            && edits
                .iter()
                .any(|e| is_compact_kind(e["type"].as_str().unwrap_or_default()));
        // An explicit edit takes precedence over its convenience form.
        if !has_kind && !skip_other_compact {
            let mut edit = match cm.get(flag) {
                None | Some(Value::Bool(false)) => continue,
                Some(Value::Bool(true)) => json!({}),
                Some(options @ Value::Object(_)) => checked_edit(kind, options)?,
                _ => return None,
            };
            edit["type"] = json!(kind);
            edits.push(edit);
        } else if !has_kind {
            continue;
        }
        if !betas.contains(&beta) {
            betas.push(beta);
        }
    }
    if edits.is_empty() {
        return None;
    }
    Some(ContextManagement {
        value: json!({ "edits": edits }),
        betas,
    })
}

pub(super) fn merge_betas(betas: &mut Vec<&'static str>, cm: &ContextManagement) {
    for &beta in &cm.betas {
        if !betas.contains(&beta) {
            betas.push(beta);
        }
    }
}

pub(super) fn merge_replayed_betas(betas: &mut Vec<&'static str>, body: &Value) {
    let has_compaction = body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|msg| msg.get("content").and_then(Value::as_array))
        .flatten()
        .any(|block| block.get("type").and_then(Value::as_str) == Some("compaction"));
    if has_compaction && !betas.contains(&COMPACT_BETA) && !betas.contains(&COMPACT_20260112_BETA) {
        betas.push(COMPACT_BETA);
    }
}
