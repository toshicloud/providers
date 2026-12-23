//! The catalog snapshot in models.dev's shape: its schema check and its reader into provider entries.
//!
//! A models.dev provider is `{id, name, npm, api, env, doc, models}`; a model is `{id, name, limit, cost,
//! modalities, tool_call, reasoning, reasoning_options, canonical_model_id, ...}`. Fields the schema doesn't name are allowed and ignored, since models.dev adds fields over
//! time. A provider names an npm package, not a wire, so [`wire_for_npm`] maps one to the other.
//!
//! - [`check`] validates the `models.dev` catalog snapshot schema by hand, so this crate needs no
//!   JSON Schema library. The fixtures in `tests/fixtures/catalog-snapshot/` cover valid and invalid inputs.
//! - [`Snapshot::parse`] runs the check, then reads the entries.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use serde_json::{Map, Value};

use crate::entry::{
    Cost, Endpoint, Features, Headers, Limit, Modalities, Modality, ModelEntry, ModelFields,
    ProviderEntry, Source,
};

/// The wire a models.dev npm package speaks. A package this table doesn't know, or none, is `openai-chat`,
/// the wire an OpenAI-compatible endpoint takes.
pub fn wire_for_npm(npm: Option<&str>) -> &'static str {
    match npm {
        Some("@ai-sdk/openai") => "openai-responses",
        Some("@ai-sdk/anthropic") => "anthropic-messages",
        Some("@ai-sdk/google") => "google",
        _ => "openai-chat",
    }
}

/// Why a snapshot didn't parse. The catalog then falls back to its shipped copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotError(pub String);

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "catalog snapshot: {}", self.0)
    }
}

/// Checks a snapshot against `catalog-snapshot.schema.json` and names, as a JSON pointer, the first place it
/// breaks the schema.
///
/// What the schema asks:
/// - the snapshot is an object of providers, each id matching `^[A-Za-z0-9][A-Za-z0-9._-]*$`;
/// - a provider is an object whose `id`, `name`, `npm` and `api` are strings and whose `models` is an object
///   of models;
/// - a model is an object whose `id`, `name` and `status` are strings, `deprecated` a boolean, `limit` an
///   object of integers ≥ 0, `cost` an object of numbers ≥ 0, and `modalities` an object of string arrays.
///
/// Every other field is allowed and unchecked. A number with no fraction, such as `200000.0`, is an integer,
/// as the schema's draft says. A `null` is never a string, object or number.
pub fn check(snapshot: &Value) -> Result<(), SnapshotError> {
    for (id, provider) in object(snapshot, "")? {
        let at = pointer("", id);
        if !crate::entry::is_provider_id(id) {
            return Err(fail(
                &at,
                "a provider id must match ^[A-Za-z0-9][A-Za-z0-9._-]*$",
            ));
        }
        let fields = object(provider, &at)?;
        strings(fields, &at, &["id", "name", "npm", "api"])?;
        if let Some(models) = fields.get("models") {
            let at = pointer(&at, "models");
            for (id, model) in object(models, &at)? {
                check_model(model, &pointer(&at, id))?;
            }
        }
    }
    Ok(())
}

fn check_model(model: &Value, at: &str) -> Result<(), SnapshotError> {
    let fields = object(model, at)?;
    strings(fields, at, &["id", "name", "status"])?;
    if fields.get("deprecated").is_some_and(|v| !v.is_boolean()) {
        return Err(fail(&pointer(at, "deprecated"), "must be a boolean"));
    }
    if let Some(limit) = fields.get("limit") {
        let at = pointer(at, "limit");
        let limit = object(limit, &at)?;
        for key in ["context", "input", "output"] {
            if let Some(n) = limit.get(key) {
                let at = pointer(&at, key);
                if !is_integer(n) {
                    return Err(fail(&at, "must be an integer"));
                }
                at_least_zero(n, &at)?;
                if !at_most_exact(n) {
                    return Err(fail(
                        &at,
                        "must be at most 2^53, the largest integer every JSON reader holds exactly",
                    ));
                }
            }
        }
    }
    if let Some(cost) = fields.get("cost") {
        let at = pointer(at, "cost");
        let cost = object(cost, &at)?;
        for key in ["input", "output", "cache_read", "cache_write"] {
            if let Some(n) = cost.get(key) {
                let at = pointer(&at, key);
                if !n.is_number() {
                    return Err(fail(&at, "must be a number"));
                }
                at_least_zero(n, &at)?;
            }
        }
    }
    if let Some(modalities) = fields.get("modalities") {
        let at = pointer(at, "modalities");
        let modalities = object(modalities, &at)?;
        for key in ["input", "output"] {
            if let Some(names) = modalities.get(key) {
                let at = pointer(&at, key);
                let names = names
                    .as_array()
                    .ok_or_else(|| fail(&at, "must be an array"))?;
                if let Some(i) = names.iter().position(|n| !n.is_string()) {
                    return Err(fail(&pointer(&at, &i.to_string()), "must be a string"));
                }
            }
        }
    }
    Ok(())
}

fn object<'a>(value: &'a Value, at: &str) -> Result<&'a Map<String, Value>, SnapshotError> {
    value
        .as_object()
        .ok_or_else(|| fail(at, "must be an object"))
}

fn strings(fields: &Map<String, Value>, at: &str, keys: &[&str]) -> Result<(), SnapshotError> {
    match keys
        .iter()
        .find(|key| fields.get(**key).is_some_and(|v| !v.is_string()))
    {
        Some(key) => Err(fail(&pointer(at, key), "must be a string")),
        None => Ok(()),
    }
}

fn is_integer(n: &Value) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

/// 2^53, the schema's `maximum` for a limit: above it a JSON number may not be the integer it was written as,
/// and a float far above it would saturate to `u64::MAX` when read.
const MAX_EXACT: u64 = 1 << 53;

fn at_most_exact(n: &Value) -> bool {
    n.as_u64().map_or_else(
        || n.as_f64().is_some_and(|f| f <= MAX_EXACT as f64),
        |n| n <= MAX_EXACT,
    )
}

fn at_least_zero(n: &Value, at: &str) -> Result<(), SnapshotError> {
    match n.as_f64() {
        Some(f) if f >= 0.0 => Ok(()),
        _ => Err(fail(at, "must be at least 0")),
    }
}

/// `at` with one more JSON pointer step, `~` and `/` escaped.
fn pointer(at: &str, key: &str) -> String {
    format!("{at}/{}", key.replace('~', "~0").replace('/', "~1"))
}

fn fail(at: &str, why: &str) -> SnapshotError {
    match at {
        "" => SnapshotError(format!("the snapshot {why}")),
        _ => SnapshotError(format!("{at} {why}")),
    }
}

/// A models.dev snapshot, read into provider entries.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub providers: Vec<ProviderEntry>,
}

impl Snapshot {
    /// Reads a models.dev snapshot (provider id → provider) into entries tagged `source`: `Shipped` for the
    /// copy in the binary, `Refreshed` for the stored one. It never fetches.
    ///
    /// It refuses a snapshot that fails [`check`], and one whose provider names an `id` other than its key.
    /// The schema can't say that one, so this reader does.
    pub fn parse(bytes: &[u8], source: Source) -> Result<Self, SnapshotError> {
        let value: Value =
            serde_json::from_slice(bytes).map_err(|e| SnapshotError(e.to_string()))?;
        check(&value)?;
        let raw: BTreeMap<&String, &Value> = value.as_object().into_iter().flatten().collect();
        let providers = raw
            .into_iter()
            .map(|(id, p)| provider(id, p, source))
            .collect::<Result<_, _>>()?;
        Ok(Self { providers })
    }
}

/// Reads one checked provider.
fn provider(key: &str, p: &Value, source: Source) -> Result<ProviderEntry, SnapshotError> {
    if let Some(id) = text(p, "id")
        && id != key
    {
        return Err(SnapshotError(format!("provider {key:?} has id {id:?}")));
    }
    let mut entry = ProviderEntry::new(key, source);
    entry.name = text(p, "name").map(str::to_owned);
    entry.wire = Some(wire_for_npm(text(p, "npm")).to_owned());
    entry.base_url = text(p, "api").map(|url| Endpoint {
        url: url.to_owned(),
        source,
    });
    entry.env = p.get("env").map(string_list).unwrap_or_default();
    entry.models = p
        .get("models")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(id, m)| {
            (
                id.clone(),
                ModelEntry {
                    source,
                    fields: model(id, m, source),
                },
            )
        })
        .collect();
    Ok(entry)
}

/// The toolset a model id defaults to when its entry sets none: `shell` for GPT-5+ and Codex chat models,
/// `None` otherwise. The id's provider prefix (before the last `/`) and variant suffix (after `#`, `@` or `:`)
/// are stripped, and the rest trimmed and lowercased; a leaf naming a non-chat utility (an embedding, audio,
/// image or similar endpoint) never defaults, however it is spelled.
pub fn default_model_toolset(model_id: &str) -> Option<&'static str> {
    let leaf = model_id.rsplit('/').next().unwrap_or(model_id);
    let leaf = leaf.split(['#', '@', ':']).next().unwrap_or(leaf);
    let leaf = leaf.trim().to_ascii_lowercase();
    if leaf.is_empty() {
        return None;
    }
    const NON_CHAT: [&str; 9] = [
        "embedding",
        "whisper",
        "tts",
        "dall-e",
        "moderation",
        "image",
        "audio",
        "realtime",
        "transcribe",
    ];
    if NON_CHAT.iter().any(|word| leaf.contains(word)) {
        return None;
    }
    if is_gpt5_or_newer(&leaf) || leaf.starts_with("codex-") || leaf.contains("-codex") {
        Some("shell")
    } else {
        None
    }
}

fn is_gpt5_or_newer(leaf: &str) -> bool {
    let Some(rest) = leaf.strip_prefix("gpt-") else {
        return false;
    };
    let digit_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return false;
    }
    let after = &rest[digit_len..];
    let valid_sep = after.is_empty() || after.starts_with('.') || after.starts_with('-');
    valid_sep
        && rest[..digit_len]
            .parse::<u32>()
            .is_ok_and(|major| major >= 5)
}

/// Reads one checked model. `features`, `kinds`, `kind_info` and `disabled` aren't in the schema; each is
/// read only when it is in the config's own form, and left out otherwise. Nor are `tool_call`, `reasoning`,
/// `reasoning_options` and `canonical_model_id`; a value of a type this reader doesn't know is left out. A model with `status: "deprecated"`
/// or `deprecated: true` is `disabled`; any other leaves `disabled` as it is written, unset included.
/// `toolset` is read when written; unset, it takes [`default_model_toolset`] for the model's id (its `id`
/// field, else its key in the provider's `models`).
/// `aliases` is read only from a [`Source::Shipped`] snapshot: a refresh gives a model no other name.
fn model(key: &str, m: &Value, source: Source) -> ModelFields {
    let model_id = text(m, "id").filter(|s| !s.is_empty()).unwrap_or(key);
    let aliases = match source {
        Source::Shipped => unique_strings(
            m.get("aliases")
                .and_then(Value::as_array)
                .into_iter()
                .flatten(),
        ),
        _ => Vec::new(),
    };
    let deprecated = text(m, "status") == Some("deprecated")
        || m.get("deprecated").and_then(Value::as_bool) == Some(true);
    let count = |n: &Value| n.as_u64().or_else(|| n.as_f64().map(|f| f as u64));
    let limit = |l: &Value| Limit {
        context: l.get("context").and_then(count),
        input: l.get("input").and_then(count),
        output: l.get("output").and_then(count),
    };
    let cost = |c: &Value| Cost {
        input: c.get("input").and_then(Value::as_f64),
        output: c.get("output").and_then(Value::as_f64),
        cache_read: c.get("cache_read").and_then(Value::as_f64),
        cache_write: c.get("cache_write").and_then(Value::as_f64),
    };
    let names = |md: &Value, key: &str| -> Vec<Modality> {
        md.get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|n| n.as_str().and_then(Modality::from_name))
            .collect()
    };
    let mut variants = BTreeMap::new();
    if let Some(modes) = m
        .get("experimental")
        .and_then(|e| e.get("modes"))
        .and_then(Value::as_object)
    {
        for name in ["fast", "ultrafast"] {
            let Some(mode) = modes.get(name) else {
                continue;
            };
            let body = mode
                .get("provider")
                .and_then(|p| p.get("body"))
                .and_then(Value::as_object)
                .or_else(|| mode.get("body").and_then(Value::as_object));
            let Some(body) = body.filter(|b| !b.is_empty()) else {
                continue;
            };
            let raw_headers = mode
                .get("provider")
                .and_then(|p| p.get("headers"))
                .and_then(Value::as_object)
                .or_else(|| mode.get("headers").and_then(Value::as_object));
            let headers = Headers(
                raw_headers
                    .into_iter()
                    .flatten()
                    .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
                    .collect(),
            );
            let mode_cost = mode.get("cost").map(cost);
            variants.insert(
                name.to_owned(),
                ModelFields {
                    cost: mode_cost,
                    headers,
                    body: Some(body.clone()),
                    ..ModelFields::default()
                },
            );
        }
    }
    ModelFields {
        model_id: text(m, "id").map(str::to_owned),
        name: text(m, "name").map(str::to_owned),
        aliases,
        limit: m.get("limit").map(limit),
        cost: m.get("cost").map(cost),
        modalities: m.get("modalities").map(|md| Modalities {
            input: names(md, "input"),
            output: names(md, "output"),
            ..Modalities::default()
        }),
        features: m
            .get("features")
            .and_then(|f| serde_json::from_value::<Features>(f.clone()).ok()),
        kinds: m
            .get("kinds")
            .and_then(|k| serde_json::from_value::<Vec<String>>(k.clone()).ok())
            .unwrap_or_default(),
        kind_info: m.get("kind_info").and_then(Value::as_object).cloned(),
        disabled: if deprecated {
            Some(true)
        } else {
            m.get("disabled").and_then(Value::as_bool)
        },
        tool_call: m.get("tool_call").and_then(Value::as_bool),
        reasoning: m.get("reasoning").and_then(reasoning),
        reasoning_options: reasoning_options(m),
        default_effort: default_effort(m),
        canonical_model_id: text(m, "canonical_model_id")
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        toolset: text(m, "toolset")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| default_model_toolset(model_id).map(str::to_owned)),
        variants,
        ..ModelFields::default()
    }
}

/// `reasoning`: a bool, or an object, which reasons when it has no `enabled` and otherwise says what its `enabled`
/// says. An `enabled` that isn't a bool says nothing, so it overwrites no held value.
fn reasoning(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        Value::Object(o) => o.get("enabled").map_or(Some(true), Value::as_bool),
        _ => None,
    }
}

/// A model's reasoning options: `reasoning_options`, a list ([`listed_options`]) or an object holding a list of
/// them under `effort`, `allowed_options` or `values`; when that gives none, the `reasoning` object's
/// `allowed_options`. Distinguishes unset (`None`) from an explicit empty list (`Some([])`).
fn reasoning_options(m: &Value) -> Option<Vec<String>> {
    match m.get("reasoning_options") {
        Some(Value::Object(o)) => {
            if let Some(opts) = ["effort", "allowed_options", "values"]
                .iter()
                .find_map(|key| o.get(*key).and_then(effort_array))
            {
                return Some(opts);
            }
        }
        Some(Value::Array(items)) => {
            if let Some(opts) = listed_options(items) {
                return Some(opts);
            }
        }
        _ => {}
    }
    m.get("reasoning")
        .and_then(|r| r.get("allowed_options"))
        .and_then(effort_array)
}

fn effort_array(value: &Value) -> Option<Vec<String>> {
    let arr = value.as_array()?;
    if arr.is_empty() {
        return Some(Vec::new());
    }
    let out = unique_effort_strings(arr);
    (!out.is_empty()).then_some(out)
}

/// The options a `reasoning_options` list gives, each once, in order: its strings, and the strings under `values`
/// of each item whose `type` is `effort`, the form models.dev writes. Returns `Some([])` for an explicit empty
/// list (`[]`) or an effort entry with an explicit empty `values: []`, and `None` when the list holds no
/// recognized effort entries (for example `[{"type": "effort"}]` with no `values` array).
fn listed_options(items: &[Value]) -> Option<Vec<String>> {
    if items.is_empty() {
        return Some(Vec::new());
    }
    let mut saw_explicit_empty_effort = false;
    let mut raw: Vec<&Value> = Vec::new();
    for item in items {
        match item {
            Value::String(_) => raw.push(item),
            _ if text(item, "type") == Some("effort") => {
                if let Some(values) = item.get("values").and_then(Value::as_array) {
                    if values.is_empty() {
                        saw_explicit_empty_effort = true;
                    }
                    raw.extend(values.iter());
                }
            }
            _ => {}
        }
    }
    let out = unique_effort_strings(raw);
    if !out.is_empty() || saw_explicit_empty_effort {
        Some(out)
    } else {
        None
    }
}

/// Optional default reasoning/effort level advertised by a snapshot model entry.
fn default_effort(m: &Value) -> Option<String> {
    fn from_obj(obj: &Value) -> Option<&str> {
        obj.get("default_effort")
            .or_else(|| obj.get("default"))
            .and_then(Value::as_str)
    }
    let from_options = match m.get("reasoning_options") {
        Some(Value::Object(_)) => m.get("reasoning_options").and_then(from_obj),
        Some(Value::Array(items)) => items
            .iter()
            .filter(|item| text(item, "type") == Some("effort"))
            .find_map(from_obj),
        _ => None,
    };
    text(m, "default_effort")
        .or_else(|| m.get("reasoning").and_then(from_obj))
        .or(from_options)
        .and_then(clean_effort_option)
}

fn clean_effort_option(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    (!trimmed.is_empty() && !trimmed.chars().any(char::is_control)).then(|| trimmed.to_owned())
}

/// Trimmed non-empty effort option ids with no control characters, each once in first-seen order.
fn unique_effort_strings<'a>(values: impl IntoIterator<Item = &'a Value>) -> Vec<String> {
    let mut seen = HashSet::new();
    values
        .into_iter()
        .filter_map(Value::as_str)
        .filter_map(clean_effort_option)
        .filter(|s| seen.insert(s.clone()))
        .collect()
}

/// The non-empty strings among `values`, each once, in first-seen order. It takes linear time, since a refreshed
/// snapshot can hold a list of any length.
fn unique_strings<'a>(values: impl IntoIterator<Item = &'a Value>) -> Vec<String> {
    let mut seen = HashSet::new();
    values
        .into_iter()
        .filter_map(Value::as_str)
        .filter(|s| !s.is_empty() && seen.insert(*s))
        .map(str::to_owned)
        .collect()
}

/// The non-empty strings of a list; none for a value that isn't a list.
fn string_list(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn text<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::HeaderValues;

    #[test]
    fn npm_packages_map_to_wires_with_openai_chat_the_default() {
        assert_eq!(wire_for_npm(Some("@ai-sdk/openai")), "openai-responses");
        assert_eq!(
            wire_for_npm(Some("@ai-sdk/anthropic")),
            "anthropic-messages"
        );
        assert_eq!(wire_for_npm(Some("@ai-sdk/google")), "google");
        assert_eq!(
            wire_for_npm(Some("@ai-sdk/openai-compatible")),
            "openai-chat"
        );
        assert_eq!(wire_for_npm(Some("@someone/else")), "openai-chat");
        assert_eq!(wire_for_npm(None), "openai-chat");
    }

    #[test]
    fn a_models_dev_provider_becomes_an_entry() {
        let bytes = br#"{"acme": {"id": "acme", "name": "Acme", "npm": "@ai-sdk/anthropic", "api": "https://api.acme.example",
            "env": ["ACME_KEY"], "doc": "https://acme.example/docs",
            "models": {"m1": {"id": "m1", "name": "M1", "tool_call": true, "release_date": "2026-01-01",
                              "limit": {"context": 200000, "output": 8192},
                              "cost": {"input": 3, "output": 15, "cache_read": 0.3, "reasoning": 15},
                              "modalities": {"input": ["text", "image", "hologram"], "output": ["text"]}}}}}"#;
        let entries = Snapshot::parse(bytes, Source::Refreshed).unwrap().providers;
        let acme = &entries[0];
        assert_eq!((acme.id.as_str(), acme.source), ("acme", Source::Refreshed));
        assert_eq!(acme.wire.as_deref(), Some("anthropic-messages"));
        assert_eq!(
            acme.base_url,
            Some(Endpoint {
                url: "https://api.acme.example".into(),
                source: Source::Refreshed
            })
        );
        let m1 = &acme.models["m1"];
        assert_eq!(m1.source, Source::Refreshed);
        assert_eq!(
            m1.fields.limit.as_ref().and_then(|l| l.context),
            Some(200_000)
        );
        assert_eq!(
            m1.fields.cost.as_ref().and_then(|c| c.cache_read),
            Some(0.3)
        );
        assert_eq!(
            m1.fields.modalities.as_ref().unwrap().input,
            [Modality::Text, Modality::Image]
        );
    }

    /// One snapshot provider `a` holding one model `m`.
    fn one_model(model: Value) -> ModelFields {
        let bytes = serde_json::json!({ "a": { "models": { "m": model } } }).to_string();
        let mut providers = Snapshot::parse(bytes.as_bytes(), Source::Refreshed)
            .unwrap()
            .providers;
        providers.remove(0).models.remove("m").unwrap().fields
    }

    #[test]
    fn a_snapshot_names_a_providers_env_vars_and_a_models_capabilities() {
        let bytes = br#"{"a": {"env": ["A_KEY", "", 7, "A_TOKEN"], "models": {"m": {"tool_call": true, "reasoning": false,
            "reasoning_options": ["low", "", 3, "high"], "default_effort": "low", "canonical_model_id": "lab/m"}}}}"#;
        let a = &Snapshot::parse(bytes, Source::Refreshed).unwrap().providers[0];
        assert_eq!(a.env, ["A_KEY", "A_TOKEN"]);
        let m = &a.models["m"].fields;
        assert_eq!((m.tool_call, m.reasoning), (Some(true), Some(false)));
        assert_eq!(
            m.reasoning_options.as_deref(),
            Some(&["low".to_owned(), "high".to_owned()][..])
        );
        assert_eq!(m.default_effort.as_deref(), Some("low"));
        assert_eq!(m.canonical_model_id.as_deref(), Some("lab/m"));
        let config = m.to_config(HeaderValues::Redacted);
        for key in ["tool_call", "canonical_model_id"] {
            assert!(config.get(key).is_none(), "{key}");
        }
        assert_eq!(config["reasoning"], serde_json::json!(false));
        assert_eq!(
            config["reasoning_options"],
            serde_json::json!(["low", "high"])
        );
        assert_eq!(config["default_effort"], serde_json::json!("low"));
    }

    #[test]
    fn a_reasoning_object_and_an_options_object_are_read() {
        let m = one_model(
            serde_json::json!({ "reasoning": { "allowed_options": ["off", "on"], "default": "on" } }),
        );
        assert_eq!(
            (
                m.reasoning,
                m.reasoning_options,
                m.default_effort.as_deref()
            ),
            (
                Some(true),
                Some(vec!["off".to_owned(), "on".to_owned()]),
                Some("on")
            )
        );
        let m = one_model(serde_json::json!({ "reasoning": { "enabled": false } }));
        assert_eq!((m.reasoning, m.reasoning_options), (Some(false), None));
        let explicit_empty = one_model(serde_json::json!({ "reasoning_options": [] }));
        assert_eq!(explicit_empty.reasoning_options, Some(Vec::new()));
        let explicit_empty_obj = one_model(
            serde_json::json!({ "reasoning": { "enabled": false, "allowed_options": [] } }),
        );
        assert_eq!(explicit_empty_obj.reasoning_options, Some(Vec::new()));
        for key in ["effort", "allowed_options", "values"] {
            let m = one_model(
                serde_json::json!({ "reasoning": { "allowed_options": ["fallback"] }, "reasoning_options": { key: ["max"], "default_effort": "max" } }),
            );
            assert_eq!(
                m.reasoning_options.as_deref(),
                Some(&["max".to_owned()][..]),
                "{key}"
            );
            assert_eq!(m.default_effort.as_deref(), Some("max"), "{key}");
        }
    }

    #[test]
    fn the_effort_values_of_a_models_dev_options_list_are_read() {
        let live = serde_json::json!([{ "type": "effort", "values": ["low", "medium", "high"], "default": "medium" }]);
        let m = one_model(serde_json::json!({ "reasoning_options": live }));
        assert_eq!(
            m.reasoning_options.as_deref(),
            Some(&["low".to_owned(), "medium".to_owned(), "high".to_owned()][..])
        );
        assert_eq!(m.default_effort.as_deref(), Some("medium"));
        let mixed = serde_json::json!([
            { "type": "toggle" },
            { "type": "budget_tokens", "values": ["not-an-effort"] },
            { "type": "effort", "values": ["high", null, "", 3, "low", "high"] },
            { "type": "effort", "values": "max" },
            { "type": "effort", "values": ["low", "max"] },
        ]);
        assert_eq!(
            one_model(serde_json::json!({ "reasoning_options": mixed }))
                .reasoning_options
                .as_deref(),
            Some(&["high".to_owned(), "low".to_owned(), "max".to_owned()][..])
        );
        let empty_effort = serde_json::json!([{ "type": "effort", "values": [] }]);
        assert_eq!(
            one_model(serde_json::json!({ "reasoning_options": empty_effort })).reasoning_options,
            Some(Vec::new())
        );
    }

    #[test]
    fn a_capability_of_an_unknown_type_is_left_out() {
        let bytes = br#"{"a": {"env": "A_KEY", "models": {"m": {"tool_call": "yes", "reasoning": 1,
            "reasoning_options": [{"type": "effort"}], "default_effort": "   ", "canonical_model_id": ""}}}}"#;
        let a = &Snapshot::parse(bytes, Source::Refreshed).unwrap().providers[0];
        assert!(a.env.is_empty());
        assert_eq!(a.models["m"].fields, ModelFields::default());
        for odd in [
            serde_json::json!("high"),
            serde_json::json!({ "effort": "high" }),
            serde_json::json!({ "effort": [""] }),
            serde_json::json!([""]),
            serde_json::json!(null),
        ] {
            assert_eq!(
                one_model(serde_json::json!({ "reasoning_options": odd })).reasoning_options,
                None
            );
        }
        assert_eq!(
            one_model(serde_json::json!({ "canonical_model_id": 4 })).canonical_model_id,
            None
        );
    }

    #[test]
    fn a_snapshot_that_does_not_parse_is_an_error() {
        for bad in [
            &b"not json"[..],
            b"[]",
            br#"{"a": {"models": []}}"#,
            br#"{"a": {"id": "b"}}"#,
            br#"{"-a": {}}"#,
        ] {
            assert!(
                Snapshot::parse(bad, Source::Refreshed).is_err(),
                "{}",
                String::from_utf8_lossy(bad)
            );
        }
        assert!(Snapshot::parse(br#"{"a": {"id": "a"}}"#, Source::Refreshed).is_ok());
    }

    #[test]
    fn gpt_5_and_codex_models_default_to_the_shell_toolset() {
        for id in [
            "gpt-5",
            "gpt-5.4",
            "gpt-5.6-sol",
            "gpt-6",
            "gpt-6-astra",
            "gpt-6.2-sol",
            "gpt-6.3-astra",
            "gpt-6.3-astra-fast",
            "openai/gpt-6.2-sol",
            "openai/gpt-6.3-astra#high",
            "gpt-5.3-codex",
            "codex-mini-latest",
            "openai/gpt-5.5",
            "openai/gpt-5.4-fast",
            "openai/gpt-5.3-codex:high",
            "openai/gpt-5.4#fast",
            "openai/gpt-5.4@2026-01",
        ] {
            assert_eq!(default_model_toolset(id), Some("shell"), "{id}");
        }
        for id in [
            "claude-sonnet-4-6",
            "deepseek-chat",
            "gemini-4-neon",
            "gpt-4o",
            "gpt-4.5-preview",
            "gpt-5x",
            "o3",
            "gpt-5-realtime-preview",
            "gpt-6-realtime",
            "gpt-6-audio",
            "gpt-5-audio",
            "gpt-5-embedding",
            "gpt-5-tts",
            "gpt-5-whisper",
            "gpt-5-image",
            "gpt-5-moderation",
            "gpt-5-transcribe",
            "",
        ] {
            assert_eq!(default_model_toolset(id), None, "{id}");
        }
    }

    #[test]
    fn a_written_toolset_is_kept_and_an_unwritten_one_defaults_by_id_or_key() {
        let structured = one_model(serde_json::json!({ "id": "gpt-5.4", "toolset": "structured" }));
        assert_eq!(structured.toolset.as_deref(), Some("structured"));
        let by_id = one_model(serde_json::json!({ "id": "gpt-5.4" }));
        assert_eq!(by_id.toolset.as_deref(), Some("shell"));
        let bytes = br#"{"a": {"models": {"gpt-5.4": {}, "claude-sonnet-4-6": {}}}}"#;
        let a = &Snapshot::parse(bytes, Source::Refreshed).unwrap().providers[0];
        assert_eq!(
            a.models["gpt-5.4"].fields.toolset.as_deref(),
            Some("shell"),
            "by key"
        );
        assert_eq!(a.models["claude-sonnet-4-6"].fields.toolset, None);
    }

    #[test]
    fn experimental_modes_v1_read_fast_and_ultrafast_only() {
        let m = one_model(
            serde_json::json!({ "id": "gpt-6.2-sol", "experimental": { "modes": {
            "fast": { "provider": { "body": { "service_tier": "priority" }, "headers": { "x-fast": "1", "x-skip": 7 } }, "cost": { "input": 2.5, "output": 5 } },
            "ultrafast": { "provider": { "body": { "service_tier": "ultra" } }, "cost": { "input": 3.5 } },
            "pro": { "provider": { "body": { "service_tier": "pro" } } } } } }),
        );
        assert_eq!(
            m.variants.keys().cloned().collect::<Vec<_>>(),
            ["fast", "ultrafast"]
        );
        let fast = &m.variants["fast"];
        assert_eq!(
            fast.body.as_ref().unwrap().get("service_tier").unwrap(),
            "priority"
        );
        assert_eq!(fast.headers.0.get("x-fast").map(String::as_str), Some("1"));
        assert!(!fast.headers.0.contains_key("x-skip"));
        assert_eq!(fast.cost.as_ref().and_then(|c| c.input), Some(2.5));
        assert_eq!(
            m.variants["ultrafast"].cost.as_ref().and_then(|c| c.output),
            None
        );
        assert_eq!(
            m.variants["ultrafast"]
                .body
                .as_ref()
                .unwrap()
                .get("service_tier")
                .unwrap(),
            "ultra"
        );
    }

    #[test]
    fn experimental_modes_v1_anthropic_speed_body_and_cost() {
        let m = one_model(
            serde_json::json!({ "id": "claude-opus-5-5", "experimental": { "modes": { "fast": { "provider": { "body": { "speed": "fast" } }, "cost": { "input": 9, "output": 18 } } } } }),
        );
        let fast = &m.variants["fast"];
        assert_eq!(fast.body.as_ref().unwrap().get("speed").unwrap(), "fast");
        assert_eq!(
            fast.cost.as_ref().map(|c| (c.input, c.output)),
            Some((Some(9.0), Some(18.0)))
        );
    }

    #[test]
    fn experimental_modes_v2_body_and_headers_and_empty_bodies_skipped() {
        let m = one_model(
            serde_json::json!({ "experimental": { "modes": { "fast": { "body": { "speed": "fast" }, "headers": { "x-v2": "yes" } } } } }),
        );
        assert_eq!(
            m.variants["fast"].headers.0.get("x-v2").map(String::as_str),
            Some("yes")
        );
        assert_eq!(
            m.variants["fast"]
                .body
                .as_ref()
                .unwrap()
                .get("speed")
                .unwrap(),
            "fast"
        );
        let empty = one_model(
            serde_json::json!({ "experimental": { "modes": { "fast": { "provider": { "body": {} } }, "ultrafast": { "cost": { "input": 1 } } } } }),
        );
        assert!(empty.variants.is_empty());
        let missing = one_model(
            serde_json::json!({ "experimental": { "modes": { "fast": { "provider": { "headers": { "x": "y" } } } } } }),
        );
        assert!(missing.variants.is_empty());
    }
}
