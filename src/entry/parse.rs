use std::collections::HashSet;
use std::fmt;

use serde::Deserialize;
use serde_json::{Map, Value};

use super::types::RawProvider;
use super::{
    Compatibility, Endpoint, Headers, ModelEntry, ModelFields, ProviderEntry, REDACTED, Source,
};

/// One provider entry that a config layer's `providers` couldn't type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryError {
    /// The provider id, or empty when `providers` itself isn't an object.
    pub provider: String,
    /// The entry's top-level key the refusal is under, or empty when it is the entry as a whole.
    pub field: String,
    /// What is wrong, in words from a closed set written here, never the parser's text: a `&'static str` holds
    /// no byte of the entry, so a caller can show it whatever the entry held.
    pub refusal: &'static str,
    /// The refusal at its path within the entry, as [`fmt::Display`] shows it. The path is names; the message
    /// never holds a value from the entry.
    pub message: String,
}

/// Why one entry is refused, before it is tagged with its provider id.
struct Refused {
    field: String,
    refusal: &'static str,
    message: String,
}

impl Refused {
    /// A check of the lib's own at `at`, a path under the top-level key `field`: the message is `<at> <refusal>`.
    fn at(field: &str, at: &str, refusal: &'static str) -> Self {
        Self {
            field: field.to_owned(),
            refusal,
            message: format!("{at} {refusal}"),
        }
    }

    fn of(self, provider: &str) -> EntryError {
        EntryError {
            provider: provider.to_owned(),
            field: self.field,
            refusal: self.refusal,
            message: self.message,
        }
    }
}

/// What serde's refusal of an entry says, as one phrase written here, picked by the kind of refusal. Serde's text
/// can quote the value it refused (a misplaced header value, an enum word), and no escaping of it holds against
/// every value, so the text is read for its kind and never copied.
fn serde_refusal(parser: &str) -> &'static str {
    const KINDS: [(&str, &str); 6] = [
        (
            "unknown variant",
            "the value isn't one of the words this field takes",
        ),
        (
            "invalid type",
            "the value has the wrong type for this field",
        ),
        ("unknown field", "it names a field this entry doesn't take"),
        ("missing field", "it lacks a field it needs"),
        ("duplicate field", "it sets a field twice"),
        (
            "invalid length",
            "the value has the wrong length for this field",
        ),
    ];
    KINDS
        .iter()
        .find(|(cue, _)| parser.starts_with(cue))
        .map_or("the value isn't one this field takes", |(_, says)| *says)
}

/// Serde's refusal of `value`, placed at the first top-level key that serde refuses alone: the field is that key
/// (or empty when no one key is refused alone, or the entry isn't an object), and the message names no value.
fn serde_refused(value: &Value, whole: &str) -> Refused {
    let alone = value.as_object().and_then(|entry| {
        entry.iter().find_map(|(key, field)| {
            let one = Value::Object(Map::from_iter([(key.clone(), field.clone())]));
            RawProvider::deserialize(&one)
                .err()
                .map(|e| (key.clone(), e.to_string()))
        })
    });
    match alone {
        Some((key, text)) => {
            let refusal = serde_refusal(&text);
            Refused {
                message: format!("{key}: {refusal}"),
                field: key,
                refusal,
            }
        }
        None => {
            let refusal = serde_refusal(whole);
            Refused {
                field: String::new(),
                refusal,
                message: refusal.to_owned(),
            }
        }
    }
}

impl fmt::Display for EntryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.provider.is_empty() {
            write!(f, "providers: {}", self.message)
        } else {
            write!(f, "providers.{}: {}", self.provider, self.message)
        }
    }
}

/// One layer's `providers`, typed: the entries that parsed and an error for each one that didn't.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Parsed {
    pub entries: Vec<ProviderEntry>,
    pub errors: Vec<EntryError>,
}

/// Types one config layer's `providers` object (user or managed), tagging every entry, endpoint and model
/// with `source`. Reading the layers, merging them in order and dropping a project layer's key are the
/// kernel's.
pub fn parse_providers(providers: &Value, source: Source) -> Parsed {
    let mut out = Parsed::default();
    let Some(map) = providers.as_object() else {
        out.errors.push(EntryError {
            provider: String::new(),
            field: String::new(),
            refusal: "is not an object",
            message: "is not an object".into(),
        });
        return out;
    };
    for (id, value) in map {
        match parse_one(id, value, source) {
            Ok(entry) => out.entries.push(entry),
            Err(refused) => out.errors.push(refused.of(id)),
        }
    }
    out
}

/// [`parse_providers`] for a config's `providers`, the user's, the managed or both merged: it also refuses an
/// entry with a header value that is the [`REDACTED`] marker, at any depth, since a config that holds the marker
/// was written from a redacted entry and would send the marker as the header's value. Then it refuses an entry
/// with a header value, at any depth, that isn't a reference (`${env:…}`, `${file:…}` or a credential source
/// ref), since a header value may be only a reference, which the kernel resolves at the send, and is never sent
/// as written. The marker is checked first, over the whole entry, so an entry that holds it is refused for it.
///
/// A reader of the provider catalog's `List` answer, whose header values are the marker, uses
/// [`parse_providers`], which doesn't refuse it.
pub fn parse_config_providers(providers: &Value, source: Source) -> Parsed {
    let mut parsed = parse_providers(providers, source);
    let entries = std::mem::take(&mut parsed.entries);
    for entry in entries {
        let marked =
            header_where(&entry, |value| value == REDACTED).map(|(field, at)| (field, at, MARKED));
        match marked.or_else(|| {
            header_where(&entry, |value| !is_header_ref(value))
                .map(|(field, at)| (field, at, NOT_A_HEADER_REF))
        }) {
            Some((field, at, refusal)) => parsed
                .errors
                .push(Refused::at(field, &at, refusal).of(&entry.id)),
            None => parsed.entries.push(entry),
        }
    }
    parsed
}

/// What the lib says of a header value that is the [`REDACTED`] marker, after the header's path.
const MARKED: &str = "holds the redaction marker, which a config or a plugin can't set as a value";

/// What the lib says of a header value that isn't a reference, after the header's path.
const NOT_A_HEADER_REF: &str =
    "must be a reference: ${env:…}, ${file:…}, keychain:, env:, file: or <scheme>://";

/// Whether a header value is a reference, as the config schema's pattern says: `${env:<name>}` or
/// `${file:<path>}` at its start, or a credential source ref.
fn is_header_ref(value: &str) -> bool {
    let placeholder = ["${env:", "${file:"]
        .iter()
        .find_map(|p| value.strip_prefix(p));
    placeholder.is_some_and(|rest| rest.find('}').is_some_and(|end| end > 0)) || is_ref(value)
}

/// The top-level key and the path of the first header whose value `bad` refuses: the provider's, then each
/// model's, variant's and plan model's.
fn header_where(
    entry: &ProviderEntry,
    bad: impl Fn(&str) -> bool + Copy,
) -> Option<(&'static str, String)> {
    if let Some(name) = first(&entry.headers, bad) {
        return Some(("headers", format!("headers.{name}")));
    }
    for (id, model) in &entry.models {
        if let Some(at) = in_model(&model.fields, bad) {
            return Some(("models", format!("models.{id}.{at}")));
        }
    }
    let plans = entry.plans.as_ref()?;
    let models = [
        (
            "subscription",
            plans.subscription.as_ref().map(|p| &p.models),
        ),
        ("team", plans.team.as_ref().map(|p| &p.models)),
        ("enterprise", plans.enterprise.as_ref().map(|p| &p.models)),
        ("api", plans.api.as_ref().map(|p| &p.models)),
        ("local", plans.local.as_ref().map(|p| &p.models)),
    ];
    models
        .into_iter()
        .find_map(|(plan, models)| {
            models.into_iter().flatten().find_map(|(id, model)| {
                in_model(model, bad).map(|at| format!("plans.{plan}.models.{id}.{at}"))
            })
        })
        .map(|at| ("plans", at))
}

fn in_model(model: &ModelFields, bad: impl Fn(&str) -> bool + Copy) -> Option<String> {
    if let Some(name) = first(&model.headers, bad) {
        return Some(format!("headers.{name}"));
    }
    model.variants.iter().find_map(|(name, variant)| {
        in_model(variant, bad).map(|at| format!("variants.{name}.{at}"))
    })
}

fn first(headers: &Headers, bad: impl Fn(&str) -> bool) -> Option<&str> {
    headers
        .0
        .iter()
        .find(|(_, value)| bad(value.as_str()))
        .map(|(name, _)| name.as_str())
}

fn parse_one(id: &str, value: &Value, source: Source) -> Result<ProviderEntry, Refused> {
    if !is_provider_id(id) {
        let refusal = "the id must match ^[A-Za-z0-9][A-Za-z0-9._-]*$";
        return Err(Refused {
            field: String::new(),
            refusal,
            message: refusal.to_owned(),
        });
    }
    let raw = RawProvider::deserialize(value).map_err(|e| serde_refused(value, &e.to_string()))?;
    check_raw(&raw)?;
    Ok(ProviderEntry {
        id: id.to_owned(),
        source,
        enabled: None,
        name: raw.name,
        engine: raw.engine,
        tools: raw.tools,
        acp: raw.acp,
        wire: raw.wire,
        base_url: raw.base_url.map(|url| Endpoint { url, source }),
        auth: raw.auth,
        account: raw.account,
        headers: raw.headers,
        body: raw.body,
        compatibility: raw.compatibility,
        models: raw
            .models
            .into_iter()
            .map(|(k, fields)| (k, ModelEntry { source, fields }))
            .collect(),
        plans: raw.plans,
        discover: raw.discover,
        transport: raw.transport,
        compaction_blocks: raw.compaction_blocks,
        timeouts: raw.timeouts,
        env: Vec::new(),
    })
}

/// The schema's checks that serde's types don't hold. Each refusal names the path, never the value there: a
/// credential reference, a label or a toolset can hold a secret pasted in the wrong place.
fn check_raw(raw: &RawProvider) -> Result<(), Refused> {
    if let Some(auth) = &raw.auth {
        // Labels first, so a ref under an invalid label is never named by that label.
        if auth.refs.keys().any(|k| !is_provider_id(k)) {
            return Err(Refused::at(
                "auth",
                "auth.refs",
                "has a label that doesn't match ^[A-Za-z0-9][A-Za-z0-9._-]*$",
            ));
        }
        const NOT_A_REF: &str = "is not keychain:, env:, file: or <scheme>://";
        if auth.reference.as_deref().is_some_and(|r| !is_ref(r)) {
            return Err(Refused::at("auth", "auth.ref", NOT_A_REF));
        }
        if let Some((label, _)) = auth.refs.iter().find(|(_, r)| !is_ref(r)) {
            return Err(Refused::at(
                "auth",
                &format!("auth.refs.{label}"),
                NOT_A_REF,
            ));
        }
        if let Some(cmd) = &auth.command {
            if cmd.command.is_empty() {
                return Err(Refused::at(
                    "auth",
                    "auth.command.command",
                    "must not be empty",
                ));
            }
            if cmd.timeout_ms.is_some_and(|ms| !(1..=60_000).contains(&ms)) {
                return Err(Refused::at(
                    "auth",
                    "auth.command.timeout_ms",
                    "must be between 1 and 60000",
                ));
            }
            if cmd.ttl_ms.is_some_and(|ms| ms > 86_400_000) {
                return Err(Refused::at(
                    "auth",
                    "auth.command.ttl_ms",
                    "must be at most 86400000",
                ));
            }
        }
    }
    if let Some(t) = &raw.timeouts {
        for (name, v) in [
            ("header_ms", t.header_ms),
            ("chunk_ms", t.chunk_ms),
            ("total_ms", t.total_ms),
        ] {
            if v == Some(Some(0)) {
                return Err(Refused::at(
                    "timeouts",
                    &format!("timeouts.{name}"),
                    "must be at least 1, or null for none",
                ));
            }
        }
    }
    check_compat(raw.compatibility.as_ref(), "compatibility", "compatibility")?;
    for (id, m) in &raw.models {
        check_model(m, "models", &format!("models.{id}"))?;
    }
    if let Some(plans) = &raw.plans {
        let by_plan = [
            (
                "subscription",
                plans.subscription.as_ref().map(|p| &p.models),
            ),
            ("team", plans.team.as_ref().map(|p| &p.models)),
            ("enterprise", plans.enterprise.as_ref().map(|p| &p.models)),
            ("api", plans.api.as_ref().map(|p| &p.models)),
            ("local", plans.local.as_ref().map(|p| &p.models)),
        ];
        // A plan's model is a partial model entry: the same checks as the provider's own models.
        for (plan, models) in by_plan {
            for (id, m) in models.into_iter().flatten() {
                check_model(m, "plans", &format!("plans.{plan}.models.{id}"))?;
            }
        }
    }
    Ok(())
}

fn check_compat(c: Option<&Compatibility>, field: &str, at: &str) -> Result<(), Refused> {
    if c.and_then(|c| c.max_parallel_tool_calls) == Some(0) {
        return Err(Refused::at(
            field,
            &format!("{at}.max_parallel_tool_calls"),
            "must be at least 1",
        ));
    }
    Ok(())
}

/// A model's checks at `at`, under the entry's top-level key `field`.
fn check_model(m: &ModelFields, field: &str, at: &str) -> Result<(), Refused> {
    if let Some(c) = &m.cost {
        for (name, v) in [
            ("input", c.input),
            ("output", c.output),
            ("cache_read", c.cache_read),
            ("cache_write", c.cache_write),
        ] {
            if v.is_some_and(|v| v < 0.0) {
                return Err(Refused::at(
                    field,
                    &format!("{at}.cost.{name}"),
                    "must be a number at least 0",
                ));
            }
        }
    }
    if m.toolset.as_deref().is_some_and(|t| !is_toolset(t)) {
        return Err(Refused::at(
            field,
            &format!("{at}.toolset"),
            "must match ^[a-z0-9]+([.-][a-z0-9]+)*$",
        ));
    }
    if let Some(options) = &m.reasoning_options {
        let mut seen = HashSet::with_capacity(options.len());
        for option in options {
            if !is_effort_option(option) {
                return Err(Refused::at(
                    field,
                    &format!("{at}.reasoning_options"),
                    "must hold non-empty option ids with no leading/trailing whitespace or control characters",
                ));
            }
            if !seen.insert(option.as_str()) {
                return Err(Refused::at(
                    field,
                    &format!("{at}.reasoning_options"),
                    "must not list the same option id twice",
                ));
            }
        }
    }
    if m.default_effort
        .as_deref()
        .is_some_and(|e| !is_effort_option(e))
    {
        return Err(Refused::at(
            field,
            &format!("{at}.default_effort"),
            "must be a non-empty option id with no leading/trailing whitespace or control characters",
        ));
    }
    check_compat(
        m.compatibility.as_ref(),
        field,
        &format!("{at}.compatibility"),
    )?;
    for (name, v) in &m.variants {
        check_model(v, field, &format!("{at}.variants.{name}"))?;
    }
    Ok(())
}

/// `^[A-Za-z0-9][A-Za-z0-9._-]*$`
pub fn is_provider_id(id: &str) -> bool {
    let mut chars = id.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// `^((keychain|env|file):|[a-z][a-z0-9+.-]*://)`
fn is_ref(r: &str) -> bool {
    if ["keychain:", "env:", "file:"]
        .iter()
        .any(|p| r.starts_with(p))
    {
        return true;
    }
    let Some((scheme, _)) = r.split_once("://") else {
        return false;
    };
    let mut chars = scheme.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '+' | '.' | '-'))
}

/// Non-empty reasoning/effort option id with no leading/trailing whitespace or control characters.
fn is_effort_option(value: &str) -> bool {
    !value.is_empty() && value.trim() == value && !value.chars().any(char::is_control)
}

/// `^[a-z0-9]+([.-][a-z0-9]+)*$`
fn is_toolset(t: &str) -> bool {
    !t.is_empty()
        && t.split(['.', '-']).all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        })
}
