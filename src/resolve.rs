//! Resolving a concrete model ref against merged provider entries.
//!
//! This module accepts only the concrete form `<provider>["@"<account>]"/"<model>["#"<variant>]`,
//! and refuses a scheme or a role by name rather than guessing.
//!
//! [`ProviderEntry`] and [`ModelEntry`] are this crate's [`entry`](crate::entry) types. `auth` is
//! an opaque credential descriptor owned by the caller; nothing here reads or executes it.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::{Map, Value};

use crate::entry::{Cost, ModelEntry, ProviderEntry};

/// The chat kind: a model that names no kinds serves chat.
pub const CHAT: &str = "chat";

/// A parsed concrete model ref.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRef {
    pub provider: String,
    pub account: Option<String>,
    pub model: String,
    pub variant: Option<String>,
}

impl ModelRef {
    /// `false` when the text is not the concrete grammar: a scheme (`pool:`, `chain:`) or a bare
    /// role is the kernel's to resolve before `models@1` sees it.
    pub fn parse(text: &str) -> Result<Self, ResolveError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(ResolveError::field("model", "the model ref is empty"));
        }
        let before_slash = text.split_once('/').map_or(text, |(head, _)| head);
        if let Some((scheme, _)) = before_slash.split_once(':') {
            return Err(ResolveError::field(
                "model",
                format!(
                    "'{scheme}:' is a model-ref scheme or a role, and the kernel resolves it before \
                     models@1: a request here names a concrete <provider>/<model>[#variant]"
                ),
            ));
        }
        let (provider_part, rest) = text.split_once('/').ok_or_else(|| {
            ResolveError::field(
                "model",
                format!("'{text}' is a role or a bare scheme, which the kernel resolves (a model ref is <provider>[@<account>]/<model>[#variant])"),
            )
        })?;
        let (provider, account) = match provider_part.split_once('@') {
            Some((provider, account)) => (provider, Some(account)),
            None => (provider_part, None),
        };
        if provider.is_empty() || !is_name(provider) {
            return Err(ResolveError::field(
                "model",
                format!(
                    "'{provider}' is not a provider id (a model ref is <provider>[@<account>]/<model>[#variant])"
                ),
            ));
        }
        if let Some(account) = account
            && (account.is_empty() || !is_name(account))
        {
            return Err(ResolveError::field(
                "model",
                format!(
                    "'{account}' is not an account label (a model ref is <provider>[@<account>]/<model>[#variant])"
                ),
            ));
        }
        let (model, variant) = match rest.split_once('#') {
            Some((model, variant)) => (model, Some(variant)),
            None => (rest, None),
        };
        if model.is_empty() || model.contains(['#', '@']) || model.chars().any(char::is_whitespace)
        {
            return Err(ResolveError::field(
                "model",
                format!(
                    "'{model}' is not a model id (a model ref is <provider>[@<account>]/<model>[#variant])"
                ),
            ));
        }
        if let Some(variant) = variant
            && (variant.is_empty() || !is_name(variant))
        {
            return Err(ResolveError::field(
                "model",
                format!(
                    "'{variant}' is not a variant name (a model ref is <provider>[@<account>]/<model>[#variant])"
                ),
            ));
        }
        Ok(Self {
            provider: provider.to_string(),
            account: account.map(str::to_string),
            model: model.to_string(),
            variant: variant.map(str::to_string),
        })
    }

    /// The canonical ref, with the account when there is one.
    pub fn to_ref(&self) -> String {
        let mut text = self.provider.clone();
        if let Some(account) = &self.account {
            text.push('@');
            text.push_str(account);
        }
        text.push('/');
        text.push_str(&self.model);
        if let Some(variant) = &self.variant {
            text.push('#');
            text.push_str(variant);
        }
        text
    }
}

/// Names inside a ref (provider ids, account labels, variants): the ref grammar.
fn is_name(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphanumeric() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// A parse or resolve failure, shaped for `ErrorDetail` (an `INVALID_ARGUMENT`, with `field`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolveError {
    pub field: String,
    pub message: String,
}

impl ResolveError {
    pub fn field(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.field, self.message)
    }
}

impl std::error::Error for ResolveError {}

/// A ref resolved to the entry that runs it.
#[derive(Clone)]
pub struct Resolved<'a> {
    pub provider: &'a ProviderEntry,
    pub model: &'a ModelEntry,
    /// The model's key in the provider's `models` map, which a send names as `HttpFetchRequest.model_id`.
    pub model_key: &'a str,
    /// The parsed ref, with its account and variant.
    pub parsed: ModelRef,
    /// The canonical ref: `<provider>[@<account>]/<model>[#<variant>]`.
    pub model_ref: String,
    /// The same ref with the provider's own model id, for the wire's encode.
    pub wire_ref: String,
    /// The wire id from the provider entry.
    pub wire: &'a str,
    pub base_url: &'a str,
    /// Provider, then model, then variant headers; a later layer replaces a name.
    pub headers: BTreeMap<String, String>,
    /// The same layers' body objects, deep-merged in that order.
    pub body: Option<Value>,
}

/// `Debug` names the merged headers and never prints their values: a header may carry a secret.
impl fmt::Debug for Resolved<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Resolved")
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("model_key", &self.model_key)
            .field("parsed", &self.parsed)
            .field("model_ref", &self.model_ref)
            .field("wire_ref", &self.wire_ref)
            .field("wire", &self.wire)
            .field("base_url", &self.base_url)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("body", &self.body)
            .finish()
    }
}

impl Resolved<'_> {
    /// The active variant's cost when its variant names one, else the model's own cost.
    pub fn effective_cost(&self) -> Option<&Cost> {
        self.parsed
            .variant
            .as_ref()
            .and_then(|v| self.model.fields.variants.get(v))
            .and_then(|vf| vf.cost.as_ref())
            .or(self.model.fields.cost.as_ref())
    }

    /// Whether the model serves the request's kind; an empty kind is chat.
    pub fn serves(&self, kind: &str) -> bool {
        let wanted = if kind.is_empty() { CHAT } else { kind };
        let kinds = &self.model.fields.kinds;
        if kinds.is_empty() {
            return wanted == CHAT;
        }
        kinds.iter().any(|served| served == wanted)
    }
}

/// The model named by key, by its provider model id, or by one of its aliases.
fn find_model<'a>(provider: &'a ProviderEntry, name: &str) -> Option<(&'a String, &'a ModelEntry)> {
    provider.models.get_key_value(name).or_else(|| {
        provider.models.iter().find(|(_, entry)| {
            entry.fields.model_id.as_deref() == Some(name)
                || entry.fields.aliases.iter().any(|alias| alias == name)
        })
    })
}

/// Resolve a concrete model ref against the merged entries.
pub fn resolve<'a>(entries: &'a [ProviderEntry], text: &str) -> Result<Resolved<'a>, ResolveError> {
    let mut parsed = parse_ref(text)?;
    let provider = entries
        .iter()
        .find(|entry| entry.id == parsed.provider)
        .ok_or_else(|| {
            ResolveError::field(
                "model",
                format!(
                    "provider '{}' is not in the merged provider catalog",
                    parsed.provider
                ),
            )
        })?;
    let direct = find_model(provider, &parsed.model);
    let (model_key, model) = match direct {
        Some(found) => found,
        None if parsed.variant.is_none() => {
            let mut sugar: Option<(&str, &String, &ModelEntry)> = None;
            for suffix in ["fast", "ultrafast"] {
                let Some(base_name) = parsed.model.strip_suffix(&format!("-{suffix}")) else {
                    continue;
                };
                if base_name.is_empty() {
                    continue;
                }
                if let Some((base_key, base_model)) = find_model(provider, base_name)
                    && base_model.fields.variants.contains_key(suffix)
                {
                    sugar = Some((suffix, base_key, base_model));
                    break;
                }
            }
            match sugar {
                Some((suffix, base_key, base_model)) => {
                    parsed.model = base_key.clone();
                    parsed.variant = Some(suffix.to_string());
                    (base_key, base_model)
                }
                None => {
                    let known: Vec<&str> = provider.models.keys().map(String::as_str).collect();
                    return Err(ResolveError::field(
                        "model",
                        format!(
                            "model '{}' is not in provider '{}'; its models are: {}",
                            parsed.model,
                            provider.id,
                            if known.is_empty() {
                                "none".to_string()
                            } else {
                                known.join(", ")
                            }
                        ),
                    ));
                }
            }
        }
        None => {
            let known: Vec<&str> = provider.models.keys().map(String::as_str).collect();
            return Err(ResolveError::field(
                "model",
                format!(
                    "model '{}' is not in provider '{}'; its models are: {}",
                    parsed.model,
                    provider.id,
                    if known.is_empty() {
                        "none".to_string()
                    } else {
                        known.join(", ")
                    }
                ),
            ));
        }
    };
    if model.fields.disabled == Some(true) {
        return Err(ResolveError::field(
            "model",
            format!(
                "model '{}' is disabled in provider '{}'",
                parsed.model, provider.id
            ),
        ));
    }
    let base_url = provider
        .base_url
        .as_ref()
        .map(|endpoint| endpoint.url.trim())
        .filter(|url| !url.is_empty())
        .ok_or_else(|| {
            ResolveError::field(
                "base_url",
                format!(
                    "provider '{}' has no base_url: a provider not in the catalog needs \
                     wire, base_url and at least one model",
                    provider.id
                ),
            )
        })?;
    let wire = provider.wire.as_deref().unwrap_or_default();
    if wire.is_empty() {
        return Err(ResolveError::field(
            "wire",
            format!(
                "provider '{}' names no wire, so no request can be encoded for it",
                provider.id
            ),
        ));
    }
    let variant = match &parsed.variant {
        Some(name) => Some(model.fields.variants.get(name).ok_or_else(|| {
            let known: Vec<&str> = model.fields.variants.keys().map(String::as_str).collect();
            ResolveError::field(
                "model",
                format!(
                    "model '{}' has no variant '{}'; its variants are: {}",
                    parsed.model,
                    name,
                    if known.is_empty() {
                        "none".to_string()
                    } else {
                        known.join(", ")
                    }
                ),
            )
        })?),
        None => None,
    };
    let mut headers = provider.headers.0.clone();
    layer_headers(&mut headers, &model.fields.headers.0);
    if let Some(variant) = variant {
        layer_headers(&mut headers, &variant.headers.0);
    }
    let mut body = provider.body.clone().map(Value::Object);
    let mut bodies: Vec<&Map<String, Value>> = Vec::new();
    if let Some(body) = &model.fields.body {
        bodies.push(body);
    }
    if let Some(body) = variant.and_then(|variant| variant.body.as_ref()) {
        bodies.push(body);
    }
    for extra in bodies {
        merge_body(&mut body, extra);
    }
    let model_id = model
        .fields
        .model_id
        .as_deref()
        .filter(|id| !id.is_empty())
        .unwrap_or(&parsed.model);
    let mut wire_ref = parsed.clone();
    wire_ref.model = model_id.to_string();
    let model_ref = parsed.to_ref();
    Ok(Resolved {
        provider,
        model,
        model_key,
        parsed,
        model_ref,
        wire_ref: wire_ref.to_ref(),
        wire,
        base_url,
        headers,
        body,
    })
}

/// Parse a concrete ref; the public name for [`ModelRef::parse`].
pub fn parse_ref(text: &str) -> Result<ModelRef, ResolveError> {
    ModelRef::parse(text)
}

fn merge_body(into: &mut Option<Value>, extra: &Map<String, Value>) {
    let Value::Object(map) = into.get_or_insert_with(|| Value::Object(Map::new())) else {
        return;
    };
    merge_object(map, extra);
}

/// Lay a higher layer's headers over a lower one's: a name replaces the lower layer's of the same
/// name in any letter case, since header names are case-insensitive.
fn layer_headers(into: &mut BTreeMap<String, String>, layer: &BTreeMap<String, String>) {
    for (name, value) in layer {
        into.retain(|existing, _| !existing.eq_ignore_ascii_case(name));
        into.insert(name.clone(), value.clone());
    }
}

pub(crate) fn merge_object(into: &mut Map<String, Value>, extra: &Map<String, Value>) {
    for (key, value) in extra {
        match (into.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(extra)) => merge_object(existing, extra),
            _ => {
                into.insert(key.clone(), value.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Source;
    use crate::entry::{Cost, Endpoint, Headers, ModelFields};

    use super::*;

    fn fields(fields: ModelFields) -> ModelEntry {
        ModelEntry {
            source: Source::User,
            fields,
        }
    }

    fn object(value: Value) -> Map<String, Value> {
        match value {
            Value::Object(map) => map,
            other => panic!("not an object: {other}"),
        }
    }

    fn model(id: &str) -> ModelEntry {
        fields(ModelFields {
            model_id: Some(id.to_string()),
            ..Default::default()
        })
    }

    fn entry() -> ProviderEntry {
        let mut models = BTreeMap::new();
        models.insert("m1".to_string(), model("acme-model-2026"));
        let mut variants = BTreeMap::new();
        variants.insert(
            "high".to_string(),
            ModelFields {
                headers: Headers(BTreeMap::from([(
                    "x-variant".to_string(),
                    "high".to_string(),
                )])),
                body: Some(object(serde_json::json!({"nested": {"variant": true}}))),
                ..Default::default()
            },
        );
        models.insert(
            "m2".to_string(),
            fields(ModelFields {
                variants,
                ..Default::default()
            }),
        );
        models.insert(
            "off".to_string(),
            fields(ModelFields {
                disabled: Some(true),
                ..Default::default()
            }),
        );
        models.insert(
            "embed".to_string(),
            fields(ModelFields {
                kinds: vec!["embedding".to_string()],
                ..Default::default()
            }),
        );
        let mut provider = ProviderEntry::new("acme", Source::User);
        provider.wire = Some("openai-chat".to_string());
        provider.base_url = Some(Endpoint {
            url: "https://api.acme.test/v1".to_string(),
            source: Source::User,
        });
        provider.models = models;
        provider.headers = Headers(BTreeMap::from([(
            "x-provider".to_string(),
            "p".to_string(),
        )]));
        provider.body = Some(object(
            serde_json::json!({"nested": {"provider": true}, "top": 1}),
        ));
        provider
    }

    #[test]
    fn a_concrete_ref_resolves_to_its_entry_and_the_wire_gets_the_providers_model_id() {
        let entries = [entry()];
        let resolved = resolve(&entries, "acme/m1").expect("a resolved ref");
        assert_eq!(resolved.provider.id, "acme");
        assert_eq!(resolved.wire, "openai-chat");
        assert_eq!(resolved.base_url, "https://api.acme.test/v1");
        assert_eq!(resolved.model_ref, "acme/m1");
        assert_eq!(resolved.wire_ref, "acme/acme-model-2026");
        assert!(resolved.serves("chat"));
        assert!(!resolved.serves("embedding"));
    }

    #[test]
    fn an_account_stays_in_the_ref_and_a_variant_layers_headers_and_body() {
        let entries = [entry()];
        let resolved = resolve(&entries, "acme@work/m2#high").expect("a resolved ref");
        assert_eq!(resolved.model_ref, "acme@work/m2#high");
        assert_eq!(
            resolved.headers.get("x-provider").map(String::as_str),
            Some("p")
        );
        assert_eq!(
            resolved.headers.get("x-variant").map(String::as_str),
            Some("high")
        );
        let body = resolved.body.expect("a merged body");
        assert_eq!(body["top"], 1);
        assert_eq!(body["nested"]["provider"], true);
        assert_eq!(body["nested"]["variant"], true);
        let resolved = resolve(&entries, "acme/m2").expect("a resolved ref");
        let body = resolved.body.expect("a merged body");
        assert!(body.pointer("/nested/variant").is_none());
    }

    #[test]
    fn a_model_may_be_found_by_the_providers_own_id() {
        let entries = [entry()];
        let resolved = resolve(&entries, "acme/acme-model-2026").expect("a resolved ref");
        assert_eq!(resolved.model_ref, "acme/acme-model-2026");
        assert_eq!(resolved.wire_ref, "acme/acme-model-2026");
    }

    #[test]
    fn an_unknown_provider_model_or_variant_is_an_invalid_argument_naming_the_field() {
        let entries = [entry()];
        let error = resolve(&entries, "nope/m1").expect_err("an unknown provider");
        assert_eq!(error.field, "model");
        assert!(error.message.contains("nope"));
        let error = resolve(&entries, "acme/nope").expect_err("an unknown model");
        assert!(error.message.contains("m1"), "{}", error.message);
        let error = resolve(&entries, "acme/m2#nope").expect_err("an unknown variant");
        assert!(error.message.contains("high"), "{}", error.message);
        let error = resolve(&entries, "acme/m1#nope").expect_err("a model with no variants");
        assert!(error.message.contains("none"), "{}", error.message);
        let error = resolve(&entries, "acme/off").expect_err("a disabled model");
        assert!(error.message.contains("disabled"));
    }

    #[test]
    fn a_scheme_or_a_role_is_the_kernels_to_resolve() {
        for text in ["chain:fast", "pool:claude/opus", "auto", "fast"] {
            let error = ModelRef::parse(text).expect_err("not a concrete ref");
            assert_eq!(error.field, "model");
        }
        assert!(
            parse_ref("pool:claude/opus")
                .expect_err("a scheme")
                .message
                .contains("pool:")
        );
    }

    #[test]
    fn a_provider_needs_a_base_url_and_a_wire() {
        let mut entries = vec![entry()];
        entries[0].base_url = None;
        let error = resolve(&entries, "acme/m1").expect_err("no base_url");
        assert_eq!(error.field, "base_url");
        entries[0].base_url = Some(Endpoint {
            url: "  ".to_string(),
            source: Source::User,
        });
        let error = resolve(&entries, "acme/m1").expect_err("an empty base_url");
        assert_eq!(error.field, "base_url");
        entries[0].base_url = Some(Endpoint {
            url: "https://api.acme.test".to_string(),
            source: Source::User,
        });
        entries[0].wire = None;
        let error = resolve(&entries, "acme/m1").expect_err("no wire");
        assert_eq!(error.field, "wire");
    }

    #[test]
    fn a_kind_the_model_does_not_serve_is_refused_by_the_caller() {
        let entries = [entry()];
        let resolved = resolve(&entries, "acme/embed").expect("a resolved ref");
        assert!(resolved.serves("embedding"));
        assert!(!resolved.serves(CHAT));
        let resolved = resolve(&entries, "acme/m1").expect("a resolved ref");
        assert!(resolved.serves(""));
    }

    #[test]
    fn the_ref_grammar_is_the_11_5_one() {
        assert!(ModelRef::parse("a/b").is_ok());
        assert!(ModelRef::parse("a-1.b_2/c-3.d_4#hi-5").is_ok());
        assert!(ModelRef::parse("a@work/b").is_ok());
        assert!(ModelRef::parse("").is_err());
        assert!(ModelRef::parse("a").is_err());
        assert!(ModelRef::parse("/b").is_err());
        assert!(ModelRef::parse("a@/b").is_err());
        assert!(ModelRef::parse("a/b#").is_err());
        assert_eq!(
            ModelRef::parse("a/b/c").map(|r| r.model),
            Ok("b/c".to_string())
        );
        assert_eq!(
            ModelRef::parse("a@w/b/c#v").map(|r| (r.model, r.variant)),
            Ok(("b/c".to_string(), Some("v".to_string())))
        );
        assert!(ModelRef::parse("a@w@x/b").is_err());
    }

    #[test]
    fn a_scheme_colon_counts_only_before_the_first_slash() {
        // `:` separates a scheme, and a `<model>` may hold it: ollama's `llama3:8b`, OpenRouter's `:free`.
        assert_eq!(
            ModelRef::parse("ollama/llama3:8b").map(|r| (r.provider, r.model)),
            Ok(("ollama".to_string(), "llama3:8b".to_string()))
        );
        assert_eq!(
            ModelRef::parse("openrouter/deepseek/r1:free#fast")
                .map(|r| (r.provider, r.model, r.variant)),
            Ok((
                "openrouter".to_string(),
                "deepseek/r1:free".to_string(),
                Some("fast".to_string())
            ))
        );
        // A scheme still needs its colon before the first slash.
        assert!(ModelRef::parse("pool:claude/opus").is_err());
        assert!(ModelRef::parse("chain:fast").is_err());
    }

    #[test]
    fn debug_names_a_header_and_never_prints_its_value() {
        let mut entries = vec![entry()];
        entries[0].headers = Headers(BTreeMap::from([(
            "x-api-key".to_string(),
            "sk-provider-secret".to_string(),
        )]));
        entries[0].models.get_mut("m1").expect("m1").fields.headers = Headers(BTreeMap::from([(
            "x-model-key".to_string(),
            "sk-model-secret".to_string(),
        )]));
        let resolved = resolve(&entries, "acme/m1").expect("a resolved ref");
        assert!(resolved.headers.contains_key("x-api-key"));
        for text in [
            format!("{:?}", entries[0]),
            format!("{:#?}", entries[0]),
            format!("{resolved:?}"),
            format!("{resolved:#?}"),
        ] {
            assert!(text.contains("x-api-key"), "{text}");
            assert!(!text.contains("sk-provider-secret"), "{text}");
            assert!(!text.contains("sk-model-secret"), "{text}");
        }
    }

    #[test]
    fn a_header_name_in_another_letter_case_still_takes_the_higher_layer() {
        let mut entries = vec![entry()];
        entries[0].headers = Headers(BTreeMap::from([(
            "x-beta".to_string(),
            "from-provider".to_string(),
        )]));
        entries[0].models.get_mut("m2").expect("m2").fields.headers = Headers(BTreeMap::from([(
            "X-Beta".to_string(),
            "from-model".to_string(),
        )]));
        let resolved = resolve(&entries, "acme/m2").expect("a resolved ref");
        let beta: Vec<_> = resolved
            .headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("x-beta"))
            .collect();
        assert_eq!(
            beta,
            vec![(&"X-Beta".to_string(), &"from-model".to_string())]
        );
        entries[0]
            .models
            .get_mut("m2")
            .expect("m2")
            .fields
            .variants
            .get_mut("high")
            .expect("high")
            .headers = Headers(BTreeMap::from([(
            "X-BETA".to_string(),
            "from-variant".to_string(),
        )]));
        let resolved = resolve(&entries, "acme/m2#high").expect("a resolved ref");
        let beta: Vec<_> = resolved
            .headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("x-beta"))
            .collect();
        assert_eq!(
            beta,
            vec![(&"X-BETA".to_string(), &"from-variant".to_string())]
        );
    }

    fn fast_providers() -> Vec<ProviderEntry> {
        let mut sol_variants = BTreeMap::new();
        sol_variants.insert(
            "fast".to_string(),
            ModelFields {
                cost: Some(Cost {
                    input: Some(2.0),
                    output: Some(4.0),
                    ..Default::default()
                }),
                headers: Headers(BTreeMap::from([("x-fast".to_string(), "1".to_string())])),
                body: Some(object(serde_json::json!({"service_tier": "priority"}))),
                ..Default::default()
            },
        );
        sol_variants.insert(
            "ultrafast".to_string(),
            ModelFields {
                cost: Some(Cost {
                    input: Some(3.0),
                    ..Default::default()
                }),
                headers: Headers(BTreeMap::from([("x-ultra".to_string(), "1".to_string())])),
                body: Some(object(serde_json::json!({"service_tier": "ultra"}))),
                ..Default::default()
            },
        );
        let mut openai_models = BTreeMap::new();
        openai_models.insert(
            "gpt-6.2-sol".to_string(),
            fields(ModelFields {
                model_id: Some("gpt-6.2-sol-wire".to_string()),
                cost: Some(Cost {
                    input: Some(1.0),
                    ..Default::default()
                }),
                variants: sol_variants,
                ..Default::default()
            }),
        );
        openai_models.insert(
            "foo".to_string(),
            fields(ModelFields {
                model_id: Some("foo-wire".to_string()),
                variants: BTreeMap::from([(
                    "fast".to_string(),
                    ModelFields {
                        body: Some(object(serde_json::json!({"from": "foo-variant"}))),
                        ..Default::default()
                    },
                )]),
                ..Default::default()
            }),
        );
        openai_models.insert(
            "foo-fast".to_string(),
            fields(ModelFields {
                model_id: Some("foo-fast-direct".to_string()),
                ..Default::default()
            }),
        );
        openai_models.insert("plain".to_string(), model("plain-wire"));
        let mut openai = ProviderEntry::new("openai", Source::User);
        openai.wire = Some("openai-chat".to_string());
        openai.base_url = Some(Endpoint {
            url: "https://api.openai.test/v1".to_string(),
            source: Source::User,
        });
        openai.models = openai_models;
        let mut claude_variants = BTreeMap::new();
        claude_variants.insert(
            "fast".to_string(),
            ModelFields {
                cost: Some(Cost {
                    input: Some(9.0),
                    ..Default::default()
                }),
                body: Some(object(serde_json::json!({"speed": "fast"}))),
                ..Default::default()
            },
        );
        let mut anthropic_models = BTreeMap::new();
        anthropic_models.insert(
            "claude-opus-5-5".to_string(),
            fields(ModelFields {
                model_id: Some("claude-opus-5-5-wire".to_string()),
                cost: Some(Cost {
                    input: Some(1.0),
                    ..Default::default()
                }),
                variants: claude_variants,
                ..Default::default()
            }),
        );
        let mut anthropic = ProviderEntry::new("anthropic", Source::User);
        anthropic.wire = Some("anthropic-messages".to_string());
        anthropic.base_url = Some(Endpoint {
            url: "https://api.anthropic.test/v1".to_string(),
            source: Source::User,
        });
        anthropic.models = anthropic_models;
        vec![openai, anthropic]
    }

    #[test]
    fn explicit_hash_fast_and_suffix_sugar_resolve_to_the_base_wire_id() {
        let entries = fast_providers();
        for (text, variant, header, tier, cost_input) in [
            ("openai/gpt-6.2-sol#fast", "fast", "x-fast", "priority", 2.0),
            ("openai/gpt-6.2-sol-fast", "fast", "x-fast", "priority", 2.0),
            (
                "openai/gpt-6.2-sol-ultrafast",
                "ultrafast",
                "x-ultra",
                "ultra",
                3.0,
            ),
        ] {
            let resolved = resolve(&entries, text).expect("a resolved ref");
            assert_eq!(resolved.model_key, "gpt-6.2-sol", "{text}");
            assert_eq!(resolved.parsed.model, "gpt-6.2-sol", "{text}");
            assert_eq!(resolved.parsed.variant.as_deref(), Some(variant), "{text}");
            assert_eq!(
                resolved.wire_ref,
                format!("openai/gpt-6.2-sol-wire#{variant}"),
                "{text}"
            );
            assert!(
                !resolved.wire_ref.contains("-fast") && !resolved.wire_ref.contains("-ultrafast"),
                "{text} {resolved:?}"
            );
            assert_eq!(
                resolved.headers.get(header).map(String::as_str),
                Some("1"),
                "{text}"
            );
            assert_eq!(
                resolved.body.as_ref().unwrap()["service_tier"],
                tier,
                "{text}"
            );
            assert_eq!(
                resolved.effective_cost().and_then(|c| c.input),
                Some(cost_input),
                "{text}"
            );
        }
        let resolved = resolve(&entries, "anthropic/claude-opus-5-5-fast").expect("anthropic fast");
        assert_eq!(resolved.wire_ref, "anthropic/claude-opus-5-5-wire#fast");
        assert_eq!(resolved.body.as_ref().unwrap()["speed"], "fast");
        assert_eq!(resolved.effective_cost().and_then(|c| c.input), Some(9.0));
        let plain = resolve(&entries, "openai/gpt-6.2-sol").expect("standard");
        assert_eq!(
            plain.effective_cost().and_then(|c| c.input),
            Some(1.0),
            "fallback to model cost"
        );
    }

    #[test]
    fn a_direct_model_named_with_fast_wins_and_unknown_suffix_is_not_found() {
        let entries = fast_providers();
        let resolved = resolve(&entries, "openai/foo-fast").expect("direct model wins");
        assert_eq!(resolved.model_key, "foo-fast");
        assert_eq!(resolved.parsed.variant, None);
        assert_eq!(resolved.wire_ref, "openai/foo-fast-direct");
        assert!(
            resolved.body.is_none(),
            "the foo fast variant must not layer onto the direct model"
        );
        let error = resolve(&entries, "openai/plain-fast").expect_err("no such variant");
        assert_eq!(error.field, "model");
        assert!(error.message.contains("plain-fast"), "{}", error.message);
    }
}
