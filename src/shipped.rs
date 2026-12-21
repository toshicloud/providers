//! The catalog compiled into the binary, `catalog/models.json`, and an index of what it says of each
//! provider: its endpoint, wire, auth type, credential environment variables and model aliases.
//!
//! The index also holds `zai-coding`, a bundled preset with a public endpoint that the snapshot doesn't list.
//! The local presets aren't in it: [`LOCAL_PRESETS`](crate::LOCAL_PRESETS) is their table.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use crate::entry::{Endpoint, Plan, PlanCost, Plans, ProviderEntry, Source, SubscriptionSwitch};
use crate::snapshot::{Snapshot, SnapshotError};

/// The shipped snapshot, in models.dev's shape.
pub const SHIPPED: &[u8] = include_bytes!("../catalog/models.json");

/// [`SHIPPED`]'s providers, read once.
pub fn shipped_providers() -> Result<&'static [ProviderEntry], SnapshotError> {
    static PROVIDERS: OnceLock<Result<Vec<ProviderEntry>, SnapshotError>> = OnceLock::new();
    match PROVIDERS.get_or_init(|| {
        Snapshot::parse(SHIPPED, Source::Shipped).map(|s| {
            let mut providers = s.providers;
            for entry in &mut providers {
                if entry.plans.is_none()
                    && let Some(sub) = subscription_plan_default(&entry.id)
                {
                    entry.plans = Some(Plans {
                        subscription: Some(sub),
                        ..Plans::default()
                    });
                }
            }
            providers
        })
    }) {
        Ok(providers) => Ok(providers),
        Err(error) => Err(error.clone()),
    }
}

/// What the shipped catalog says of one provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShippedProvider {
    pub id: &'static str,
    /// The provider's `https://` endpoint. Never one that may name a local address.
    pub catalog_endpoint: Option<&'static str>,
    pub wire: Option<&'static str>,
    /// The entry's `auth.type`; `api_key` for an entry that names none and has an endpoint.
    pub default_auth_type: Option<&'static str>,
    /// The environment variables that hold the provider's key, from a list vetted here, not the snapshot's.
    pub env_vars: &'static [&'static str],
    /// The auth types this provider offers, such as `api_key` alone or `api_key` with an account sign-in.
    pub auth_methods: &'static [&'static str],
    /// The aliases of each model that has any, by model id.
    pub model_aliases: BTreeMap<String, Vec<String>>,
}

impl ShippedProvider {
    /// The aliases of each model that has any, by model id.
    pub fn model_aliases(&self) -> &BTreeMap<String, Vec<String>> {
        &self.model_aliases
    }

    /// The auth types this provider offers.
    pub fn auth_methods(&self) -> &'static [&'static str] {
        self.auth_methods
    }

    /// The subscription plan this provider offers, when it has one by default.
    pub fn subscription_plan(&self) -> Option<Plan<SubscriptionSwitch>> {
        subscription_plan_default(self.id)
    }
}

/// The shipped provider `id`.
pub fn shipped_provider(id: &str) -> Option<&'static ShippedProvider> {
    shipped_index()
        .get(id)
        .or_else(|| cloud_shipped_index().get(id))
}

/// The subscription plan `id` gets by default, when it has one.
pub fn subscription_plan_default(id: &str) -> Option<Plan<SubscriptionSwitch>> {
    match id {
        "openai" => Some(Plan {
            label: Some("Continue with ChatGPT".to_owned()),
            auto_switch: Some(SubscriptionSwitch::Confirm),
            cost: Some(PlanCost::None),
            ..Plan::default()
        }),
        "zai-coding" => Some(Plan {
            disabled: Some(true),
            ..Plan::default()
        }),
        _ => None,
    }
}

/// The auth types provider `id` offers, given the `default_auth_type` its entry names.
fn shipped_auth_methods(id: &str, default_auth_type: Option<&str>) -> &'static [&'static str] {
    match id {
        "openrouter" => &["api_key", "openrouter"],
        "openai" => &["api_key", "chatgpt"],
        _ => match default_auth_type {
            Some("api_key") => &["api_key"],
            Some("none") => &["none"],
            Some("oauth") => &["oauth"],
            Some("command") => &["command"],
            _ => &[],
        },
    }
}

/// The built-in enterprise cloud presets by id, built once from [`crate::CLOUD_PRESETS`].
fn cloud_shipped_index() -> &'static HashMap<&'static str, ShippedProvider> {
    static INDEX: OnceLock<HashMap<&'static str, ShippedProvider>> = OnceLock::new();
    INDEX.get_or_init(|| {
        crate::presets::CLOUD_PRESETS
            .iter()
            .map(|p| {
                (
                    p.id,
                    ShippedProvider {
                        id: p.id,
                        catalog_endpoint: p.base_url,
                        wire: Some(p.wire),
                        default_auth_type: Some(p.auth),
                        env_vars: vetted_env_vars(p.id),
                        auth_methods: shipped_auth_methods(p.id, Some(p.auth)),
                        model_aliases: BTreeMap::new(),
                    },
                )
            })
            .collect()
    })
}

/// Every shipped provider by id, built once. A snapshot that doesn't read leaves only `zai-coding`.
pub fn shipped_index() -> &'static HashMap<&'static str, ShippedProvider> {
    static INDEX: OnceLock<HashMap<&'static str, ShippedProvider>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut index: HashMap<_, _> = shipped_providers()
            .unwrap_or_default()
            .iter()
            .map(|entry| (entry.id.as_str(), indexed(entry)))
            .collect();
        index.insert("zai-coding", zai_coding());
        index
    })
}

fn indexed(entry: &'static ProviderEntry) -> ShippedProvider {
    let catalog_endpoint = entry.base_url.as_ref().and_then(public_url);
    let default_auth_type = entry
        .auth
        .as_ref()
        .map(|a| a.kind.as_str())
        .or(catalog_endpoint.map(|_| "api_key"));
    ShippedProvider {
        id: &entry.id,
        catalog_endpoint,
        wire: entry.wire.as_deref(),
        default_auth_type,
        env_vars: vetted_env_vars(&entry.id),
        auth_methods: shipped_auth_methods(&entry.id, default_auth_type),
        model_aliases: entry
            .models
            .iter()
            .filter(|(_, model)| !model.fields.aliases.is_empty())
            .map(|(id, model)| (id.clone(), model.fields.aliases.clone()))
            .collect(),
    }
}

/// `endpoint`'s URL, when it is the shipped catalog's, `https://`, and may not name a local address, whether or
/// not its provider is enabled.
fn public_url(endpoint: &Endpoint) -> Option<&str> {
    let public = endpoint.source == Source::Shipped
        && endpoint.url.starts_with("https://")
        && !endpoint.may_name_local(false)
        && !endpoint.may_name_local(true);
    public.then_some(endpoint.url.as_str())
}

fn zai_coding() -> ShippedProvider {
    ShippedProvider {
        id: "zai-coding",
        catalog_endpoint: Some("https://api.z.ai/api/coding/paas/v4"),
        wire: Some("openai-chat"),
        default_auth_type: Some("api_key"),
        env_vars: vetted_env_vars("zai-coding"),
        auth_methods: shipped_auth_methods("zai-coding", Some("api_key")),
        model_aliases: BTreeMap::new(),
    }
}

/// The environment variables that hold provider `id`'s key; none for a provider not listed here.
pub fn vetted_env_vars(id: &str) -> &'static [&'static str] {
    match id {
        "anthropic" => &["ANTHROPIC_API_KEY"],
        "openai" => &["OPENAI_API_KEY"],
        "google" => &["GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY"],
        "ollama-cloud" => &["OLLAMA_API_KEY"],
        "deepseek" => &["DEEPSEEK_API_KEY"],
        "openrouter" => &["OPENROUTER_API_KEY"],
        "groq" => &["GROQ_API_KEY"],
        "mistral" => &["MISTRAL_API_KEY"],
        "xai" => &["XAI_API_KEY"],
        "zai" | "zai-coding" | "zai-coding-plan" => &["ZAI_API_KEY", "ZHIPU_API_KEY"],
        "togetherai" => &["TOGETHER_API_KEY"],
        "cerebras" => &["CEREBRAS_API_KEY"],
        "perplexity" => &["PERPLEXITY_API_KEY"],
        "cohere" => &["COHERE_API_KEY"],
        "deepinfra" => &["DEEPINFRA_API_KEY"],
        "fireworks-ai" => &["FIREWORKS_API_KEY"],
        "moonshotai" | "moonshotai-cn" => &["MOONSHOT_API_KEY"],
        "minimax" | "minimax-cn" => &["MINIMAX_API_KEY"],
        "venice" => &["VENICE_API_KEY"],
        "vercel" => &["AI_GATEWAY_API_KEY", "VERCEL_API_KEY"],
        "aihubmix" => &["AIHUBMIX_API_KEY"],
        "nvidia" => &["NVIDIA_API_KEY"],
        "huggingface" => &["HF_TOKEN", "HUGGINGFACE_API_KEY"],
        "siliconflow" | "siliconflow-cn" => &["SILICONFLOW_API_KEY"],
        "alibaba" | "alibaba-cn" => &["DASHSCOPE_API_KEY"],
        "sambanova" => &["SAMBANOVA_API_KEY"],
        "nebius" => &["NEBIUS_API_KEY"],
        "chutes" => &["CHUTES_API_KEY"],
        "novita-ai" => &["NOVITA_API_KEY"],
        "baseten" => &["BASETEN_API_KEY"],
        "zenmux" => &["ZENMUX_API_KEY"],
        "bedrock-api" => &["AWS_BEARER_TOKEN_BEDROCK"],
        "vertex-express" => &["VERTEX_API_KEY"],
        "azure-foundry" => &["AZURE_OPENAI_API_KEY"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(id: &str) -> &'static ShippedProvider {
        shipped_provider(id).unwrap_or_else(|| panic!("{id} is shipped"))
    }

    #[test]
    fn the_shipped_snapshot_reads_and_the_index_adds_zai_coding() {
        let providers = shipped_providers().unwrap();
        assert_eq!(providers.len(), 307);
        assert_eq!(shipped_index().len(), 308);
        for entry in providers {
            assert_eq!(get(&entry.id).id, entry.id);
        }
    }

    #[test]
    fn a_shipped_provider_answers_its_endpoint_wire_auth_and_env_vars() {
        for (id, endpoint, wire, env) in [
            (
                "ollama-cloud",
                "https://ollama.com/v1",
                "openai-chat",
                "OLLAMA_API_KEY",
            ),
            (
                "anthropic",
                "https://api.anthropic.com",
                "anthropic-messages",
                "ANTHROPIC_API_KEY",
            ),
        ] {
            let p = get(id);
            assert_eq!(
                (p.catalog_endpoint, p.wire, p.default_auth_type),
                (Some(endpoint), Some(wire), Some("api_key")),
                "{id}"
            );
            assert_eq!(p.env_vars, [env], "{id}");
        }
        let zai = get("zai-coding");
        assert_eq!(
            (zai.catalog_endpoint, zai.wire, zai.default_auth_type),
            (
                Some("https://api.z.ai/api/coding/paas/v4"),
                Some("openai-chat"),
                Some("api_key")
            )
        );
        assert_eq!(zai.env_vars.first(), Some(&"ZAI_API_KEY"));
    }

    #[test]
    fn only_a_shipped_snapshot_gives_a_model_aliases() {
        let read = |bytes: &[u8], source| Snapshot::parse(bytes, source).unwrap();
        let shipped = read(
            br#"{"a": {"models": {"m": {"aliases": ["sonnet", "", 7, "sonnet-latest", "sonnet"]}, "odd": {"aliases": "opus"}}}}"#,
            Source::Shipped,
        );
        assert_eq!(
            shipped.providers[0].models["m"].fields.aliases,
            ["sonnet", "sonnet-latest"]
        );
        let newer = read(
            br#"{"a": {"models": {"m": {"aliases": ["other"]}, "new": {"aliases": ["haiku"]}}}}"#,
            Source::Refreshed,
        );
        assert!(
            newer.providers[0]
                .models
                .values()
                .all(|m| m.fields.aliases.is_empty())
        );
        let aliases = vec!["sonnet".to_owned(), "sonnet-latest".to_owned()];
        let entry = shipped.providers.into_iter().next().unwrap();
        assert_eq!(
            indexed(Box::leak(Box::new(entry))).model_aliases(),
            &BTreeMap::from([("m".to_owned(), aliases)])
        );
    }

    #[test]
    fn an_unknown_provider_and_the_local_presets_are_not_shipped() {
        assert!(shipped_provider("nonexistent").is_none());
        for preset in crate::LOCAL_PRESETS {
            assert!(shipped_provider(preset.id).is_none(), "{}", preset.id);
        }
    }

    #[test]
    fn every_shipped_endpoint_is_https_and_never_local() {
        let check = |id: &str, endpoint: &Endpoint| {
            assert!(endpoint.url.starts_with("https://"), "{id}");
            assert!(
                !endpoint.may_name_local(false) && !endpoint.may_name_local(true),
                "{id}"
            );
        };
        for entry in shipped_providers().unwrap() {
            check(
                &entry.id,
                entry
                    .base_url
                    .as_ref()
                    .unwrap_or_else(|| panic!("{} has an endpoint", entry.id)),
            );
        }
        for (id, p) in shipped_index() {
            let url = p
                .catalog_endpoint
                .unwrap_or_else(|| panic!("{id} has an endpoint"));
            check(
                id,
                &Endpoint {
                    url: url.to_owned(),
                    source: Source::Shipped,
                },
            );
        }
    }

    #[test]
    fn only_a_shipped_https_url_is_a_catalog_endpoint() {
        let public = |url: &str, source| {
            public_url(&Endpoint {
                url: url.to_owned(),
                source,
            })
            .is_some()
        };
        assert!(public("https://api.acme.example/v1", Source::Shipped));
        assert!(!public("http://api.acme.example/v1", Source::Shipped));
        assert!(!public("http://127.0.0.1:11434/v1", Source::Shipped));
        for source in [Source::Refreshed, Source::User] {
            assert!(!public("https://api.acme.example/v1", source), "{source:?}");
        }
    }

    #[test]
    fn every_env_var_name_is_upper_case() {
        let valid = |name: &str| {
            !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        };
        for (id, p) in shipped_index() {
            assert!(
                p.env_vars.iter().all(|name| valid(name)),
                "{id}: {:?}",
                p.env_vars
            );
        }
    }

    #[test]
    fn the_cloud_presets_are_shipped_with_their_wire_auth_and_env_vars() {
        for preset in crate::presets::CLOUD_PRESETS {
            let p =
                shipped_provider(preset.id).unwrap_or_else(|| panic!("{} is shipped", preset.id));
            assert_eq!(p.wire, Some(preset.wire), "{}", preset.id);
            assert_eq!(p.catalog_endpoint, preset.base_url, "{}", preset.id);
            assert_eq!(p.default_auth_type, Some("api_key"), "{}", preset.id);
            assert_eq!(p.default_auth_type, Some(preset.auth), "{}", preset.id);
            assert_eq!(p.auth_methods(), &["api_key"], "{}", preset.id);
            assert_eq!(p.auth_methods, &["api_key"], "{}", preset.id);
            assert_eq!(p.env_vars, preset.env_vars, "{}", preset.id);
            assert_eq!(p.env_vars, vetted_env_vars(preset.id), "{}", preset.id);
            assert!(
                p.env_vars.iter().all(|name| !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')),
                "{}",
                preset.id
            );
        }
        let vertex = get("vertex-express");
        assert_eq!(
            vertex.catalog_endpoint,
            Some("https://aiplatform.googleapis.com/v1/publishers/google")
        );
        let url = vertex.catalog_endpoint.unwrap();
        assert!(url.starts_with("https://"));
        let endpoint = Endpoint {
            url: url.to_owned(),
            source: Source::Shipped,
        };
        assert!(!endpoint.may_name_local(false) && !endpoint.may_name_local(true));
        assert_eq!(get("bedrock-api").catalog_endpoint, None);
        assert_eq!(get("azure-foundry").catalog_endpoint, None);
    }

    #[test]
    fn openai_offers_chatgpt_sign_in_and_a_subscription_plan() {
        let p = get("openai");
        assert_eq!(p.auth_methods, &["api_key", "chatgpt"]);
        assert_eq!(p.auth_methods(), &["api_key", "chatgpt"]);
        assert_eq!(p.default_auth_type, Some("api_key"));
        let from_default = subscription_plan_default("openai").unwrap();
        assert_eq!(from_default.label.as_deref(), Some("Continue with ChatGPT"));
        assert_eq!(from_default.auto_switch, Some(SubscriptionSwitch::Confirm));
        assert_eq!(from_default.cost, Some(PlanCost::None));
        let from_provider = p.subscription_plan().unwrap();
        assert_eq!(
            from_provider.label.as_deref(),
            Some("Continue with ChatGPT")
        );
        assert_eq!(from_provider.auto_switch, Some(SubscriptionSwitch::Confirm));
        assert_eq!(from_provider.cost, Some(PlanCost::None));
        let entry = shipped_providers()
            .unwrap()
            .iter()
            .find(|entry| entry.id == "openai")
            .unwrap();
        let plans = entry.plans.as_ref().unwrap();
        let subscription = plans.subscription.as_ref().unwrap();
        assert_eq!(subscription.label.as_deref(), Some("Continue with ChatGPT"));
        assert_eq!(subscription.auto_switch, Some(SubscriptionSwitch::Confirm));
        assert_eq!(subscription.cost, Some(PlanCost::None));
    }

    #[test]
    fn openrouter_offers_its_own_auth_method() {
        let p = get("openrouter");
        assert_eq!(p.auth_methods, &["api_key", "openrouter"]);
        assert_eq!(p.auth_methods(), &["api_key", "openrouter"]);
        assert_eq!(p.default_auth_type, Some("api_key"));
    }
}
