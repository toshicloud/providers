use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use super::{Endpoint, HeaderValues, Headers, Source};

/// `tools`: whose tools the engine runs, the harness's (each call admitted by the kernel) or the agent's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tools {
    Harness,
    Own,
}

/// `transport`: how the wire reaches the provider, over HTTP or a WebSocket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    Http,
    Websocket,
}

/// The credential descriptor: the kind of credential the provider takes and where it is found.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Auth {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(rename = "ref", skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub refs: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<AuthCommand>,
}

/// `auth.command`: kernel-run command credential helper descriptor (managed and user layers only).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthCommand {
    pub command: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u64>,
}

/// Which Toshi tools to serve to an `acp` engine's agent over MCP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcpMcpMode {
    Off,
    Hybrid,
    All,
}

/// `acp`: the agent an `acp` engine starts, its command and arguments.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Acp {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forward_instructions: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forward_mcp: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_mode: Option<AcpMcpMode>,
}

/// Wire quirks, per provider and overridden per model, for providers that differ from the wire's defaults.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Compatibility {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_field: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_ids: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_parallel_tool_calls: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_as_text: Option<bool>,
}

/// `timeouts`. The outer `None` is "not set" (the default applies); `Some(None)` is `null`, meaning none.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeouts {
    #[serde(
        default,
        deserialize_with = "set",
        skip_serializing_if = "Option::is_none"
    )]
    pub header_ms: Option<Option<u64>>,
    #[serde(
        default,
        deserialize_with = "set",
        skip_serializing_if = "Option::is_none"
    )]
    pub chunk_ms: Option<Option<u64>>,
    #[serde(
        default,
        deserialize_with = "set",
        skip_serializing_if = "Option::is_none"
    )]
    pub total_ms: Option<Option<u64>>,
}

fn set<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Option<u64>>, D::Error> {
    Option::<u64>::deserialize(d).map(Some)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoSwitch {
    Allowed,
    Confirm,
    Never,
}

/// A subscription plan's `auto_switch`: confirm or never only, so work never moves onto or off a
/// subscription account without asking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubscriptionSwitch {
    Confirm,
    Never,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanCost {
    None,
    Catalog,
}

/// What an account on one plan gets (subscription, team, enterprise, api or local): its label, cost and
/// model overrides. `S` is the plan's `auto_switch` type.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan<S = AutoSwitch> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_switch: Option<S>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<PlanCost>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, ModelFields>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disabled: Option<bool>,
}

impl<S> Default for Plan<S> {
    fn default() -> Self {
        Self {
            label: None,
            auto_switch: None,
            cost: None,
            models: BTreeMap::new(),
            disabled: None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plans {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subscription: Option<Plan<SubscriptionSwitch>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team: Option<Plan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enterprise: Option<Plan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api: Option<Plan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local: Option<Plan>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limit {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<u64>,
}

/// Token prices in USD per 1,000,000 tokens: input, output, cache read and cache write.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cost {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
}

/// The `ModelFeatures` flags: what a model supports beyond plain text turns.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Features {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requires_preserved_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disable_codemode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_codemode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_tool_search: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_ptc: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_result_media: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Pdf,
    Audio,
    Video,
}

impl Modality {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "text" => Self::Text,
            "image" => Self::Image,
            "pdf" => Self::Pdf,
            "audio" => Self::Audio,
            "video" => Self::Video,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaLimits {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_pixels: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_per_request: Option<u64>,
}

/// What a model takes and returns: its input and output modalities and their media limits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Modalities {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input: Vec<Modality>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output: Vec<Modality>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits: Option<MediaLimits>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub token_estimate: BTreeMap<String, BTreeMap<String, f64>>,
}

/// A model entry's fields (`$defs/model`). A variant and a plan's model are partial entries of this shape.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFields {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<Limit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<Cost>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_ttl_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<Features>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compatibility: Option<Compatibility>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub variants: BTreeMap<String, ModelFields>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub toolset: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kinds: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind_info: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Modalities>,
    #[serde(default, skip_serializing_if = "Headers::is_empty")]
    pub headers: Headers,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<Map<String, Value>>,
    /// Whether the model supports reasoning/thinking (`None` = unknown, `Some(false)` = explicitly
    /// non-reasoning, `Some(true)` = reasoning supported, even when `reasoning_options` is empty).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<bool>,
    /// Ordered distinct selectable reasoning/effort option IDs for this model:
    /// `None` = unset/unknown; `Some([])` = explicitly no selectable options; `Some([...])` =
    /// ordered option IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_options: Option<Vec<String>>,
    /// Optional default reasoning/effort option ID when no explicit effort is pinned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_effort: Option<String>,
    /// Whether the model calls tools, as a catalog snapshot says. This and `canonical_model_id`
    /// are snapshot metadata only: a config can't set them, and [`ModelFields::to_config`] leaves
    /// them out.
    #[serde(skip)]
    pub tool_call: Option<bool>,
    /// The canonical id the snapshot gives the model.
    #[serde(skip)]
    pub canonical_model_id: Option<String>,
}

/// A model entry under a provider, with the source that set it.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelEntry {
    pub source: Source,
    pub fields: ModelFields,
}

/// A provider entry, as the catalog or a config layer gives it, with its source.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderEntry {
    pub id: String,
    pub source: Source,
    /// The catalog's `enabled` claim, when the entry came from `ProviderCatalog/List`: `None` for an entry
    /// `parse_providers` read, whose answer is `source`'s. The claim is kept as the catalog gave it; the kernel
    /// checks it against its own merged `providers` where it builds an endpoint, never here.
    pub enabled: Option<bool>,
    pub name: Option<String>,
    pub engine: Option<String>,
    pub tools: Option<Tools>,
    pub acp: Option<Acp>,
    pub wire: Option<String>,
    pub base_url: Option<Endpoint>,
    pub auth: Option<Auth>,
    pub account: Option<String>,
    pub headers: Headers,
    pub body: Option<Map<String, Value>>,
    pub compatibility: Option<Compatibility>,
    pub models: BTreeMap<String, ModelEntry>,
    pub plans: Option<Plans>,
    pub discover: Option<bool>,
    pub transport: Option<Transport>,
    pub compaction_blocks: Option<bool>,
    pub timeouts: Option<Timeouts>,
    /// The environment variables a catalog snapshot names for the provider's credential. Catalog metadata
    /// only: a config can't set it, and [`ProviderEntry::to_config`] leaves it out.
    pub env: Vec<String>,
}

impl ProviderEntry {
    /// Whether user or managed `providers` names this provider, read as the merged config that holds both.
    /// That is the one place "enabled" is computed for an entry the config parsed: the merged entry's source is
    /// the highest layer that names the provider, and `parse_providers` gives every entry a layer names that
    /// layer's source. An entry with no field, `"ollama": {}`, is enough. A project layer can't enable one
    /// (`providers` takes only the user and managed layers, so a project's entry is dropped before it gets
    /// here), nor can a catalog.
    ///
    /// An entry from `ProviderCatalog/List` answers the catalog's claim instead, kept in `enabled`: a config
    /// that names a provider but sets no field leaves its `base_url` a preset's, so the source alone would
    /// call it disabled. The kernel checks the claim against its own merged `providers` before it relies on it.
    pub fn enabled(&self) -> bool {
        self.enabled.unwrap_or_else(|| self.source.opens_local())
    }

    /// Whether this entry's `base_url` may name a local address: see [`Endpoint::may_name_local`].
    pub fn may_name_local(&self) -> bool {
        self.base_url
            .as_ref()
            .is_some_and(|b| b.may_name_local(self.enabled()))
    }

    /// Whether the provider's models are discovered: `discover` is on, and a local preset's address is
    /// not probed until its provider is [`enabled`](Self::enabled).
    pub fn discovers(&self) -> bool {
        self.discover == Some(true)
            && self
                .base_url
                .as_ref()
                .is_none_or(|b| !crate::is_local_preset(&b.url) || self.enabled())
    }

    /// An entry with only its id and source set.
    pub fn new(id: impl Into<String>, source: Source) -> Self {
        Self {
            id: id.into(),
            source,
            enabled: None,
            name: None,
            engine: None,
            tools: None,
            acp: None,
            wire: None,
            base_url: None,
            auth: None,
            account: None,
            headers: Headers::default(),
            body: None,
            compatibility: None,
            models: BTreeMap::new(),
            plans: None,
            discover: None,
            transport: None,
            compaction_blocks: None,
            timeouts: None,
            env: Vec::new(),
        }
    }

    /// The entry as one `providers.<id>` value in the config's form, the form [`crate::parse_providers`] reads: every
    /// field it sets, and none it leaves unset or empty. The id and the sources aren't part of it. Every header
    /// value, the provider's and each model's, variant's and plan model's, is [`crate::REDACTED`] unless `values` is
    /// [`HeaderValues::Included`].
    ///
    /// The redacted form is for the provider catalog's `List` answer only. It is never written back as config:
    /// its header values are the marker, which [`crate::parse_config_providers`] refuses.
    pub fn to_config(&self, values: HeaderValues) -> Value {
        let raw = RawProvider {
            name: self.name.clone(),
            engine: self.engine.clone(),
            tools: self.tools,
            acp: self.acp.clone(),
            wire: self.wire.clone(),
            base_url: self.base_url.as_ref().map(|b| b.url.clone()),
            auth: self.auth.clone(),
            account: self.account.clone(),
            headers: self.headers.clone(),
            body: self.body.clone(),
            compatibility: self.compatibility.clone(),
            models: self
                .models
                .iter()
                .map(|(id, m)| (id.clone(), m.fields.clone()))
                .collect(),
            plans: self.plans.clone(),
            discover: self.discover,
            transport: self.transport,
            compaction_blocks: self.compaction_blocks,
            timeouts: self.timeouts.clone(),
        };
        let mut config = serde_json::to_value(raw).unwrap_or(Value::Null);
        if values == HeaderValues::Included {
            include_headers(&self.headers, &mut config);
            for (id, model) in &self.models {
                if let Some(at) = config.get_mut("models").and_then(|m| m.get_mut(id)) {
                    model.fields.include_headers(at);
                }
            }
            if let Some(plans) = &self.plans {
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
                for (plan, models) in models {
                    for (id, model) in models.into_iter().flatten() {
                        if let Some(at) = config
                            .pointer_mut(&format!("/plans/{plan}/models/{}", pointer_step(id)))
                        {
                            model.include_headers(at);
                        }
                    }
                }
            }
        }
        config
    }
}

impl ModelFields {
    /// The model as one `models.<id>` value in the config's form: every field it sets, and none it leaves unset
    /// or empty. Every header value, the model's and each variant's, is [`crate::REDACTED`] unless `values` is
    /// [`HeaderValues::Included`].
    ///
    /// As with [`ProviderEntry::to_config`], the redacted form is never written back as config.
    pub fn to_config(&self, values: HeaderValues) -> Value {
        let mut config = serde_json::to_value(self).unwrap_or(Value::Null);
        if values == HeaderValues::Included {
            self.include_headers(&mut config);
        }
        config
    }

    /// Writes this model's header values, and its variants', over the redacted ones in `config`.
    fn include_headers(&self, config: &mut Value) {
        include_headers(&self.headers, config);
        for (name, variant) in &self.variants {
            if let Some(at) = config.get_mut("variants").and_then(|v| v.get_mut(name)) {
                variant.include_headers(at);
            }
        }
    }
}

/// Writes `headers`' values as `config`'s `headers`, when it has any.
fn include_headers(headers: &Headers, config: &mut Value) {
    if let (false, Some(config)) = (headers.is_empty(), config.as_object_mut()) {
        let values = headers
            .0
            .iter()
            .map(|(name, value)| (name.clone(), Value::String(value.clone())))
            .collect();
        config.insert("headers".into(), Value::Object(values));
    }
}

/// `key` as one JSON pointer step, `~` and `/` escaped.
fn pointer_step(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawProvider {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) engine: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tools: Option<Tools>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) acp: Option<Acp>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) wire: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) base_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) auth: Option<Auth>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) account: Option<String>,
    #[serde(default, skip_serializing_if = "Headers::is_empty")]
    pub(crate) headers: Headers,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) body: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) compatibility: Option<Compatibility>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) models: BTreeMap<String, ModelFields>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) plans: Option<Plans>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) discover: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) transport: Option<Transport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) compaction_blocks: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) timeouts: Option<Timeouts>,
}
