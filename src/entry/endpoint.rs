use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

#[allow(unused_imports)]
use super::{ModelFields, ProviderEntry};

/// Where an entry, or an entry's endpoint, came from.
///
/// There is no project variant: `providers` has `x-layers: [managed, user]`, so the kernel drops a project
/// layer's entry with a warning before anything reaches this type, since a project's config may not name a
/// provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The snapshot compiled into the binary.
    Shipped,
    /// A refreshed catalog snapshot persisted by the host: it sets only what its allowlist lets it
    /// over the shipped catalog.
    Refreshed,
    /// One of the built-in local presets (Ollama, LM Studio, vLLM, llama.cpp).
    Preset,
    /// The user config layer's `providers`.
    User,
    /// The managed config layer's `providers`.
    Managed,
    /// The config's `providers` read as one merged value, the user and managed layers together, where which of
    /// the two set a field isn't known. It opens a local address, as both of those layers do.
    Config,
    /// Another plugin's `providers` or `models` entry, which only adds an id nothing else holds.
    Plugin,
    /// A model listed from a provider's endpoint by discovery. Discovery adds models, never an endpoint.
    Discovered,
}

impl Source {
    /// Whether an endpoint from this source may name a loopback, private or link-local address by itself: a
    /// user or managed config layer may, and the merged config that holds both. The shipped or refreshed
    /// catalog may not, and a preset only on a provider those layers name ([`ProviderEntry::enabled`]).
    ///
    /// This is only the provenance half of the rule. Classifying the address, and refusing a metadata
    /// address from every source, is the kernel's egress decision.
    pub fn opens_local(self) -> bool {
        matches!(self, Self::User | Self::Managed | Self::Config)
    }
}

/// A provider's `base_url`, with the source that set it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    pub url: String,
    pub source: Source,
}

impl Endpoint {
    /// Whether this endpoint may name a loopback, private or link-local address: its source opens one, or
    /// the URL is a built-in local preset's own, or the shipped snapshot's, on an `enabled` provider. A
    /// refreshed catalog's or a plugin's URL is not the preset's, even when it spells the same address. The
    /// address check is the kernel's.
    pub fn may_name_local(&self, enabled: bool) -> bool {
        self.source.opens_local()
            || (enabled
                && matches!(self.source, Source::Preset | Source::Shipped)
                && crate::is_local_preset(&self.url))
    }

    /// The `${VAR}` placeholders in the URL, in order. The kernel resolves them; an unresolved one is a
    /// startup error naming the variable.
    pub fn placeholders(&self) -> Vec<&str> {
        let mut out = Vec::new();
        let mut rest = self.url.as_str();
        while let Some(start) = rest.find("${") {
            let after = &rest[start + 2..];
            let Some(end) = after.find('}') else { break };
            out.push(&after[..end]);
            rest = &after[end + 1..];
        }
        out
    }
}

/// Extra request headers. They may carry secrets (`x-secret`), so `Debug` prints the names only, and
/// serializing them writes every value as [`REDACTED`]: only [`ProviderEntry::to_config`] and
/// [`ModelFields::to_config`] with [`HeaderValues::Included`] write a value.
#[derive(Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct Headers(pub BTreeMap<String, String>);

/// What a header value is written as when it isn't asked for.
pub const REDACTED: &str = "<redacted>";

/// Whether `to_config` writes header values, or [`REDACTED`] in their place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeaderValues {
    #[default]
    Redacted,
    Included,
}

impl Serialize for Headers {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for name in self.0.keys() {
            map.serialize_entry(name, REDACTED)?;
        }
        map.end()
    }
}

impl Headers {
    /// Whether no header is set.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for Headers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.0.keys()).finish()
    }
}
