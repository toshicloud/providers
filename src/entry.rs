//! Provider and model entries, the catalog's and the config's, each carrying the source it came from.
//!
//! The source travels with the `base_url` value, not only with the entry. A field-by-field merge copies
//! `base_url: Option<Endpoint>` from the layer that set it, so the merged entry still says where its endpoint
//! came from. The egress decision needs exactly that: whether an endpoint may name a local address depends
//! on who set it.

mod endpoint;
mod parse;
mod types;

pub use endpoint::{Endpoint, HeaderValues, Headers, REDACTED, Source};
pub use parse::{EntryError, Parsed, is_provider_id, parse_config_providers, parse_providers};
pub use types::{
    Acp, AcpMcpMode, Auth, AuthCommand, AutoSwitch, Compatibility, Cost, Features, Limit,
    MediaLimits, Modalities, Modality, ModelEntry, ModelFields, Plan, PlanCost, Plans,
    ProviderEntry, SubscriptionSwitch, Timeouts, Tools, Transport,
};

#[cfg(test)]
mod tests;
