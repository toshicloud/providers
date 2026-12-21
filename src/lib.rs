//! `toshi-providers`: typed LLM provider and model entries, `models.dev` snapshot parsing,
//! concrete model-reference resolution, built-in presets, and allowlist policy matching.
//! What lives here:
//!
//! - [`entry`]: the typed provider and model entries, each carrying its [`Source`], and [`parse_providers`]
//!   for one config layer's `providers`. A `base_url` is an [`Endpoint`] that carries its own source, so a
//!   field-by-field merge keeps where the endpoint came from. [`ProviderEntry::to_config`] writes an entry back in
//!   the config's form, with header values [`REDACTED`] unless asked for;
//! - [`snapshot`]: [`check`], the snapshot schema by hand, and [`Snapshot::parse`] for models.dev's shape with
//!   its npm package → wire mapping;
//! - [`policy`]: [`models_allow`], managed `policy.models` against one concrete ref, as the kernel checks a send;
//! - [`presets`]: the built-in local presets and [`is_local_preset`], plus the built-in enterprise
//!   cloud presets (`bedrock-api`, `vertex-express`, `azure-foundry`) and [`cloud_preset`];
//! - [`external_presets`]: the built-in external agent presets, external binaries the catalog can
//!   start, and [`external_preset`];
//! - [`mod@resolve`]: [`parse_ref`] and [`resolve()`], the one resolver over merged entries that a concrete
//!   `<provider>/<model>[#variant]` goes through;
//! - [`shipped`]: the catalog compiled in, [`SHIPPED`], and [`shipped_provider`], its index by provider id;
//! - [`validate`](mod@validate): the check for a provider the catalog lacks.
//!
//! The crate only parses bytes it is given: no file, network or config reads.
//!
//! ```
//! use toshi_providers::{parse_ref, resolve, shipped_provider, shipped_providers};
//!
//! let openai = shipped_provider("openai").expect("shipped openai provider");
//! assert!(openai.catalog_endpoint.is_some());
//!
//! let parsed = parse_ref("openai/gpt-5.4").expect("valid ref");
//! assert_eq!(parsed.provider, "openai");
//!
//! let providers = shipped_providers().expect("shipped catalog parses");
//! assert!(resolve(providers, "openai/gpt-5.4").is_ok());
//! ```

#![forbid(unsafe_code)]

pub mod entry;
pub mod external_presets;
pub mod policy;
pub mod presets;
pub mod resolve;
pub mod shipped;
pub mod snapshot;
pub mod validate;

pub use entry::{
    Endpoint, EntryError, HeaderValues, ModelEntry, ModelFields, Parsed, ProviderEntry, REDACTED,
    Source, parse_config_providers, parse_providers,
};
pub use external_presets::{
    EXTERNAL_PRESETS, ExternalModelLimit, ExternalPreset, external_model_limit,
    external_model_limit_from, external_preset,
};
pub use policy::{PolicyRef, models_allow};
pub use presets::{
    CLOUD_PRESETS, CloudPreset, LOCAL_PRESETS, LocalPreset, cloud_preset, is_local_preset,
};
pub use resolve::{CHAT, ModelRef, ResolveError, Resolved, parse_ref, resolve};
pub use shipped::{
    SHIPPED, ShippedProvider, shipped_index, shipped_provider, shipped_providers,
    subscription_plan_default, vetted_env_vars,
};
pub use snapshot::{Snapshot, SnapshotError, check, wire_for_npm};
pub use validate::{Finding, Missing, validate};
