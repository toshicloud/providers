//! The check a config entry for a provider outside the catalog must pass: it has to say how to reach the
//! provider, since no catalog entry fills the gaps.

use crate::entry::ProviderEntry;

/// What a config entry for a provider outside the catalog lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    Wire,
    BaseUrl,
    Model,
}

/// One entry's finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub provider: String,
    pub missing: Missing,
}

/// A provider id not in the catalog needs `wire`, `base_url` and at least one model. An entry for a
/// catalog provider overrides it field by field, so it needs none of them. `in_catalog` says whether the
/// catalog has `entry.id`. Findings are reported, never fatal at load: doctor shows them, and an unknown
/// model fails at request time.
pub fn validate(entry: &ProviderEntry, in_catalog: bool) -> Vec<Finding> {
    if in_catalog {
        return Vec::new();
    }
    [
        (entry.wire.is_none(), Missing::Wire),
        (entry.base_url.is_none(), Missing::BaseUrl),
        (entry.models.is_empty(), Missing::Model),
    ]
    .into_iter()
    .filter(|(lacks, _)| *lacks)
    .map(|(_, missing)| Finding {
        provider: entry.id.clone(),
        missing,
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Source, parse_providers};
    use serde_json::json;

    #[test]
    fn a_provider_outside_the_catalog_needs_wire_base_url_and_a_model() {
        let parsed = parse_providers(
            &json!({
                "bare": {},
                "whole": {"wire": "openai-chat", "base_url": "https://x.example/v1", "models": {"m": {}}},
            }),
            Source::User,
        );
        let found: Vec<_> = parsed
            .entries
            .iter()
            .flat_map(|e| validate(e, false))
            .collect();
        let missing: Vec<_> = found
            .iter()
            .map(|f| (f.provider.as_str(), f.missing))
            .collect();
        assert_eq!(
            missing,
            [
                ("bare", Missing::Wire),
                ("bare", Missing::BaseUrl),
                ("bare", Missing::Model)
            ]
        );
        assert!(
            validate(&parsed.entries[0], true).is_empty(),
            "a catalog provider's entry is an override"
        );
    }
}
