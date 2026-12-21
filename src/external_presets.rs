//! The built-in external agent presets: external binaries the catalog can start for a provider,
//! with the engine that runs them, their arguments, and the models they offer by default.

/// One built-in external agent preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub engine: &'static str,
    pub binary: &'static str,
    pub args: &'static [&'static str],
    pub mcp_mode: Option<&'static str>,
    pub min_version: Option<&'static str>,
    pub auto_detect: bool,
    pub default_models: &'static [(&'static str, &'static str)],
}

pub const EXTERNAL_PRESETS: [ExternalPreset; 5] = [
    ExternalPreset {
        id: "claude-agent",
        name: "Claude (Local Subscription)",
        engine: "claude-agent",
        binary: "claude",
        args: &[],
        mcp_mode: None,
        min_version: Some("2.1.248"),
        auto_detect: true,
        default_models: &[
            ("sonnet", "Claude Sonnet"),
            ("opus", "Claude Opus"),
            ("haiku", "Claude Haiku"),
        ],
    },
    ExternalPreset {
        id: "antigravity-acp",
        name: "Google Antigravity (ACP)",
        engine: "acp",
        binary: "agy",
        args: &["acp"],
        mcp_mode: Some("all"),
        min_version: None,
        auto_detect: true,
        default_models: &[("default", "Default")],
    },
    ExternalPreset {
        id: "gemini-acp",
        name: "Gemini CLI (ACP)",
        engine: "acp",
        binary: "gemini",
        args: &["--acp"],
        mcp_mode: None,
        min_version: None,
        auto_detect: false,
        default_models: &[("default", "Default")],
    },
    ExternalPreset {
        id: "copilot-acp",
        name: "GitHub Copilot (ACP)",
        engine: "acp",
        binary: "copilot",
        args: &["--acp", "--stdio"],
        mcp_mode: None,
        min_version: None,
        auto_detect: false,
        default_models: &[("default", "Default")],
    },
    ExternalPreset {
        id: "codex-acp",
        name: "OpenAI Codex (ACP)",
        engine: "acp",
        binary: "codex-acp",
        args: &[],
        mcp_mode: None,
        min_version: None,
        auto_detect: false,
        default_models: &[("default", "Default")],
    },
];

/// Context and output token limits for a built-in external agent preset model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalModelLimit {
    pub context: u64,
    pub output: u64,
}

/// The default context and output limits for a built-in external agent preset model, when the
/// preset names a known model: `None` for another provider or an unknown model. Only the
/// `claude-agent` preset is known, for its `sonnet`/`opus`/`fable`/`haiku` aliases and the full
/// `claude-sonnet-*`/`claude-opus-*`/`claude-fable-*`/`claude-haiku-*` ids, each optionally
/// suffixed `[1m]` for the 1M variant (which Haiku has none of). Matching trims and
/// ASCII-lowercases `model_id`, reading exact limits from the shipped `anthropic` catalog first.
pub fn external_model_limit(
    provider_id: Option<&str>,
    model_id: &str,
) -> Option<ExternalModelLimit> {
    let anthropic = crate::shipped::shipped_providers()
        .ok()
        .and_then(|providers| providers.iter().find(|p| p.id == "anthropic"));
    external_model_limit_from(anthropic, provider_id, model_id)
}

/// Like [`external_model_limit`], resolving exact limits against a caller-supplied `anthropic`
/// catalog entry (such as the merged shipped + refreshed `models.dev` snapshot) before falling
/// back to the built-in family defaults.
pub fn external_model_limit_from(
    anthropic: Option<&crate::ProviderEntry>,
    provider_id: Option<&str>,
    model_id: &str,
) -> Option<ExternalModelLimit> {
    if provider_id.is_some_and(|id| id != "claude-agent") {
        return None;
    }
    let lowered = model_id.trim().to_ascii_lowercase();
    let (base, extended_1m) = match lowered.strip_suffix("[1m]") {
        Some(base) => (base, true),
        None => (lowered.as_str(), false),
    };
    if let Some(model) = anthropic.and_then(|p| p.models.get(base))
        && let Some(limit) = model.fields.limit.as_ref()
        && let Some(ctx) = limit.context.filter(|&c| c > 0)
    {
        let output = limit.output.filter(|&o| o > 0).unwrap_or(64_000);
        if extended_1m {
            if base == "haiku" || base.starts_with("claude-haiku-") {
                return None;
            }
            return Some(ExternalModelLimit {
                context: ctx.max(1_000_000),
                output,
            });
        }
        return Some(ExternalModelLimit {
            context: ctx,
            output,
        });
    }
    let context = if base == "sonnet"
        || base.starts_with("claude-sonnet-")
        || base == "opus"
        || base.starts_with("claude-opus-")
        || base == "fable"
        || base.starts_with("claude-fable-")
    {
        if extended_1m { 1_000_000 } else { 200_000 }
    } else if base == "haiku" || base.starts_with("claude-haiku-") {
        if extended_1m {
            return None;
        }
        200_000
    } else {
        return None;
    };
    Some(ExternalModelLimit {
        context,
        output: 64_000,
    })
}

impl ExternalPreset {
    /// The default limits for `model_id` under this preset, when it is a known model.
    pub fn default_model_limit(&self, model_id: &str) -> Option<ExternalModelLimit> {
        external_model_limit(Some(self.id), model_id)
    }
}

pub fn external_preset(id: &str) -> Option<&'static ExternalPreset> {
    EXTERNAL_PRESETS.iter().find(|p| p.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_preset_ids_are_unique_and_lookup_succeeds() {
        assert_eq!(EXTERNAL_PRESETS.len(), 5);
        let mut ids: Vec<&str> = EXTERNAL_PRESETS.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), EXTERNAL_PRESETS.len());
        for p in &EXTERNAL_PRESETS {
            assert!(
                external_preset(p.id).is_some_and(|found| found == p),
                "{}",
                p.id
            );
        }
        assert!(external_preset("claude-acp").is_none());
        assert!(external_preset("unknown").is_none());
        assert!(external_preset("").is_none());
    }

    #[test]
    fn every_external_preset_has_the_required_fields() {
        for p in &EXTERNAL_PRESETS {
            assert!(!p.id.is_empty(), "empty id");
            assert!(!p.name.is_empty(), "{}", p.id);
            assert!(!p.binary.is_empty(), "{}", p.id);
            assert!(!p.default_models.is_empty(), "{}", p.id);
            assert!(
                p.engine == "claude-agent" || p.engine == "acp",
                "{}: {}",
                p.id,
                p.engine
            );
        }
    }

    #[test]
    fn auto_detect_is_only_for_the_two_detected_presets() {
        for p in &EXTERNAL_PRESETS {
            let expected = p.id == "claude-agent" || p.id == "antigravity-acp";
            assert_eq!(p.auto_detect, expected, "{}", p.id);
        }
    }

    #[test]
    fn external_model_limits_cover_the_claude_agent_aliases() {
        let limit = |model: &str| external_model_limit(Some("claude-agent"), model);
        let at = |context: u64| {
            Some(ExternalModelLimit {
                context,
                output: 64_000,
            })
        };
        assert_eq!(limit("sonnet"), at(200_000));
        assert_eq!(limit("opus"), at(200_000));
        assert_eq!(limit("fable"), at(200_000));
        assert_eq!(limit("haiku"), at(200_000));
        assert_eq!(limit("sonnet[1m]"), at(1_000_000));
        assert_eq!(limit("opus[1m]"), at(1_000_000));
        assert_eq!(limit("fable[1m]"), at(1_000_000));
        assert_eq!(limit("haiku[1m]"), None);
        assert_eq!(limit("claude-sonnet-4-5"), at(200_000));
        assert_eq!(limit("claude-sonnet-4-5[1m]"), at(1_000_000));
        assert_eq!(limit("claude-opus-4-5[1m]"), at(1_000_000));
        assert_eq!(limit("claude-fable-9-9"), at(200_000));
        assert_eq!(limit("claude-fable-9-9[1m]"), at(1_000_000));
        assert_eq!(limit("claude-haiku-4-5"), at(200_000));
        assert_eq!(limit("claude-haiku-4-5[1m]"), None);
    }

    #[test]
    fn external_model_limit_from_uses_refreshed_anthropic_snapshot_before_fallback() {
        let snap = crate::Snapshot::parse(
            br#"{
                "anthropic": {
                    "id": "anthropic", "name": "Anthropic", "npm": "@ai-sdk/anthropic",
                    "models": {
                        "claude-opus-6": { "id": "claude-opus-6", "name": "Claude Opus 6", "limit": { "context": 2000000, "output": 256000 } }
                    }
                }
            }"#,
            crate::Source::Refreshed,
        )
        .expect("snapshot parses");
        let anthropic = snap.providers.first();
        assert_eq!(
            external_model_limit_from(anthropic, Some("claude-agent"), "claude-opus-6"),
            Some(ExternalModelLimit {
                context: 2_000_000,
                output: 256_000
            })
        );
        assert_eq!(
            external_model_limit_from(anthropic, Some("claude-agent"), "claude-opus-7"),
            Some(ExternalModelLimit {
                context: 200_000,
                output: 64_000
            })
        );
    }

    #[test]
    fn full_model_id_in_shipped_anthropic_resolves_to_its_exact_shipped_limits() {
        let providers = crate::shipped::shipped_providers().expect("shipped catalog parses");
        let anthropic = providers
            .iter()
            .find(|p| p.id == "anthropic")
            .expect("shipped anthropic provider");
        let (id, context, output) = anthropic
            .models
            .iter()
            .find_map(|(id, model)| {
                let limit = model.fields.limit.as_ref()?;
                let context = limit.context.filter(|&c| c > 200_000)?;
                let output = limit.output.filter(|&o| o > 0).unwrap_or(64_000);
                Some((id.clone(), context, output))
            })
            .expect("a shipped anthropic model over 200_000 context");
        assert_eq!(
            external_model_limit(Some("claude-agent"), &id),
            Some(ExternalModelLimit { context, output }),
            "{id}"
        );
    }

    #[test]
    fn external_model_limit_matching_is_trimmed_case_insensitive_and_provider_scoped() {
        let limit = |model: &str| external_model_limit(Some("claude-agent"), model);
        assert_eq!(limit("  SONNET[1M]  ").map(|l| l.context), Some(1_000_000));
        assert_eq!(limit("Claude-Sonnet-4-5").map(|l| l.output), Some(64_000));
        assert_eq!(
            external_model_limit(None, "sonnet").map(|l| l.context),
            Some(200_000)
        );
        assert_eq!(external_model_limit(Some("openai"), "sonnet"), None);
        assert_eq!(
            external_model_limit(Some("antigravity-acp"), "sonnet"),
            None
        );
        assert_eq!(limit("unknown"), None);
        assert_eq!(limit("sonnetx"), None);
        assert_eq!(limit(""), None);
    }

    #[test]
    fn preset_default_model_limit_delegates_to_external_model_limit() {
        let claude = external_preset("claude-agent").expect("claude-agent preset");
        assert_eq!(
            claude.default_model_limit("opus[1m]").map(|l| l.context),
            Some(1_000_000)
        );
        assert_eq!(claude.default_model_limit("haiku[1m]"), None);
        let other = external_preset("codex-acp").expect("codex-acp preset");
        assert_eq!(other.default_model_limit("sonnet"), None);
    }

    #[test]
    fn min_version_is_set_only_for_claude_agent() {
        for p in &EXTERNAL_PRESETS {
            if p.id == "claude-agent" {
                assert_eq!(p.min_version, Some("2.1.248"));
            } else {
                assert_eq!(p.min_version, None, "{}", p.id);
                assert_eq!(p.engine, "acp", "{}", p.id);
            }
        }
    }
}
