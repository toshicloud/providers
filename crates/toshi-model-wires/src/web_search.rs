//! Shared opt-in parser and wire-tool builders for provider-native web search (`settings["web_search"]`).

use std::borrow::Borrow;
use std::collections::HashSet;

use serde_json::{Value, json};
use toshi_egress_policy::canonical_public_domain_pattern;

use crate::common::setting_int;

/// Provider-native web search configuration parsed from `request.settings["web_search"]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct NativeWebSearchConfig {
    pub allowed_domains: Vec<String>,
    pub blocked_domains: Vec<String>,
    pub max_uses: Option<u32>,
}

impl NativeWebSearchConfig {
    /// Parses `settings["web_search"]`. Returns `None` when disabled, missing, or unrecognized.
    pub(crate) fn from_settings(settings: Option<&Value>) -> Option<Self> {
        let value = settings.and_then(|s| s.get("web_search"))?;
        match value {
            Value::Bool(true) => Some(Self::default()),
            Value::Object(map) if map.get("enabled").and_then(Value::as_bool) == Some(true) => {
                let allowed = sanitize_domains(map.get("allowed_domains"));
                let blocked = sanitize_domains(map.get("blocked_domains"));
                // Losing the last allow or any deny would widen access.
                if (allowed.rejected && allowed.domains.is_empty()) || blocked.rejected {
                    return None;
                }
                Some(Self {
                    allowed_domains: allowed.domains,
                    blocked_domains: blocked.domains,
                    max_uses: map
                        .get("max_uses")
                        .and_then(setting_int)
                        .map(|n| n.clamp(1, 20) as u32),
                })
            }
            _ => None,
        }
    }

    /// Serializes Anthropic's `web_search_20250305` server tool.
    ///
    /// Anthropic rejects passing both `allowed_domains` and `blocked_domains`; when both are
    /// present, `allowed_domains` takes precedence and `blocked_domains` is omitted.
    pub(crate) fn anthropic_tool_json(&self) -> String {
        let mut obj = serde_json::Map::new();
        obj.insert("type".into(), json!("web_search_20250305"));
        obj.insert("name".into(), json!("web_search"));
        if !self.allowed_domains.is_empty() {
            obj.insert("allowed_domains".into(), json!(self.allowed_domains));
        } else if !self.blocked_domains.is_empty() {
            obj.insert("blocked_domains".into(), json!(self.blocked_domains));
        }
        if let Some(max_uses) = self.max_uses {
            obj.insert("max_uses".into(), json!(max_uses));
        }
        Value::Object(obj).to_string()
    }

    /// Serializes OpenAI Responses API's GA web search tool (`web_search`, adding
    /// `filters.allowed_domains` when non-empty).
    pub(crate) fn openai_responses_tool_json(&self) -> String {
        if self.allowed_domains.is_empty() {
            r#"{"type":"web_search"}"#.to_string()
        } else {
            json!({
                "type": "web_search",
                "filters": { "allowed_domains": self.allowed_domains },
            })
            .to_string()
        }
    }

    /// Serializes Google Gemini `generateContent`'s `googleSearch` grounding tool.
    pub(crate) fn google_tool_json(&self) -> &'static str {
        r#"{"googleSearch":{}}"#
    }
}

/// Returns `true` when `tools` already defines a function tool named `"web_search"`.
pub(crate) fn has_web_search_tool<T: Borrow<Value>>(tools: &[T]) -> bool {
    tools.iter().any(|tool| {
        tool.borrow()
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| name.trim() == "web_search")
    })
}

/// Returns the active native web-search configuration, suppressed if a `"web_search"` function tool exists.
pub(crate) fn active_for_request<T: Borrow<Value>>(
    settings: Option<&Value>,
    tools: &[T],
) -> Option<NativeWebSearchConfig> {
    if has_web_search_tool(tools) {
        return None;
    }
    NativeWebSearchConfig::from_settings(settings)
}

#[derive(Default)]
struct SanitizedDomains {
    domains: Vec<String>,
    rejected: bool,
}

fn sanitize_domains(value: Option<&Value>) -> SanitizedDomains {
    let mut out = SanitizedDomains::default();
    let Some(value) = value else {
        return out;
    };
    let Some(items) = value.as_array() else {
        out.rejected = true;
        return out;
    };
    let mut seen = HashSet::new();
    for item in items {
        let Some(domain) = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.contains(char::is_whitespace))
            .and_then(canonical_public_domain_pattern)
        else {
            out.rejected = true;
            continue;
        };
        if seen.insert(domain.clone()) {
            out.domains.push(domain);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domain_filters_keep_only_distinct_public_patterns_in_order() {
        let domains = json!([
            "*.0.0.1",
            "127.0.0.1",
            "169.254.169.254",
            "[::1]",
            "localhost",
            "foo.localhost",
            "foo.local",
            "*",
            "*.com",
            "DOCS.RS.",
            "*.rust-lang.org",
            "docs.rs"
        ]);
        assert_eq!(
            sanitize_domains(Some(&domains)).domains,
            ["docs.rs", "*.rust-lang.org"]
        );
    }

    // Rejected filters must not turn into unrestricted native search.
    #[test]
    fn domain_filters_fail_closed_if_the_allowlist_is_lost_or_any_deny_is_rejected() {
        let parse = |config: &Value| {
            let settings = json!({"web_search": config});
            NativeWebSearchConfig::from_settings(Some(&settings))
        };
        for config in [
            json!({"enabled": true, "allowed_domains": ["localhost"]}),
            json!({"enabled": true, "allowed_domains": ["*.0.0.1", "127.0.0.1"]}),
            json!({"enabled": true, "blocked_domains": ["localhost"]}),
            json!({"enabled": true, "blocked_domains": ["localhost", "docs.rs"]}),
        ] {
            assert_eq!(parse(&config), None, "{config}");
        }

        for config in [
            json!({"enabled": true, "allowed_domains": []}),
            json!({"enabled": true, "blocked_domains": []}),
        ] {
            assert_eq!(parse(&config), Some(NativeWebSearchConfig::default()));
        }

        let mixed = json!({"enabled": true, "allowed_domains": ["localhost", "docs.rs"]});
        assert_eq!(parse(&mixed).unwrap().allowed_domains, ["docs.rs"]);
    }

    #[test]
    fn from_settings_defaults_disabled_and_respects_shapes() {
        assert_eq!(NativeWebSearchConfig::from_settings(None), None);
        for disabled in [
            json!({}),
            json!({"web_search": false}),
            json!({"web_search": null}),
            json!({"web_search": "yes"}),
            json!({"web_search": {"enabled": false}}),
            json!({"web_search": {"allowed_domains": ["example.com"]}}),
        ] {
            assert_eq!(
                NativeWebSearchConfig::from_settings(Some(&disabled)),
                None,
                "{disabled}"
            );
        }

        assert_eq!(
            NativeWebSearchConfig::from_settings(Some(&json!({"web_search": true}))),
            Some(NativeWebSearchConfig::default())
        );

        let parsed = NativeWebSearchConfig::from_settings(Some(&json!({
            "web_search": {
                "enabled": true,
                "allowed_domains": [" docs.rs ", "", "DOCS.RS", "bad domain.com", "ctrl\n.com", "crates.io"],
                "blocked_domains": ["spam.invalid", "SPAM.INVALID"],
                "max_uses": 99
            }
        })))
        .expect("enabled object parses");
        assert_eq!(parsed.allowed_domains, vec!["docs.rs", "crates.io"]);
        assert_eq!(parsed.blocked_domains, vec!["spam.invalid"]);
        assert_eq!(parsed.max_uses, Some(20));

        // Low/zero values clamp up to 1; non-numeric max_uses becomes None; float integers parse cleanly.
        let low = NativeWebSearchConfig::from_settings(Some(&json!({
            "web_search": {"enabled": true, "max_uses": -5}
        })))
        .unwrap();
        assert_eq!(low.max_uses, Some(1));

        let float_uses = NativeWebSearchConfig::from_settings(Some(&json!({
            "web_search": {"enabled": true, "max_uses": 5.0}
        })))
        .unwrap();
        assert_eq!(float_uses.max_uses, Some(5));

        let bad_uses = NativeWebSearchConfig::from_settings(Some(&json!({
            "web_search": {"enabled": true, "max_uses": "abc"}
        })))
        .unwrap();
        assert_eq!(bad_uses.max_uses, None);
    }

    #[test]
    fn wire_builders_format_and_suppress_duplicates() {
        let both = NativeWebSearchConfig {
            allowed_domains: vec!["docs.rs".into()],
            blocked_domains: vec!["spam.invalid".into()],
            max_uses: Some(4),
        };
        let anthropic: Value = serde_json::from_str(&both.anthropic_tool_json()).unwrap();
        assert_eq!(
            anthropic,
            json!({
                "type": "web_search_20250305",
                "name": "web_search",
                "allowed_domains": ["docs.rs"],
                "max_uses": 4
            })
        );

        let blocked_only = NativeWebSearchConfig {
            allowed_domains: vec![],
            blocked_domains: vec!["spam.invalid".into()],
            max_uses: None,
        };
        let anthropic_blocked: Value =
            serde_json::from_str(&blocked_only.anthropic_tool_json()).unwrap();
        assert_eq!(
            anthropic_blocked,
            json!({
                "type": "web_search_20250305",
                "name": "web_search",
                "blocked_domains": ["spam.invalid"]
            })
        );

        let oai_with_domains: Value =
            serde_json::from_str(&both.openai_responses_tool_json()).unwrap();
        assert_eq!(
            oai_with_domains,
            json!({"type": "web_search", "filters": {"allowed_domains": ["docs.rs"]}})
        );
        let oai_plain: Value =
            serde_json::from_str(&blocked_only.openai_responses_tool_json()).unwrap();
        assert_eq!(oai_plain, json!({"type": "web_search"}));

        let google: Value = serde_json::from_str(both.google_tool_json()).unwrap();
        assert_eq!(google, json!({"googleSearch": {}}));

        let settings = json!({"web_search": true});
        assert!(active_for_request(Some(&settings), &[json!({"name": "read"})]).is_some());
        assert!(active_for_request(Some(&settings), &[json!({"name": "web_search"})]).is_none());
        assert!(active_for_request(Some(&settings), &[json!({"name": " web_search "})]).is_none());
    }
}
