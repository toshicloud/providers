use super::*;
use serde_json::json;

#[test]
fn a_user_entry_carries_its_source_on_the_endpoint_and_models() {
    let parsed = parse_providers(
        &json!({"zai": {"wire": "openai-chat", "base_url": "https://api.z.ai/api/paas/v4",
                             "auth": {"type": "api_key", "ref": "keychain:toshi-agent/zai"},
                             "models": {"glm-5.3": {"limit": {"context": 1000000, "output": 131072}}}}}),
        Source::User,
    );
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let zai = &parsed.entries[0];
    assert_eq!(zai.source, Source::User);
    assert_eq!(
        zai.base_url,
        Some(Endpoint {
            url: "https://api.z.ai/api/paas/v4".into(),
            source: Source::User
        })
    );
    assert_eq!(zai.models["glm-5.3"].source, Source::User);
    assert_eq!(
        zai.models["glm-5.3"]
            .fields
            .limit
            .as_ref()
            .and_then(|l| l.context),
        Some(1_000_000)
    );
}

#[test]
fn the_schema_rejects_what_it_does_not_allow() {
    let bad = json!({
        "unknown": {"wire": "openai-chat", "colour": "red"},
        "-bad": {},
        "badref": {"auth": {"type": "api_key", "ref": "plaintext-key"}},
        "zero": {"timeouts": {"header_ms": 0}},
        "neg": {"models": {"m": {"cost": {"input": -1}}}},
        "sub": {"plans": {"subscription": {"auto_switch": "allowed"}}},
    });
    let parsed = parse_providers(&bad, Source::User);
    assert!(parsed.entries.is_empty(), "{:?}", parsed.entries);
    let ids: Vec<_> = parsed.errors.iter().map(|e| e.provider.as_str()).collect();
    assert_eq!(ids, ["-bad", "badref", "neg", "sub", "unknown", "zero"]);
    assert!(!parse_providers(&json!([]), Source::User).errors.is_empty());
}

#[test]
fn the_harmless_twins_parse() {
    let good = json!({
        "a": {"wire": "openai-chat", "base_url": "http://x/v1", "auth": {"type": "api_key", "ref": "vault+x://k", "refs": {"work": "env:K"}}},
        "b": {"timeouts": {"header_ms": null, "chunk_ms": 1}, "plans": {"subscription": {"auto_switch": "confirm"}, "api": {"auto_switch": "allowed"}}},
        "c": {"models": {"m": {"cost": {"input": 0}, "toolset": "shell", "variants": {"max": {"body": {"x": 1}}}}}},
    });
    let parsed = parse_providers(&good, Source::Managed);
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let b = &parsed.entries[1];
    let t = b.timeouts.as_ref().unwrap();
    assert_eq!(
        (t.header_ms, t.chunk_ms, t.total_ms),
        (Some(None), Some(Some(1)), None)
    );
}

#[test]
fn headers_debug_prints_names_only() {
    let parsed = parse_providers(
        &json!({"a": {"headers": {"x-key": "sekrit"}}}),
        Source::User,
    );
    let shown = format!("{:?}", parsed.entries[0]);
    assert!(
        shown.contains("x-key") && !shown.contains("sekrit"),
        "{shown}"
    );
}

#[test]
fn placeholders_are_listed_for_the_kernel_to_resolve() {
    let e = Endpoint {
        url: "https://${HOST}:${PORT}/v1".into(),
        source: Source::User,
    };
    assert_eq!(e.placeholders(), ["HOST", "PORT"]);
}

#[test]
fn only_config_layers_open_local_addresses_by_themselves() {
    let opens: Vec<_> = [
        Source::Shipped,
        Source::Refreshed,
        Source::Preset,
        Source::User,
        Source::Managed,
    ]
    .into_iter()
    .filter(|s| s.opens_local())
    .collect();
    assert_eq!(opens, [Source::User, Source::Managed]);
}

/// A catalog entry answers the catalog's claim instead of its source: a config that names `ollama` but sets
/// no field leaves the preset's `base_url`, so the source alone would call it disabled; a claim of `false`
/// stays false whatever the source, and no claim follows the source.
#[test]
fn a_catalog_claim_decides_the_answer_and_no_claim_falls_back_to_the_source() {
    let mut named = ProviderEntry::new("ollama", Source::Preset);
    named.base_url = Some(Endpoint {
        url: "http://127.0.0.1:11434/v1".into(),
        source: Source::Preset,
    });
    named.discover = Some(true);
    named.enabled = Some(true);
    assert!(
        (named.enabled(), named.may_name_local(), named.discovers()) == (true, true, true),
        "the config named it"
    );

    let mut withheld = named.clone();
    withheld.enabled = Some(false);
    assert!(
        (
            withheld.enabled(),
            withheld.may_name_local(),
            withheld.discovers()
        ) == (false, false, false),
        "nothing enabled it"
    );

    let mut user = ProviderEntry::new("own", Source::User);
    user.enabled = Some(false);
    assert!(
        !user.enabled(),
        "a claim of false is not widened by the source"
    );
    user.enabled = None;
    assert!(user.enabled(), "no claim follows the source");
}

#[test]
fn a_preset_address_opens_only_on_an_enabled_provider() {
    let preset = |source| {
        let mut e = ProviderEntry::new("ollama", source);
        e.base_url = Some(Endpoint {
            url: "http://127.0.0.1:11434/v1".into(),
            source: Source::Preset,
        });
        e.discover = Some(true);
        e
    };
    for source in [Source::Preset, Source::Shipped, Source::Refreshed] {
        let e = preset(source);
        assert!(
            (!e.enabled(), !e.may_name_local(), !e.discovers()) == (true, true, true),
            "{source:?}"
        );
    }
    for source in [Source::User, Source::Managed] {
        let e = preset(source);
        assert!(
            (e.enabled(), e.may_name_local(), e.discovers()) == (true, true, true),
            "{source:?}"
        );
    }
    let mut other = preset(Source::Preset);
    other.base_url = Some(Endpoint {
        url: "http://127.0.0.1:6666/v1".into(),
        source: Source::Preset,
    });
    assert!(
        other.discovers() && !other.may_name_local(),
        "a discovered address that is no preset's isn't gated here"
    );
    other.source = Source::User;
    assert!(
        other.enabled() && !other.may_name_local(),
        "enabling a provider doesn't open an address that is no preset's"
    );
}

// A preset's address opens only when the preset or the shipped snapshot set it: a refreshed catalog, a
// plugin's entry or discovery opens nothing, even on a provider user or managed `providers` enables.
#[test]
fn a_local_preset_opens_only_from_the_preset_or_the_shipped_snapshot() {
    let url = "http://127.0.0.1:11434/v1";
    for source in [Source::Refreshed, Source::Plugin, Source::Discovered] {
        let endpoint = Endpoint {
            url: url.into(),
            source,
        };
        assert!(!endpoint.may_name_local(true), "{source:?}");
    }
    for source in [Source::Preset, Source::Shipped] {
        let endpoint = Endpoint {
            url: url.into(),
            source,
        };
        assert!(endpoint.may_name_local(true), "{source:?}");
        assert!(
            !endpoint.may_name_local(false),
            "{source:?} without an enabled provider"
        );
    }
    // The merged entry: user `providers` enabled the id, and a plugin's entry set the preset's URL.
    let mut entry = ProviderEntry::new("ollama", Source::User);
    entry.base_url = Some(Endpoint {
        url: url.into(),
        source: Source::Plugin,
    });
    assert!(entry.enabled() && !entry.may_name_local());
    entry.base_url = Some(Endpoint {
        url: url.into(),
        source: Source::Preset,
    });
    assert!(entry.enabled() && entry.may_name_local());
}

#[test]
fn another_plugin_and_discovery_never_open_a_local_address() {
    assert!(!Source::Plugin.opens_local());
    assert!(!Source::Discovered.opens_local());
    for source in [Source::Plugin, Source::Discovered] {
        let endpoint = Endpoint {
            url: "http://127.0.0.1:8080/v1".into(),
            source,
        };
        assert!(!endpoint.may_name_local(false), "{source:?}");
    }
    assert_eq!(
        serde_json::to_value([Source::Plugin, Source::Discovered]).unwrap(),
        serde_json::json!(["plugin", "discovered"])
    );
}

#[test]
fn acp_mcp_mode_and_forwarding_parse_and_round_trip() {
    for (word, mode) in [
        ("off", AcpMcpMode::Off),
        ("hybrid", AcpMcpMode::Hybrid),
        ("all", AcpMcpMode::All),
    ] {
        let providers = json!({
            "antigravity-acp": {
                "acp": {
                    "command": "agy-acp",
                    "args": ["--flag"],
                    "forward_instructions": false,
                    "forward_mcp": true,
                    "mcp_mode": word,
                }
            }
        });
        let parsed = parse_config_providers(&providers, Source::User);
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        assert_eq!(parsed.entries.len(), 1);
        let entry = &parsed.entries[0];
        let acp = entry.acp.as_ref().unwrap();
        assert_eq!(acp.mcp_mode, Some(mode));
        assert_eq!(acp.forward_mcp, Some(true));
        assert_eq!(acp.forward_instructions, Some(false));
        assert_eq!(
            entry.to_config(HeaderValues::Included),
            providers["antigravity-acp"]
        );
    }
    let providers = json!({"antigravity-acp": {"acp": {"command": "agy-acp"}}});
    let parsed = parse_config_providers(&providers, Source::User);
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let entry = &parsed.entries[0];
    let acp = entry.acp.as_ref().unwrap();
    assert_eq!(
        (acp.forward_instructions, acp.forward_mcp, acp.mcp_mode),
        (None, None, None)
    );
    assert_eq!(
        entry.to_config(HeaderValues::Included),
        providers["antigravity-acp"]
    );
}

#[test]
fn acp_invalid_mcp_mode_is_refused() {
    let parsed = parse_config_providers(
        &json!({"antigravity-acp": {"acp": {"mcp_mode": "bogus"}}}),
        Source::User,
    );
    assert!(parsed.entries.is_empty(), "{:?}", parsed.entries);
    assert_eq!(parsed.errors.len(), 1);
    assert_eq!(parsed.errors[0].provider, "antigravity-acp");
    assert!(
        parsed.errors[0]
            .message
            .contains("the value isn't one of the words this field takes"),
        "{:?}",
        parsed.errors[0]
    );
}

#[test]
fn acp_unknown_field_is_still_refused() {
    let parsed = parse_config_providers(
        &json!({"antigravity-acp": {"acp": {"command": "agy-acp", "bogus": 1}}}),
        Source::User,
    );
    assert!(parsed.entries.is_empty(), "{:?}", parsed.entries);
    assert_eq!(parsed.errors.len(), 1);
    assert_eq!(parsed.errors[0].provider, "antigravity-acp");
    assert!(
        parsed.errors[0]
            .message
            .contains("it names a field this entry doesn't take"),
        "{:?}",
        parsed.errors[0]
    );
}
