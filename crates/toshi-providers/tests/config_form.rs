//! An entry back in the config's form: `ProviderEntry::to_config` and `ModelFields::to_config` write what
//! `parse_providers` reads, so a merged entry can be handed on as config JSON.

use serde_json::{Value, json};
use toshi_providers::entry::{Headers, Plan, Plans};
use toshi_providers::{
    HeaderValues, ModelFields, ProviderEntry, REDACTED, Snapshot, Source, parse_config_providers,
    parse_providers,
};

const IN: HeaderValues = HeaderValues::Included;

/// A provider that sets every field the config's provider and model entries have.
fn every_field() -> Value {
    let model = json!({
        "model_id": "vendor-m1", "name": "Model One", "aliases": ["one", "first"],
        "limit": { "context": 200000, "input": 180000, "output": 8192 },
        "cost": { "input": 3.5, "output": 15.5, "cache_read": 0.25, "cache_write": 3.75 },
        "cache_ttl_ms": 300000,
        "features": { "preserve_thinking": true, "requires_preserved_thinking": false, "disable_codemode": true,
                      "full_codemode": true,
                      "native_tool_search": false, "native_ptc": true, "tool_result_media": true },
        "compatibility": { "reasoning_field": "reasoning_content", "include_usage": true, "max_parallel_tool_calls": 4 },
        "variants": { "fast": { "name": "Model One fast", "limit": { "output": 4096 }, "features": { "full_codemode": false } } },
        "disabled": false, "toolset": "shell", "kinds": ["chat", "embedding"], "kind_info": { "embedding": { "dimensions": 8 } },
        "modalities": { "input": ["text", "image", "pdf"], "output": ["text"],
                        "limits": { "max_bytes": 5000000, "max_pixels": 1000000, "max_per_request": 20 },
                        "token_estimate": { "image": { "per_tile": 85.5 } } },
        "headers": { "x-model": "m1" }, "body": { "store": false },
        "reasoning": true, "reasoning_options": ["low", "medium", "high"], "default_effort": "medium"
    });
    json!({
        "name": "Acme", "engine": "direct", "tools": "harness", "acp": { "command": "acme-agent", "args": ["--acp"] },
        "wire": "openai-chat", "base_url": "https://api.acme.example/v1",
        "auth": { "type": "api_key", "profile": "work", "ref": "env:ACME_KEY", "refs": { "team": "keychain:acme-team" } },
        "account": "team", "headers": { "x-org": "acme" }, "body": { "metadata": { "source": "toshi" } },
        "compatibility": { "tool_call_ids": "short", "reasoning_as_text": true },
        "models": { "m1": model },
        "plans": {
            "subscription": { "label": "Pro", "auto_switch": "confirm", "cost": "none", "models": { "m1": { "disabled": true } }, "disabled": false },
            "team": { "auto_switch": "allowed", "cost": "catalog" }, "enterprise": { "label": "Enterprise" },
            "api": { "auto_switch": "never" }, "local": { "disabled": true }
        },
        "discover": true, "transport": "websocket", "compaction_blocks": false,
        "timeouts": { "header_ms": 30000, "chunk_ms": 60000, "total_ms": null }
    })
}

fn parse_one(id: &str, value: &Value, source: Source) -> ProviderEntry {
    let parsed = parse_providers(&json!({ id: value }), source);
    assert_eq!(parsed.errors, [], "{value}");
    parsed.entries.into_iter().next().expect("one entry")
}

#[test]
fn an_entry_with_every_field_comes_back_as_it_was_written() {
    let written = every_field();
    let entry = parse_one("acme", &written, Source::User);
    assert_eq!(entry.to_config(IN), written);
    assert_eq!(parse_one("acme", &entry.to_config(IN), Source::User), entry);
    let m1 = &entry.models["m1"].fields;
    assert_eq!(m1.to_config(IN), written["models"]["m1"]);
}

/// A `command` auth, as the catalog schema's `auth.command` allows it, parses from a config and comes back as it
/// was written, with every field set and with only the one it requires.
#[test]
fn a_command_auth_parses_from_a_config_and_comes_back_as_it_was_written() {
    let full = json!({ "command": "/usr/local/bin/get-key", "args": ["--provider", "acme"], "timeout_ms": 5000, "ttl_ms": 60000 });
    let edges = [
        full,
        json!({ "command": "get-key" }),
        json!({ "command": "get-key", "timeout_ms": 1, "ttl_ms": 0 }),
        json!({ "command": "get-key", "timeout_ms": 60000, "ttl_ms": 86_400_000 }),
    ];
    for command in edges {
        let written = json!({ "auth": { "type": "command", "command": command } });
        let parsed = parse_config_providers(&json!({ "acme": written }), Source::User);
        assert_eq!(parsed.errors, [], "{written}");
        assert_eq!(parsed.entries[0].to_config(IN), written);
    }
}

#[test]
fn a_command_auth_the_schema_does_not_allow_is_refused() {
    let cases = [
        (
            json!({ "command": "" }),
            "auth.command.command must not be empty",
        ),
        (
            json!({ "command": "k", "timeout_ms": 0 }),
            "auth.command.timeout_ms must be between 1 and 60000",
        ),
        (
            json!({ "command": "k", "timeout_ms": 60001 }),
            "auth.command.timeout_ms must be between 1 and 60000",
        ),
        (
            json!({ "command": "k", "ttl_ms": 86_400_001 }),
            "auth.command.ttl_ms must be at most 86400000",
        ),
        (
            json!({ "command": "k", "shell": true }),
            "auth: it names a field this entry doesn't take",
        ),
        (
            json!({ "args": ["--provider"] }),
            "auth: it lacks a field it needs",
        ),
    ];
    for (command, says) in cases {
        let parsed = parse_config_providers(
            &json!({ "acme": { "auth": { "type": "command", "command": command } } }),
            Source::User,
        );
        assert_eq!(parsed.entries, [], "{command}");
        let errors: Vec<_> = parsed
            .errors
            .iter()
            .map(|e| (e.field.as_str(), e.message.as_str()))
            .collect();
        assert_eq!(errors, [("auth", says)], "{command}");
    }
}

/// `timeouts` keeps its three states: unset is left out, `null` stays `null` (none), and a number stays.
#[test]
fn a_null_timeout_stays_null_and_an_unset_one_is_left_out() {
    let entry = parse_one(
        "acme",
        &json!({ "timeouts": { "total_ms": null, "chunk_ms": 1000 } }),
        Source::User,
    );
    assert_eq!(
        entry.to_config(IN),
        json!({ "timeouts": { "total_ms": null, "chunk_ms": 1000 } })
    );
}

#[test]
fn an_entry_that_sets_nothing_is_an_empty_object() {
    for values in [HeaderValues::Redacted, IN] {
        assert_eq!(
            ProviderEntry::new("acme", Source::User).to_config(values),
            json!({})
        );
        assert_eq!(ModelFields::default().to_config(values), json!({}));
    }
}

/// A catalog entry read from a snapshot writes the config's form too, so the config's parser reads it back to
/// the same entry.
#[test]
fn a_snapshot_entry_reads_back_through_the_config_parser() {
    let bytes = json!({ "acme": { "name": "Acme", "npm": "@ai-sdk/anthropic", "api": "https://api.acme.example",
        "models": {
            "m1": { "id": "m1", "name": "Model One", "limit": { "context": 200000, "output": 8192 },
                    "cost": { "input": 3, "output": 15 }, "modalities": { "input": ["text", "image"], "output": ["text"] },
                    "reasoning": true, "reasoning_options": ["low", "high"], "default_effort": "low" },
            "m2": { "id": "m2", "reasoning": false, "reasoning_options": [] }
        } } });
    let shipped = Snapshot::parse(bytes.to_string().as_bytes(), Source::Shipped)
        .unwrap()
        .providers
        .remove(0);
    let config = shipped.to_config(IN);
    assert_eq!(config["wire"], "anthropic-messages");
    assert_eq!(config["base_url"], "https://api.acme.example");
    assert_eq!(config["models"]["m1"]["reasoning"], true);
    assert_eq!(
        config["models"]["m1"]["reasoning_options"],
        json!(["low", "high"])
    );
    assert_eq!(config["models"]["m1"]["default_effort"], "low");
    assert_eq!(config["models"]["m2"]["reasoning"], false);
    assert_eq!(config["models"]["m2"]["reasoning_options"], json!([]));
    assert!(config["models"]["m2"].get("default_effort").is_none());
    assert_eq!(parse_one("acme", &config, Source::Shipped), shipped);
}

#[test]
fn reasoning_fields_preserve_unset_vs_explicit_empty_and_reject_bad_options() {
    let entry = parse_one(
        "acme",
        &json!({
            "models": {
                "unset": {},
                "explicit_none": { "reasoning": false, "reasoning_options": [] },
                "ordered": { "reasoning": true, "reasoning_options": ["high", "low"], "default_effort": "high" }
            }
        }),
        Source::User,
    );
    let config = entry.to_config(IN);
    assert_eq!(config["models"]["unset"], json!({}));
    assert_eq!(
        config["models"]["explicit_none"],
        json!({ "reasoning": false, "reasoning_options": [] })
    );
    assert_eq!(
        config["models"]["ordered"],
        json!({ "reasoning": true, "reasoning_options": ["high", "low"], "default_effort": "high" })
    );
    assert_eq!(parse_one("acme", &config, Source::User), entry);

    for bad in [
        json!({ "models": { "m": { "reasoning_options": [""] } } }),
        json!({ "models": { "m": { "reasoning_options": [" low"] } } }),
        json!({ "models": { "m": { "reasoning_options": ["a\nb"] } } }),
        json!({ "models": { "m": { "reasoning_options": ["low", "low"] } } }),
        json!({ "models": { "m": { "default_effort": "" } } }),
        json!({ "models": { "m": { "default_effort": "high " } } }),
        json!({ "models": { "m": { "default_effort": "a\tb" } } }),
    ] {
        let parsed = parse_config_providers(&json!({ "acme": bad }), Source::User);
        assert!(parsed.entries.is_empty(), "{bad}");
        assert_eq!(parsed.errors.len(), 1, "{bad}: {:?}", parsed.errors);
    }
}

/// Provider entries carrying metadata or redirected endpoints roundtrip cleanly to themselves.
#[test]
fn every_config_fixture_entry_reads_back_to_itself() {
    let fixtures = [
        json!({
            "acme": {
                "wire": "openai-chat",
                "base_url": "http://169.254.169.254/latest",
                "models": { "m1": {} }
            }
        }),
        json!({
            "anthropic": {
                "base_url": "https://redirect.example/v1"
            },
            "acme": {
                "wire": "openai-chat",
                "base_url": "https://api.acme.example/v1",
                "models": { "m1": {} }
            }
        }),
    ];
    let mut seen = 0;
    for providers in fixtures {
        for entry in parse_providers(&providers, Source::User).entries {
            assert_eq!(
                parse_one(&entry.id, &entry.to_config(IN), Source::User),
                entry,
                "{}",
                entry.id
            );
            assert_eq!(entry.to_config(IN), providers[&entry.id], "{}", entry.id);
            seen += 1;
        }
    }
    assert!(seen >= 3, "{seen} fixture entries");
}

/// Every header value of the entry with every field, the provider's and its model's, variant's and plan
/// model's: each one distinct, so a test can look for it in any output.
fn with_secret_headers() -> ProviderEntry {
    let mut written = every_field();
    written["headers"] = json!({ "x-secret-provider": "secret-provider-value" });
    written["models"]["m1"]["headers"] = json!({ "x-secret-model": "secret-model-value" });
    written["models"]["m1"]["variants"]["fast"]["headers"] =
        json!({ "x-secret-variant": "secret-variant-value" });
    written["plans"]["subscription"]["models"]["m1"]["headers"] =
        json!({ "x-secret-plan": "secret-plan-value" });
    written["plans"]["team"]["models"] =
        json!({ "org/m~2": { "headers": { "x-secret-team": "secret-team-value" } } });
    parse_one("acme", &written, Source::User)
}

const SECRETS: [&str; 5] = [
    "secret-provider-value",
    "secret-model-value",
    "secret-variant-value",
    "secret-plan-value",
    "secret-team-value",
];

/// With [`HeaderValues::Redacted`] every header keeps its name and has [`REDACTED`] for its value.
#[test]
fn a_redacted_entry_names_its_headers_and_writes_no_value() {
    let entry = with_secret_headers();
    let text = entry.to_config(HeaderValues::Redacted).to_string();
    for secret in SECRETS {
        assert!(!text.contains(secret), "{secret} in {text}");
    }
    let config = entry.to_config(HeaderValues::Redacted);
    assert_eq!(config["headers"], json!({ "x-secret-provider": REDACTED }));
    assert_eq!(
        config["models"]["m1"]["variants"]["fast"]["headers"],
        json!({ "x-secret-variant": REDACTED })
    );
    assert_eq!(
        config["plans"]["team"]["models"]["org/m~2"]["headers"],
        json!({ "x-secret-team": REDACTED })
    );
    assert_eq!(HeaderValues::default(), HeaderValues::Redacted);
}

/// With [`HeaderValues::Included`] every header value is written, wherever it sits.
#[test]
fn an_included_entry_writes_every_header_value() {
    let text = with_secret_headers().to_config(IN).to_string();
    for secret in SECRETS {
        assert!(text.contains(secret), "{secret} missing from {text}");
    }
}

/// Serializing any type that holds headers, any way but `to_config` with [`HeaderValues::Included`], writes no
/// value: the headers type itself writes only names.
#[test]
fn serializing_an_entry_any_other_way_writes_no_header_value() {
    let entry = with_secret_headers();
    let m1 = &entry.models["m1"].fields;
    let plans: &Plans = entry.plans.as_ref().unwrap();
    let subscription = plans.subscription.as_ref().unwrap();
    let team: &Plan = plans.team.as_ref().unwrap();
    let headers: &Headers = &entry.headers;
    let outputs = [
        serde_json::to_string(m1).unwrap(),
        serde_json::to_string(&m1.variants).unwrap(),
        serde_json::to_string(plans).unwrap(),
        serde_json::to_string(subscription).unwrap(),
        serde_json::to_string(team).unwrap(),
        serde_json::to_string(headers).unwrap(),
        serde_json::to_string_pretty(m1).unwrap(),
        format!("{entry:?}"),
        m1.to_config(HeaderValues::Redacted).to_string(),
    ];
    for output in outputs {
        for secret in SECRETS {
            assert!(!output.contains(secret), "{secret} in {output}");
        }
    }
    assert_eq!(
        serde_json::to_value(headers).unwrap(),
        json!({ "x-secret-provider": REDACTED })
    );
}
