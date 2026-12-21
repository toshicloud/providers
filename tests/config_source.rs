//! A config's `providers`: the merged source, the refusal of the redaction marker as a header value, and the
//! checks a plan's models get.

use serde_json::{Value, json};
use toshi_providers::{
    Endpoint, REDACTED, Snapshot, Source, parse_config_providers, parse_providers,
};

/// The marker at each depth a header can sit, one provider each, with the path the refusal names.
fn marked() -> (Value, [(&'static str, &'static str); 5]) {
    let providers = json!({
        "p": { "headers": { "x-a": REDACTED } },
        "m": { "models": { "m1": { "headers": { "x-a": REDACTED } } } },
        "v": { "models": { "m1": { "variants": { "fast": { "variants": { "faster": { "headers": { "x-a": REDACTED } } } } } } } },
        "t": { "plans": { "team": { "models": { "m1": { "headers": { "x-a": REDACTED } } } } } },
        "s": { "plans": { "subscription": { "models": { "m1": { "variants": { "max": { "headers": { "x-a": REDACTED } } } } } } } }
    });
    let paths = [
        ("p", "headers.x-a"),
        ("m", "models.m1.headers.x-a"),
        ("v", "models.m1.variants.fast.variants.faster.headers.x-a"),
        ("t", "plans.team.models.m1.headers.x-a"),
        ("s", "plans.subscription.models.m1.variants.max.headers.x-a"),
    ];
    (providers, paths)
}

/// A config can't set the marker as a header value at any depth, while the reader of a `List` answer, whose
/// values are the marker, still reads it; a header holding a reference passes both.
#[test]
fn a_config_refuses_the_marker_as_a_header_value_and_a_list_reader_does_not() {
    let (providers, paths) = marked();
    let parsed = parse_config_providers(&providers, Source::Config);
    assert!(parsed.entries.is_empty(), "{:?}", parsed.entries);
    for (id, path) in paths {
        let error = parsed
            .errors
            .iter()
            .find(|e| e.provider == id)
            .unwrap_or_else(|| panic!("no error for {id}"));
        assert!(
            error
                .message
                .starts_with(&format!("{path} holds the redaction marker")),
            "{id}: {}",
            error.message
        );
    }
    let read = parse_providers(&providers, Source::Plugin);
    assert_eq!(
        (read.entries.len(), read.errors.len()),
        (5, 0),
        "{:?}",
        read.errors
    );

    let plain = json!({ "p": { "headers": { "x-a": "${env:A_VALUE}" }, "models": { "m1": { "headers": { "x-b": "env:redacted" } } } } });
    let parsed = parse_config_providers(&plain, Source::Config);
    assert_eq!(
        (parsed.entries.len(), parsed.errors.len()),
        (1, 0),
        "{:?}",
        parsed.errors
    );
}

/// `value` as a header value at each depth a header can sit, one provider each, as [`marked`] places the marker.
fn every_depth(value: &str) -> Value {
    json!({
        "p": { "headers": { "x-a": value } },
        "m": { "models": { "m1": { "headers": { "x-a": value } } } },
        "v": { "models": { "m1": { "variants": { "fast": { "variants": { "faster": { "headers": { "x-a": value } } } } } } } },
        "t": { "plans": { "team": { "models": { "m1": { "headers": { "x-a": value } } } } } },
        "s": { "plans": { "subscription": { "models": { "m1": { "variants": { "max": { "headers": { "x-a": value } } } } } } } }
    })
}

/// A config's header value may be only a reference, at any depth: a plain value is refused, naming
/// the header's path and no byte of the value, as is a value that only holds a reference somewhere after its start.
/// The reader of a `List` answer still reads a plain value. An entry that also holds the marker is refused for the
/// marker. Twin: each form of reference passes.
#[test]
fn a_config_refuses_a_header_value_that_is_not_a_reference() {
    const SAYS: &str =
        "must be a reference: ${env:…}, ${file:…}, keychain:, env:, file: or <scheme>://";
    let (_, paths) = marked();
    let plain = every_depth("Bearer SECRETPLAIN");
    let parsed = parse_config_providers(&plain, Source::Config);
    assert!(parsed.entries.is_empty(), "{:?}", parsed.entries);
    for (id, path) in paths {
        let error = parsed
            .errors
            .iter()
            .find(|e| e.provider == id)
            .unwrap_or_else(|| panic!("no error for {id}"));
        assert_eq!(
            (error.refusal, error.message.as_str()),
            (SAYS, format!("{path} {SAYS}").as_str()),
            "{id}"
        );
        let shown = format!("{error} {error:?}");
        assert!(
            !shown.contains("SECRETPLAIN") && !shown.contains("Bearer"),
            "{shown}"
        );
    }
    let read = parse_providers(&plain, Source::Plugin);
    assert_eq!(
        (read.entries.len(), read.errors.len()),
        (5, 0),
        "{:?}",
        read.errors
    );

    for near in [
        "",
        "${env:}",
        "${env:X",
        "${ENV:X}",
        "${keychain:X}",
        "Bearer ${env:X}",
        "Env:X",
        "HTTPS://vault/x",
        "://x",
    ] {
        let parsed = parse_config_providers(
            &json!({ "p": { "headers": { "x-a": near } } }),
            Source::Config,
        );
        assert_eq!(
            parsed
                .errors
                .iter()
                .map(|e| (e.field.as_str(), e.refusal))
                .collect::<Vec<_>>(),
            [("headers", SAYS)],
            "{near:?}"
        );
    }

    let both = json!({ "p": { "headers": { "x-a": "plain", "x-b": REDACTED } } });
    let parsed = parse_config_providers(&both, Source::Config);
    assert!(
        parsed.errors[0]
            .message
            .starts_with("headers.x-b holds the redaction marker"),
        "{:?}",
        parsed.errors
    );

    for reference in [
        "${env:X}",
        "${file:/run/key}",
        "${env:X} and after",
        "keychain:svc/acct",
        "env:X",
        "file:/run/key",
        "vault://kv/x",
        "op+ssh://x",
    ] {
        let parsed = parse_config_providers(&every_depth(reference), Source::Config);
        assert_eq!(
            (parsed.entries.len(), parsed.errors.len()),
            (5, 0),
            "{reference:?}: {:?}",
            parsed.errors
        );
    }
}

/// The merged config is its own source, written `config`, and opens a local address as both config layers do.
#[test]
fn the_merged_config_is_its_own_source() {
    assert_eq!(
        serde_json::to_value(Source::Config).unwrap(),
        json!("config")
    );
    assert_eq!(
        serde_json::from_value::<Source>(json!("config")).unwrap(),
        Source::Config
    );
    assert!(Source::Config.opens_local());
    let parsed = parse_config_providers(
        &json!({ "own": { "base_url": "http://127.0.0.1:8080/v1" } }),
        Source::Config,
    );
    let own = &parsed.entries[0];
    assert_eq!(
        own.base_url,
        Some(Endpoint {
            url: "http://127.0.0.1:8080/v1".into(),
            source: Source::Config
        })
    );
    assert!(own.base_url.as_ref().unwrap().may_name_local(false));
}

/// Each check a provider's model gets, on a model under each of the five plans: the error names the plan
/// model's path, and the same model with good values parses.
#[test]
fn a_plan_model_is_checked_as_a_provider_model_is() {
    let bad = [
        (json!({ "cost": { "input": -1 } }), "cost.input"),
        (
            json!({ "compatibility": { "max_parallel_tool_calls": 0 } }),
            "compatibility.max_parallel_tool_calls",
        ),
        (json!({ "toolset": "Bad Toolset" }), "toolset"),
    ];
    let entry = |plan: &str, model: Value| json!({ "acme": { "plans": { plan: { "models": { "m1": model } } } } });
    for plan in ["subscription", "team", "enterprise", "api", "local"] {
        for (model, at) in &bad {
            let parsed = parse_providers(&entry(plan, model.clone()), Source::User);
            let path = format!("plans.{plan}.models.m1.{at}");
            assert!(parsed.entries.is_empty(), "{path} passed");
            assert!(
                parsed.errors[0].message.starts_with(&path),
                "{path}: {}",
                parsed.errors[0].message
            );
        }
        // Twin: the same model with good values parses.
        let good = json!({ "cost": { "input": 0 }, "compatibility": { "max_parallel_tool_calls": 1 }, "toolset": "good-set" });
        let parsed = parse_providers(&entry(plan, good), Source::User);
        assert!(parsed.errors.is_empty(), "{plan}: {:?}", parsed.errors);
    }
}

/// No byte of a refused value reaches an error: not its message, its Display, its field or its refusal. Each
/// case holds a secret where the config must not have one: a credential reference, an auth.refs value or
/// label, an enum word, a toolset (on a provider's model and on a plan's model), a misplaced string holding a
/// backtick, a quote or a newline, a number, the redaction marker, and an enum word holding the lib's own
/// marker words. The field is the entry's top-level key, and a serde refusal's message is that key and the
/// refusal, in the lib's words.
#[test]
fn a_refused_entrys_error_holds_no_byte_of_the_value() {
    let cases = [
        (
            "ref",
            json!({ "auth": { "type": "api_key", "ref": "sk-SECRETREF" } }),
            "auth",
            "auth.ref is not keychain:",
        ),
        (
            "refs",
            json!({ "auth": { "type": "api_key", "refs": { "main": "sk-SECRETREFS" } } }),
            "auth",
            "auth.refs.main is not keychain:",
        ),
        (
            "label",
            json!({ "auth": { "type": "api_key", "refs": { "sk SECRETLABEL": "env:KEY" } } }),
            "auth",
            "auth.refs has a label",
        ),
        (
            "enum",
            json!({ "transport": "SECRETENUM" }),
            "transport",
            "transport: the value isn't one of the words",
        ),
        (
            "toolset",
            json!({ "models": { "m1": { "toolset": "SECRET TOOLSET" } } }),
            "models",
            "models.m1.toolset must match",
        ),
        (
            "plan",
            json!({ "plans": { "team": { "models": { "m1": { "toolset": "SECRET PLAN" } } } } }),
            "plans",
            "plans.team.models.m1.toolset must match",
        ),
        (
            "tick",
            json!({ "headers": "a`SECRETTICK`b" }),
            "headers",
            "headers: the value has the wrong type",
        ),
        (
            "quote",
            json!({ "headers": "x\"SECRETQUOTE\"y" }),
            "headers",
            "headers: the value has the wrong type",
        ),
        (
            "newline",
            json!({ "headers": "line\nSECRETNEWLINE" }),
            "headers",
            "headers: the value has the wrong type",
        ),
        (
            "int",
            json!({ "name": 31415926 }),
            "name",
            "name: the value has the wrong type",
        ),
        (
            "float",
            json!({ "models": { "m1": { "limit": { "context": 27182818.5 } } } }),
            "models",
            "models: the value has the wrong type",
        ),
        (
            "marker-words",
            json!({ "transport": "holds the redaction marker" }),
            "transport",
            "transport: the value isn't one of the words",
        ),
        (
            "marker",
            json!({ "headers": { "x-a": REDACTED } }),
            "headers",
            "headers.x-a holds the redaction marker",
        ),
    ];
    let secrets = ["SECRET", "31415926", "27182818"];
    let providers = Value::Object(
        cases
            .iter()
            .map(|(id, entry, _, _)| ((*id).to_owned(), entry.clone()))
            .collect(),
    );
    let parsed = parse_config_providers(&providers, Source::User);
    assert!(
        parsed.entries.is_empty(),
        "{:?}",
        parsed.entries.iter().map(|e| &e.id).collect::<Vec<_>>()
    );
    for (id, _, field, starts) in cases {
        let error = parsed
            .errors
            .iter()
            .find(|e| e.provider == id)
            .unwrap_or_else(|| panic!("{id}: no error"));
        let shown = format!(
            "{} | {error} | {} | {}",
            error.message, error.field, error.refusal
        );
        for secret in secrets {
            assert!(!shown.contains(secret), "{id}: {shown}");
        }
        assert_eq!(error.field, field, "{id}: {shown}");
        assert!(error.message.starts_with(starts), "{id}: {shown}");
        assert!(error.message.ends_with(error.refusal), "{id}: {shown}");
    }
    // The lib's marker words in an enum value are an enum refusal, not the marker's.
    let words = parsed
        .errors
        .iter()
        .find(|e| e.provider == "marker-words")
        .unwrap();
    assert_eq!(
        words.refusal,
        "the value isn't one of the words this field takes"
    );
    // Twin: the same entries with good values parse.
    let good = json!({ "a": { "auth": { "type": "api_key", "ref": "env:KEY", "refs": { "main": "env:KEY" } }, "transport": "http",
                              "models": { "m1": { "toolset": "good-set", "limit": { "context": 1000 } } }, "headers": { "x-a": "${env:A}" }, "name": "A" } });
    let parsed = parse_config_providers(&good, Source::User);
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
}

/// An `auth.refs` label that doesn't match the label form is refused before any ref is checked, so a bad ref
/// under a bad label is refused as the label, never named by it: no byte of the label or the ref reaches the
/// error. Its twin, a good label over the same bad ref, is named by that label.
#[test]
fn a_bad_label_over_a_bad_ref_is_refused_as_the_label() {
    let refs = |label: &str| json!({ "a": { "auth": { "type": "api_key", "refs": { label: "sk-SECRETREF" } } } });
    let (bad, good) = (refs("sk SECRETLABEL"), refs("main"));
    for parsed in [
        parse_providers(&bad, Source::User),
        parse_config_providers(&bad, Source::User),
    ] {
        let error = &parsed.errors[0];
        let shown = format!(
            "{} | {error} | {} | {}",
            error.message, error.field, error.refusal
        );
        assert!(!shown.contains("SECRET"), "{shown}");
        assert_eq!(error.field, "auth");
        assert!(
            error.message.starts_with("auth.refs has a label"),
            "{shown}"
        );
    }
    // Twin: a good label over the same bad ref is named by its label.
    for parsed in [
        parse_providers(&good, Source::User),
        parse_config_providers(&good, Source::User),
    ] {
        assert!(
            parsed.errors[0]
                .message
                .starts_with("auth.refs.main is not keychain:"),
            "{:?}",
            parsed.errors
        );
    }
}

/// A user `toolset` replaces the shipped shell default for a GPT-5 model. The shipped form reads `shell` and
/// the user's reads `structured`; laid over it the way the catalog merge lays one entry over another (models
/// per id, any other field replaced whole) and read back, only the user's toolset stands.
#[test]
fn a_user_toolset_overrides_the_shipped_shell_default() {
    fn overlay(low: &mut Value, high: &Value) {
        match (low, high) {
            (Value::Object(low), Value::Object(high)) => {
                for (key, value) in high {
                    match low.get_mut(key) {
                        Some(at @ Value::Object(_)) if value.is_object() => overlay(at, value),
                        _ => {
                            low.insert(key.clone(), value.clone());
                        }
                    }
                }
            }
            (low, high) => *low = high.clone(),
        }
    }
    let mut shipped = json!({ "openai": { "models": { "gpt-5.4": { "name": "GPT-5.4" } } } });
    let shipped_read = Snapshot::parse(shipped.to_string().as_bytes(), Source::Shipped)
        .expect("the shipped form parses");
    assert_eq!(
        shipped_read.providers[0].models["gpt-5.4"]
            .fields
            .toolset
            .as_deref(),
        Some("shell")
    );
    let user = json!({ "openai": { "models": { "gpt-5.4": { "toolset": "structured" } } } });
    let user_read = parse_config_providers(&user, Source::User);
    assert!(user_read.errors.is_empty(), "{:?}", user_read.errors);
    assert_eq!(
        user_read.entries[0].models["gpt-5.4"]
            .fields
            .toolset
            .as_deref(),
        Some("structured")
    );
    overlay(&mut shipped, &user);
    let merged = Snapshot::parse(shipped.to_string().as_bytes(), Source::User)
        .expect("the merged form parses");
    let model = &merged.providers[0].models["gpt-5.4"].fields;
    assert_eq!(model.toolset.as_deref(), Some("structured"));
    assert_eq!(
        model.name.as_deref(),
        Some("GPT-5.4"),
        "the shipped fields survive"
    );
}
