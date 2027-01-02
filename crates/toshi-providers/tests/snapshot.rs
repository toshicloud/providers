//! The snapshot's schema check against the shared fixtures, and the reader for models.dev's shape.
//!
//! The fixtures in `fixtures/catalog-snapshot/` are built in from their own files, never copied: each file is
//! `{"$why": ..., "snapshot": ...}`, and the schema itself judges the same files on the other side.

use serde_json::{Value, json};
use toshi_providers::{
    SHIPPED, Snapshot, Source, check, resolve, shipped_provider, shipped_providers,
};

/// The fixtures of one kind, each a file name in `fixtures/catalog-snapshot/<kind>/` and its text, built in.
/// A lib's tests read only their own files, through `include_str!`, so each file is named here. Adding one is
/// one line, and the build fails on a name with no file.
macro_rules! fixtures {
    ($kind:literal: $($name:literal),* $(,)?) => {
        [$(($name, include_str!(concat!("fixtures/catalog-snapshot/", $kind, "/", $name)))),*]
    };
}

const VALID: &[(&str, &str)] = &fixtures!("valid":
    "config-form-fields.json",
    "empty.json",
    "integral-number-is-an-integer.json",
    "model-key-with-a-slash.json",
    "models-dev-provider.json",
    "provider-id-characters.json",
    "provider-id-equals-key.json",
    "provider-with-no-fields.json",
    "unknown-modality-name.json",
    "unknown-provider-field-types.json",
    "zero-limit-and-cost.json",
);

const INVALID: &[(&str, &str)] = &fixtures!("invalid":
    "cost-bool.json",
    "cost-negative.json",
    "cost-not-object.json",
    "cost-string.json",
    "limit-above-2-53.json",
    "limit-fraction.json",
    "limit-negative.json",
    "limit-not-object.json",
    "limit-null.json",
    "limit-string.json",
    "modalities-input-not-array.json",
    "modalities-not-object.json",
    "modalities-output-item-number.json",
    "model-id-null.json",
    "model-name-number.json",
    "model-not-object.json",
    "models-array.json",
    "provider-api-object.json",
    "provider-id-empty.json",
    "provider-id-number.json",
    "provider-id-starts-with-hyphen.json",
    "provider-id-with-slash.json",
    "provider-id-with-space.json",
    "provider-name-null.json",
    "provider-not-object.json",
    "provider-npm-number.json",
    "provider-null.json",
    "second-provider-breaks.json",
    "top-level-array.json",
    "top-level-null.json",
    "top-level-string.json",
);

/// Every fixture of one kind, `valid` or `invalid`, as (file name, snapshot), in name order.
fn fixtures(kind: &str) -> Vec<(String, Value)> {
    let files = match kind {
        "valid" => VALID,
        "invalid" => INVALID,
        other => panic!("no fixture kind {other:?}"),
    };
    let mut out: Vec<(String, Value)> = files
        .iter()
        .map(|(name, text)| {
            let case: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                case["$why"].as_str().is_some_and(|why| !why.is_empty()),
                "{name}: no $why"
            );
            let snapshot = case
                .get("snapshot")
                .unwrap_or_else(|| panic!("{name}: no snapshot"))
                .clone();
            ((*name).to_owned(), snapshot)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[test]
fn every_valid_fixture_passes_the_check_and_parses() {
    let cases = fixtures("valid");
    assert!(cases.len() >= 10, "{} valid fixtures", cases.len());
    for (name, snapshot) in cases {
        assert_eq!(check(&snapshot), Ok(()), "{name}");
        let parsed = Snapshot::parse(snapshot.to_string().as_bytes(), Source::Refreshed);
        assert!(parsed.is_ok(), "{name}: {parsed:?}");
    }
}

#[test]
fn every_invalid_fixture_fails_the_check_and_does_not_parse() {
    let cases = fixtures("invalid");
    assert!(cases.len() >= 20, "{} invalid fixtures", cases.len());
    for (name, snapshot) in cases {
        let refused = check(&snapshot);
        assert!(refused.is_err(), "{name}: the check passed it");
        assert!(
            Snapshot::parse(snapshot.to_string().as_bytes(), Source::Refreshed).is_err(),
            "{name}"
        );
    }
}

/// A limit above 2^53 is refused, a plain integer as well as a float, so none is read as `u64::MAX`; 2^53
/// itself passes.
#[test]
fn a_limit_above_2_53_is_refused_and_2_53_passes() {
    let snapshot =
        |n: &str| format!(r#"{{"acme": {{"models": {{"m1": {{"limit": {{"input": {n}}}}}}}}}}}"#);
    for n in ["9007199254740993", "18446744073709551615", "1e30"] {
        let text = snapshot(n);
        assert!(
            Snapshot::parse(text.as_bytes(), Source::Refreshed).is_err(),
            "{n} passed"
        );
        assert!(
            check(&serde_json::from_str(&text).unwrap()).is_err(),
            "{n} passed the check"
        );
    }
    let parsed = Snapshot::parse(snapshot("9007199254740992").as_bytes(), Source::Refreshed)
        .expect("2^53 passes");
    assert_eq!(
        parsed.providers[0].models["m1"]
            .fields
            .limit
            .as_ref()
            .and_then(|l| l.input),
        Some(1 << 53)
    );
}

#[test]
fn the_check_names_where_a_snapshot_breaks() {
    let snapshot = json!({ "acme": { "models": { "org/m~1": { "cost": { "input": -1 } } } } });
    let refused = check(&snapshot).expect_err("a negative cost");
    assert_eq!(
        refused.0,
        "/acme/models/org~1m~01/cost/input must be at least 0"
    );
    assert_eq!(
        check(&json!([])).expect_err("an array").0,
        "the snapshot must be an object"
    );
}

/// A provider whose `id` is not its key passes the schema, which can't say otherwise, and the reader still
/// refuses it.
#[test]
fn a_provider_id_other_than_its_key_passes_the_check_and_is_refused_by_the_reader() {
    let snapshot = json!({ "acme": { "id": "other" } });
    assert_eq!(check(&snapshot), Ok(()));
    assert!(Snapshot::parse(snapshot.to_string().as_bytes(), Source::Refreshed).is_err());
}

/// `status` is a string and `deprecated` a boolean: a snapshot that writes either another way doesn't check.
#[test]
fn a_mistyped_status_or_deprecated_breaks_the_snapshot() {
    for (key, value) in [
        ("status", json!(1)),
        ("status", json!(null)),
        ("deprecated", json!("yes")),
        ("deprecated", json!(null)),
    ] {
        let error =
            check(&json!({ "acme": { "models": { "m1": { key: value } } } })).expect_err(key);
        assert!(
            error.0.starts_with(&format!("/acme/models/m1/{key} ")),
            "{error}"
        );
    }
}

#[test]
fn shipped_grok_models_resolve_over_responses() {
    let xai = shipped_provider("xai").expect("xai is shipped");
    assert_eq!(xai.wire, Some("openai-responses"));
    assert_eq!(xai.catalog_endpoint, Some("https://api.x.ai/v1"));
    let providers = shipped_providers().unwrap();
    for model in [
        "grok-4.3",
        "grok-4.5",
        "grok-4.6",
        "grok-4.7",
        "grok-4.20-0309-non-reasoning",
        "grok-4.20-multi-agent-0309",
        "grok-4.20-0309-reasoning",
    ] {
        let resolved = resolve(providers, &format!("xai/{model}")).unwrap();
        assert_eq!(resolved.model_key, model);
        assert_eq!(resolved.wire, "openai-responses");
    }
}

/// The shipped catalog: `openai`'s `gpt-5.4` defaults to the shell toolset, and an `anthropic` `claude-*`
/// model sets none.
#[test]
fn the_shipped_catalog_defaults_gpt_5_to_shell_and_leaves_claude_unset() {
    let providers = shipped_providers().expect("the shipped catalog parses");
    let openai = providers
        .iter()
        .find(|p| p.id == "openai")
        .expect("openai is shipped");
    assert_eq!(
        openai.models["gpt-5.4"].fields.toolset.as_deref(),
        Some("shell")
    );
    let anthropic = providers
        .iter()
        .find(|p| p.id == "anthropic")
        .expect("anthropic is shipped");
    let claude = anthropic
        .models
        .keys()
        .find(|id| id.starts_with("claude-"))
        .expect("a claude model");
    assert_eq!(anthropic.models[claude].fields.toolset, None, "{claude}");
}

/// The shipped catalog parses out of the box and resolves the models it ships with their fast-mode variants,
/// by `#fast` and by the `-fast` suffix sugar alike.
#[test]
fn the_shipped_catalog_resolves_its_fast_variants() {
    let snapshot = Snapshot::parse(SHIPPED, Source::Shipped).expect("the shipped catalog parses");
    let entries = &snapshot.providers;
    let resolved = |text: &str| resolve(entries, text).unwrap_or_else(|e| panic!("{text}: {e}"));
    let cost = |r: &toshi_providers::Resolved| {
        let c = r.effective_cost().expect("a cost");
        (c.input, c.output, c.cache_read, c.cache_write)
    };
    for (text, key) in [
        ("openai/gpt-6.3-astra", "gpt-6.3-astra"),
        (
            "openai/gpt-6.3-astra-healthcare",
            "gpt-6.3-astra-healthcare",
        ),
    ] {
        let r = resolved(text);
        assert_eq!(r.model_key, key, "{text}");
        assert_eq!(r.parsed.variant, None, "{text}");
        let limit = r.model.fields.limit.as_ref().expect("a limit");
        assert_eq!(
            (limit.context, limit.input, limit.output),
            (Some(1_050_000), Some(922_000), Some(128_000)),
            "{text}"
        );
        assert_eq!(
            cost(&r),
            (Some(8.0), Some(40.0), Some(0.4), Some(10.0)),
            "{text}"
        );
    }
    for text in [
        "openai/gpt-6.3-astra-fast",
        "openai/gpt-6.3-astra#fast",
        "openai/gpt-6.3-astra-healthcare#fast",
    ] {
        let r = resolved(text);
        assert_eq!(r.parsed.variant.as_deref(), Some("fast"), "{text}");
        assert!(
            r.model_key.starts_with("gpt-6.3-astra"),
            "{text}: {}",
            r.model_key
        );
        assert_eq!(
            r.body.as_ref().unwrap()["service_tier"],
            "priority",
            "{text}"
        );
        assert_eq!(
            cost(&r),
            (Some(16.0), Some(80.0), Some(0.8), Some(20.0)),
            "{text}"
        );
    }
    let r = resolved("openai/gpt-6.2-sol#fast");
    assert_eq!(r.model_key, "gpt-6.2-sol");
    assert_eq!(r.body.as_ref().unwrap()["service_tier"], "priority");
    assert_eq!(cost(&r), (Some(4.0), Some(20.0), Some(0.2), Some(5.0)));
    let r = resolved("openai/gpt-6.2-sol#ultrafast");
    assert_eq!(r.parsed.variant.as_deref(), Some("ultrafast"));
    assert_eq!(r.body.as_ref().unwrap()["service_tier"], "ultrafast");
    let r = resolved("openai/gpt-6.2-astra#fast");
    assert_eq!(r.body.as_ref().unwrap()["service_tier"], "priority");
    assert_eq!(cost(&r), (Some(16.0), Some(80.0), Some(0.8), Some(20.0)));
    let r = resolved("anthropic/claude-opus-5-5#fast");
    assert_eq!(r.model_key, "claude-opus-5-5");
    assert_eq!(r.body.as_ref().unwrap()["speed"], "fast");
    assert_eq!(cost(&r), (Some(8.0), Some(40.0), Some(0.4), Some(10.0)));
    for (text, key, expected_cost) in [
        (
            "openai/gpt-6.1-terra-fast",
            "gpt-6.1-terra",
            (Some(2.0), Some(10.0), Some(0.1), Some(2.5)),
        ),
        (
            "openai/gpt-6.1-sol-fast",
            "gpt-6.1-sol",
            (Some(4.0), Some(20.0), Some(0.2), Some(5.0)),
        ),
        (
            "openai/gpt-6-astra-fast",
            "gpt-6-astra",
            (Some(20.0), Some(100.0), Some(2.0), Some(25.0)),
        ),
        (
            "openai/gpt-6-sol-fast",
            "gpt-6-sol",
            (Some(4.0), Some(20.0), Some(0.4), Some(5.0)),
        ),
        (
            "openai/gpt-6-luna-fast",
            "gpt-6-luna",
            (Some(0.2), Some(1.0), Some(0.02), Some(0.25)),
        ),
        (
            "openai/gpt-5.4-fast",
            "gpt-5.4",
            (Some(5.0), Some(30.0), Some(0.5), None),
        ),
        (
            "openai/gpt-5.4-mini-fast",
            "gpt-5.4-mini",
            (Some(1.5), Some(9.0), Some(0.15), None),
        ),
    ] {
        let r = resolved(text);
        assert_eq!(r.model_key, key, "{text}");
        assert_eq!(r.parsed.variant.as_deref(), Some("fast"), "{text}");
        assert_eq!(
            r.body.as_ref().unwrap()["service_tier"],
            "priority",
            "{text}"
        );
        assert_eq!(cost(&r), expected_cost, "{text}");
    }
}
