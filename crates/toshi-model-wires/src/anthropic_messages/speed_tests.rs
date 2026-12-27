//! `settings["speed"]` on the Messages wire: a non-standard speed emits `speed` and the fast-mode
//! beta; `"standard"` emits `speed` alone; unset emits neither.

use super::*;
use crate::test_support::encoded_body_and_headers;
use serde_json::json;

const BASE: &str = "https://example.invalid";

fn beta(headers: &[(String, String)]) -> Option<String> {
    headers
        .iter()
        .find(|(name, _)| name == "anthropic-beta")
        .map(|(_, value)| value.clone())
}

#[test]
fn fast_speed_emits_speed_and_fast_mode_beta() {
    let (body, headers) = encoded_body_and_headers(
        json!({"modelRef": "a/m", "settings": {"speed": "fast"}}),
        BASE,
        encode,
    );
    assert_eq!(body["speed"], json!("fast"));
    let beta = beta(&headers).expect("anthropic-beta header");
    assert!(
        beta.split(',')
            .any(|b| b == replay::ANTHROPIC_FAST_MODE_BETA),
        "beta: {beta}"
    );
}

#[test]
fn standard_speed_emits_speed_without_fast_mode_beta() {
    let (body, headers) = encoded_body_and_headers(
        json!({"modelRef": "a/m", "settings": {"speed": "standard"}}),
        BASE,
        encode,
    );
    assert_eq!(body["speed"], json!("standard"));
    assert!(!beta(&headers).is_some_and(|beta| beta.contains(replay::ANTHROPIC_FAST_MODE_BETA)));
}

#[test]
fn unset_speed_emits_neither_speed_nor_beta() {
    let (body, headers) = encoded_body_and_headers(json!({"modelRef": "a/m"}), BASE, encode);
    assert!(body.get("speed").is_none());
    assert!(!beta(&headers).is_some_and(|beta| beta.contains(replay::ANTHROPIC_FAST_MODE_BETA)));
}
