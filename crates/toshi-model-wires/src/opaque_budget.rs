//! Byte budgets for provider-owned reasoning and tool signatures in a request's JSON steps.

use base64::Engine;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use serde_json::Value;

use super::openai_chat::step_kind;

pub(crate) const MAX_OPAQUE_ITEM_BYTES: usize = 1024 * 1024;
pub(crate) const MAX_REQUEST_OPAQUE_BYTES: usize = 4 * 1024 * 1024;

const COMPACTION_PREFIXES: &[&[u8]] = &[
    b"\0toshi:responses:compaction:v1\0",
    b"\0toshi:anthropic:compaction:v1\0",
];
const WRAPPER_PREFIXES: &[&[u8]] = &[
    b"\0toshi:responses:encrypted:v1\0",
    b"\0toshi:anthropic:omitted:v1\0",
    b"\0toshi:anthropic:redacted:v1\0",
];

pub(crate) const fn within_item_budget(byte_len: usize) -> bool {
    byte_len <= MAX_OPAQUE_ITEM_BYTES
}

/// Keep a contiguous suffix of same-realm opaque steps. An active tool loop can
/// exceed the aggregate budget, but no single item can exceed the request budget.
/// Server compactions are replayed independently of the mask.
pub(crate) fn kept_opaque_step_mask(steps: &[Value], realm: &str, max_bytes: usize) -> Vec<bool> {
    let last_user_idx = steps
        .iter()
        .rposition(|step| matches!(step_kind(step), "USER" | "NOTE" | "MESSAGE"));
    let mut keep = vec![true; steps.len()];
    let mut used = 0usize;
    let mut pruned = false;
    for idx in (0..steps.len()).rev() {
        let (step_bytes, max_item_bytes) = step_sizes(&steps[idx], realm);
        if step_bytes == 0 {
            continue;
        }
        let active = last_user_idx.map_or(idx + 1 == steps.len(), |u| idx > u);
        let total = used.saturating_add(step_bytes);
        if pruned || max_item_bytes > max_bytes || (!active && total > max_bytes) {
            keep[idx] = false;
            pruned = true;
        } else {
            used = total;
        }
    }
    keep
}

fn step_sizes(step: &Value, realm: &str) -> (usize, usize) {
    let reasoning = step["parts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|part| part.get("reasoning"))
        .map(|item| (item, true));
    let calls = step["toolCalls"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|call| (call, false));
    let mut total = 0usize;
    let mut largest = 0usize;
    for (item, is_reasoning) in reasoning.chain(calls) {
        if item["realm"].as_str() != Some(realm) {
            continue;
        }
        let Some(opaque) = item["opaque"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let len = match decode_opaque(opaque) {
            Some(bytes) => {
                if is_reasoning && COMPACTION_PREFIXES.iter().any(|p| bytes.starts_with(p)) {
                    continue;
                }
                WRAPPER_PREFIXES
                    .iter()
                    .find_map(|&p| bytes.strip_prefix(p))
                    .unwrap_or(&bytes)
                    .len()
            }
            None => opaque.len(),
        };
        total = total.saturating_add(len);
        largest = largest.max(len);
    }
    (total, largest)
}

fn decode_opaque(opaque: &str) -> Option<Vec<u8>> {
    const CONFIG: GeneralPurposeConfig =
        GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent);
    const STANDARD: GeneralPurpose = GeneralPurpose::new(&base64::alphabet::STANDARD, CONFIG);
    const URL_SAFE: GeneralPurpose = GeneralPurpose::new(&base64::alphabet::URL_SAFE, CONFIG);

    STANDARD
        .decode(opaque)
        .or_else(|_| URL_SAFE.decode(opaque))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
    use serde_json::json;

    const REALM: &str = "wire@https://provider.test";
    const MIB: usize = 1024 * 1024;

    fn reasoning(bytes: &[u8]) -> Value {
        json!({"kind": "AGENT", "parts": [{"reasoning": {
            "realm": REALM, "opaque": STANDARD.encode(bytes)
        }}]})
    }

    fn sized(len: usize) -> Value {
        reasoning(&vec![0xff; len])
    }

    fn mask(steps: &[Value]) -> Vec<bool> {
        kept_opaque_step_mask(steps, REALM, MAX_REQUEST_OPAQUE_BYTES)
    }

    #[test]
    fn item_limit_is_inclusive() {
        assert!(within_item_budget(MIB));
        assert!(!within_item_budget(MIB + 1));
    }

    #[test]
    fn newest_four_historical_mebibytes_fit() {
        let mut steps = vec![sized(MIB); 6];
        steps.push(json!({"kind": "STEP_KIND_USER"}));
        assert_eq!(mask(&steps), [false, false, true, true, true, true, true]);
    }

    #[test]
    fn older_small_item_cannot_fill_a_hole() {
        let steps = [
            sized(100 * 1024),
            sized(3 * MIB),
            sized(2 * MIB),
            json!({"kind": "USER"}),
        ];
        assert_eq!(mask(&steps), [false, false, true, true]);
    }

    #[test]
    fn active_loop_can_exceed_total_but_not_with_one_oversized_item() {
        let call =
            json!({"toolCalls": [{"realm": REALM, "opaque": STANDARD.encode(vec![0; MIB])}]});
        let mut steps = vec![sized(1), json!({"kind": "STEP_KIND_NOTE"}), sized(MIB)];
        steps.extend(vec![call; 4]);
        assert_eq!(mask(&steps), [false, true, true, true, true, true, true]);
        steps.push(sized(4 * MIB + 1));
        assert_eq!(
            mask(&steps),
            [false, true, false, false, false, false, false, false]
        );
    }

    #[test]
    fn both_server_compactions_are_free_even_across_a_pruned_step() {
        let responses = reasoning(b"\0toshi:responses:compaction:v1\0summary");
        let anthropic = reasoning(b"\0toshi:anthropic:compaction:v1\0summary");
        let steps = [
            responses,
            sized(1),
            anthropic,
            sized(1),
            json!({"kind": "MESSAGE"}),
        ];
        assert_eq!(
            kept_opaque_step_mask(&steps, REALM, 1),
            [true, false, true, true, true]
        );
    }

    #[test]
    fn foreign_realm_reasoning_and_calls_are_free() {
        let foreign = json!({"realm": "wire@https://other.test", "opaque": "AQID"});
        let step = json!({"parts": [{"reasoning": foreign}], "toolCalls": [foreign]});
        assert_eq!(
            kept_opaque_step_mask(&[sized(1), step], REALM, 1),
            [true, true]
        );
    }

    #[test]
    fn count_only_provider_bytes_and_fall_back_to_invalid_base64_length() {
        let mut step = reasoning(b"\0toshi:responses:encrypted:v1\0xyz");
        step["toolCalls"] = json!([
            {"realm": REALM, "opaque": URL_SAFE_NO_PAD.encode(b"\0toshi:anthropic:omitted:v1\0\xff\xfe")},
            {"realm": REALM, "opaque": STANDARD.encode(b"\0toshi:anthropic:redacted:v1\0x")},
            {"realm": REALM, "opaque": "!bad"},
        ]);
        assert_eq!(step_sizes(&step, REALM), (10, 4));
        // Without a user boundary only the final step gets the active-turn exemption.
        assert_eq!(
            kept_opaque_step_mask(&[step.clone(), step], REALM, 4),
            [false, true]
        );
    }
}
