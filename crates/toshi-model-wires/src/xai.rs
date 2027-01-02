//! xAI conversation affinity and deterministic compaction headers shared by both OpenAI wires.
#![forbid(unsafe_code)]

use serde_json::Value;

use crate::common::{cache_retention_off, json_as_i64};
use crate::openai_chat::origin;
use crate::replay::clamp_prompt_cache_key;
use crate::request::header;
use crate::types::Header;

pub(crate) fn is_xai_target(provider_id: &str, base_url: &str) -> bool {
    // origin strips userinfo. Reject it before matching, without changing other wires' realms.
    let Some((_, rest)) = base_url.split_once("://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') || base_url.contains('\\') {
        return false;
    }
    let named = provider_id.eq_ignore_ascii_case("xai");
    if !named && !authority.contains(['x', 'X']) {
        return false;
    }
    let Some(origin) = origin(base_url) else {
        return false;
    };
    if named {
        return true;
    }
    let (_, authority) = origin.split_once("://").unwrap();
    let host = authority.split(':').next().unwrap_or_default();
    let Some(prefix) = host.strip_suffix(".x.ai") else {
        return false;
    };
    // Match api.x.ai on a label boundary, not a lookalike such as evilapi.x.ai.
    if prefix.ends_with("api") && prefix != "api" && !prefix.ends_with(".api") {
        return false;
    }
    prefix.split('.').all(|label| {
        !label.is_empty()
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

fn usable(value: &Value) -> Option<&str> {
    let raw = value.as_str()?;
    if raw.contains(['\r', '\n']) {
        return None;
    }
    let text = raw.trim();
    (!text.is_empty()).then_some(text)
}

fn count(value: &Value) -> Option<String> {
    value
        .as_u64()
        .or_else(|| u64::try_from(json_as_i64(value)?).ok())
        .map(|n| n.to_string())
}

pub(crate) fn append_headers(
    headers: &mut Vec<Header>,
    provider_id: &str,
    base_url: &str,
    settings: &Value,
) {
    if !is_xai_target(provider_id, base_url) {
        return;
    }
    let mut add = |name: &str, value: &str| {
        if !headers.iter().any(|h| h.name.eq_ignore_ascii_case(name)) {
            headers.push(header(name, value));
        }
    };
    let caching = !cache_retention_off(settings);
    let key = if caching {
        usable(&settings["prompt_cache_key"]).and_then(clamp_prompt_cache_key)
    } else {
        None
    };
    let session = usable(&settings["session_id"]);
    let root = usable(&settings["root_session_id"]);
    let conv = usable(&settings["x_grok_conv_id"])
        .or(session)
        .or(key.as_deref());
    if let Some(id) = conv {
        add("x-grok-conv-id", id);
    }
    if caching {
        if let Some(group) = usable(&settings["x_grok_conv_group_id"]) {
            add("x-grok-conv-group-id", group);
        } else if let Some(seed) = root.or(key.as_deref()).or(session) {
            add("x-grok-conv-group-id", &uuid_v5(NAMESPACE_DNS, seed));
        }
    }

    let turn = count(&settings["x_grok_turn_idx"]).or_else(|| count(&settings["turn_idx"]));
    if let Some(index) = &turn {
        add("x-grok-turn-idx", index);
    }
    if let Some(id) = usable(&settings["x_grok_req_id"]) {
        add("x-grok-req-id", id);
    } else if settings["compaction"] == true || settings["request_purpose"] == "compaction" {
        let id = usable(&settings["compaction_request_id"]).map_or_else(
            || {
                let conversation = conv.or(root).or(session).unwrap_or_default();
                let index = turn.as_deref().unwrap_or_default();
                uuid_v5(NAMESPACE_DNS, &format!("compaction:{conversation}:{index}"))
            },
            str::to_owned,
        );
        add("x-grok-req-id", &format!("xai-compact-{id}"));
    }
    if let Some(at) = ["x_compaction_at", "compaction_at"]
        .into_iter()
        .find_map(|name| {
            count(&settings[name]).or_else(|| usable(&settings[name]).map(str::to_owned))
        })
    {
        add("x-compaction-at", &at);
    }
    if let Some(left) = count(&settings["x_compactions_remaining"])
        .or_else(|| count(&settings["compactions_remaining"]))
    {
        add("x-compactions-remaining", &left);
    }
}

// RFC 4122 DNS namespace, fixed across sessions, processes and both wires.
const NAMESPACE_DNS: [u8; 16] = 0x6ba7b810_9dad_11d1_80b4_00c04fd430c8_u128.to_be_bytes();

/// RFC 4122 §4.3: SHA-1 over the network-order namespace and UTF-8 name, truncated
/// to 128 bits with the version and variant set. Used only for routing identifiers.
fn uuid_v5(namespace: [u8; 16], name: &str) -> String {
    let mut bytes = namespace.to_vec();
    bytes.extend_from_slice(name.as_bytes());
    let bits = (bytes.len() as u64).wrapping_mul(8);
    bytes.push(0x80);
    bytes.resize((bytes.len() + 8).next_multiple_of(64) - 8, 0);
    bytes.extend_from_slice(&bits.to_be_bytes());

    let mut state = [
        0x67452301_u32,
        0xefcdab89,
        0x98badcfe,
        0x10325476,
        0xc3d2e1f0,
    ];
    for block in bytes.as_chunks::<64>().0 {
        let mut words = [0_u32; 80];
        for (word, chunk) in words.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*chunk);
        }
        for i in 16..80 {
            words[i] = (words[i - 3] ^ words[i - 8] ^ words[i - 14] ^ words[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = state;
        for (i, word) in words.into_iter().enumerate() {
            let (f, k) = match i {
                0..20 => ((b & c) | (!b & d), 0x5a827999),
                20..40 => (b ^ c ^ d, 0x6ed9eba1),
                40..60 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6),
            };
            let next = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            (a, b, c, d, e) = (next, a, b.rotate_left(30), c, d);
        }
        for (sum, word) in state.iter_mut().zip([a, b, c, d, e]) {
            *sum = sum.wrapping_add(word);
        }
    }
    let [a, b, c, d, _] = state;
    let version = (b & 0x0fff) | 0x5000;
    let variant = ((c >> 16) & 0x3fff) | 0x8000;
    format!(
        "{a:08x}-{:04x}-{version:04x}-{variant:04x}-{:04x}{d:08x}",
        b >> 16,
        c & 0xffff
    )
}

#[cfg(test)]
mod tests;
