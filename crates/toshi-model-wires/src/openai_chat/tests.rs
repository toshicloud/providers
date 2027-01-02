use serde_json::{Value, json};

use crate::test_support::{body_of, event_json, event_name, failure, header_pairs, request, sse};
use crate::types;

use super::*;

/// A model id may hold `/` of its own: the id is what follows the first one.
#[test]
fn a_model_id_is_everything_after_the_first_slash() {
    assert_eq!(model_id("a/b/c"), "b/c");
    assert_eq!(model_id("a@w/b/c#v"), "b/c");
}

const REALM: &str = "openai-chat@https://api.deepseek.com";

fn decoder() -> Decoder {
    Decoder::new(REALM)
}

/// The cap the stream-cap tests hold their decoder to, in place of [`MAX_STREAM_BYTES`], so each reaches it in
/// about 4 KiB rather than 16 MiB. It leaves the same bytes past its last whole call entry as
/// [`MAX_STREAM_BYTES`] does, so each case falls at the cap as it would at 16 MiB.
const CAP: usize =
    (4 << 10) / CALL_ENTRY_BYTES * CALL_ENTRY_BYTES + MAX_STREAM_BYTES % CALL_ENTRY_BYTES;

/// A decoder that holds at most [`CAP`] bytes.
fn capped() -> Decoder {
    Decoder::with_max(REALM, CAP)
}

/// The cap is 16 MiB, fixed, and the decoder the wire opens holds that much, whatever cap a test gives
/// its own. A stream past it is failed naming it.
#[test]
fn a_decoder_holds_at_most_16_mib() {
    assert_eq!(MAX_STREAM_BYTES, 16 << 20);
    assert_eq!(CAP % CALL_ENTRY_BYTES, MAX_STREAM_BYTES % CALL_ENTRY_BYTES);
    assert_eq!(decoder().max, MAX_STREAM_BYTES);
    let mut small = capped();
    let over = small.push(&[b"data: ".to_vec(), vec![b'x'; CAP]].concat());
    assert_eq!(
        failure(&over).message,
        format!("the stream holds more than {CAP} bytes, the most one stream may")
    );
}

fn finished() -> Vec<u8> {
    b"data: [DONE]\n\n".to_vec()
}

/// The text of a one-event chunk from [`sse`]: what its `data:` line holds while it is read.
fn text_of(event: &[u8]) -> usize {
    event.len() - "data: \n\n".len()
}

fn usage_json() -> Value {
    json!({
        "prompt_tokens": 762,
        "completion_tokens": 110,
        "prompt_tokens_details": {"cached_tokens": 512},
    })
}

#[test]
fn the_cassette_request_encodes_the_openai_chat_body_and_headers() {
    const CASSETTE: &str = include_str!("../../tests/data/run-touch-marker.ndjson");
    let first: Value = serde_json::from_str(CASSETTE.lines().next().expect("a cassette line"))
        .expect("a cassette object");
    let request: types::ModelRequest =
        serde_json::from_value(first["request"].clone()).expect("the recorded request");
    let encoded = encode(&request, "https://api.deepseek.com/v1");
    let http = encoded.request.as_ref().expect("the encoded request");
    assert_eq!(http.method, "POST");
    assert_eq!(http.url, "https://api.deepseek.com/v1/chat/completions");
    assert!(
        http.headers
            .iter()
            .any(|header| header.name == "content-type" && header.value == "application/json")
    );
    let body = body_of(&encoded);
    assert_eq!(body["model"].as_str(), Some("deepseek-flash"));
    assert_eq!(body["messages"][0]["role"].as_str(), Some("user"));
    assert_eq!(
        body["messages"][0]["content"].as_str(),
        Some("Run touch marker.txt")
    );
    assert_eq!(body["tools"][0]["function"]["name"].as_str(), Some("exec"));
    assert_eq!(
        body["tools"][0]["function"]["parameters"]["properties"]["command"]["type"].as_str(),
        Some("string")
    );
    assert_eq!(body["stream"].as_bool(), Some(true));
    assert_eq!(
        body["stream_options"]["include_usage"].as_bool(),
        Some(true)
    );

    let second: Value = serde_json::from_str(CASSETTE.lines().nth(1).expect("the title line"))
        .expect("a cassette object");
    let title: types::ModelRequest =
        serde_json::from_value(second["request"].clone()).expect("the title request");
    let body = body_of(&encode(&title, "https://api.deepseek.com/v1"));
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
}

#[test]
fn stable_blocks_are_the_system_message_and_volatile_blocks_follow_the_conversation() {
    let request = request(json!({
        "modelRef": "acme/m",
        "blocks": [
            {"id": "base", "order": 0, "content": "system one"},
            {"id": "sys", "order": 1, "content": "system two"},
            {"id": "note", "order": 9, "cache": "CACHE_CLASS_VOLATILE", "content": "note"},
        ],
        "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
    }));
    let body = body_of(&encode(&request, "http://127.0.0.1:9/v1"));
    let messages = body["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["role"].as_str(), Some("system"));
    assert_eq!(
        messages[0]["content"].as_str(),
        Some("system one\n\nsystem two")
    );
    assert_eq!(messages[1]["content"].as_str(), Some("hi"));
    assert_eq!(messages[2]["role"].as_str(), Some("user"));
    assert_eq!(messages[2]["content"].as_str(), Some("note"));
}

#[test]
fn the_origin_is_scheme_host_and_a_non_default_port() {
    let at = "@"; // built, not written, so a secret scan doesn't read the userinfo as an address
    let user = format!("https://user:secret{at}api.deepseek.com/v1");
    let many = format!("https://a:b{at}c{at}api.deepseek.com");
    for (base_url, origin) in [
        ("https://api.deepseek.com/v1", "https://api.deepseek.com"),
        (
            "HTTPS://API.DeepSeek.com:443/v1/?x=1#f",
            "https://api.deepseek.com",
        ),
        (user.as_str(), "https://api.deepseek.com"),
        (many.as_str(), "https://api.deepseek.com"),
        ("http://127.0.0.1:9/v1", "http://127.0.0.1:9"),
        ("http://127.0.0.1:80", "http://127.0.0.1"),
        ("https://host:8443", "https://host:8443"),
        ("https://host?q=1", "https://host"),
        ("https://[::1]:8080/v1", "https://[::1]:8080"),
        ("https://[::1]/v1", "https://[::1]"),
        ("  https://host/  ", "https://host"),
        ("https://host#x", "https://host"),
        ("https://host:8443#x:99", "https://host:8443"),
    ] {
        assert_eq!(
            super::origin(base_url).as_deref(),
            Some(origin),
            "{base_url}"
        );
    }
}

#[test]
fn an_address_with_no_http_origin_has_none_and_does_not_encode() {
    for base_url in [
        "api.deepseek.com",
        "ftp://host",
        "https://",
        "https:///v1",
        "https://host:port",
        "https://host:0",
        "https://host:99999",
        "https://[::1",
        "https://[]",
        "https://[]:80",
        "https://host:+443",
        "https://host:44 3",
        "https://[::1]junk",
        "https://ho st",
        "https://ho\tst/x",
    ] {
        assert_eq!(super::origin(base_url), None, "{base_url}");
        let encoded = encode(&request(json!({"modelRef": "acme/m"})), base_url);
        assert!(
            encoded.error.as_ref().is_some() && encoded.request.as_ref().is_none(),
            "{base_url}"
        );
    }
}

#[test]
fn the_realm_of_each_probe_address_is_the_origin_a_whatwg_parser_reaches_or_none() {
    // The `url` crate's origin of each address was compared with
    // this by hand: every `Some` below is that origin, except the two noted, and every `None` is an address this
    // refuses where the parser reads one, so no realm ever names a host the request doesn't reach.
    let at = "@"; // built, not written, so a secret scan doesn't read the userinfo as an address
    let table: [(String, Option<&str>); 29] = [
        (
            "https://api.deepseek.com".into(),
            Some("https://api.deepseek.com"),
        ),
        (
            "https://API.DeepSeek.com:443/v1?x#y".into(),
            Some("https://api.deepseek.com"),
        ),
        (
            "http://api.deepseek.com:80".into(),
            Some("http://api.deepseek.com"),
        ),
        (
            "https://api.deepseek.com:8443".into(),
            Some("https://api.deepseek.com:8443"),
        ),
        (
            format!("https://user:hunter2{at}api.deepseek.com/v1"),
            Some("https://api.deepseek.com"),
        ),
        (
            format!("https://evil.example\\{at}api.deepseek.com/v1"),
            None,
        ),
        ("https://evil.example\\api.deepseek.com".into(), None),
        (
            "https://api.deepseek.com:0443".into(),
            Some("https://api.deepseek.com"),
        ),
        (
            "https://api.deepseek.com:".into(),
            Some("https://api.deepseek.com"),
        ),
        ("https://[::1]:8080/v1".into(), Some("https://[::1]:8080")),
        // the parser reads %2E as a dot; this keeps it, so the realm is another one and matches no real host's
        (
            "https://api%2Edeepseek.com".into(),
            Some("https://api%2edeepseek.com"),
        ),
        (
            "HTTPS://api.deepseek.com".into(),
            Some("https://api.deepseek.com"),
        ),
        (
            "https://api.deepseek.com.".into(),
            Some("https://api.deepseek.com."),
        ),
        (
            format!("https://a{at}b{at}api.deepseek.com"),
            Some("https://api.deepseek.com"),
        ),
        (
            format!("https://api.deepseek.com:443{at}evil.example"),
            Some("https://evil.example"),
        ),
        (
            " https://api.deepseek.com ".into(),
            Some("https://api.deepseek.com"),
        ),
        ("https://api.deep\tseek.com".into(), None),
        ("https:/api.deepseek.com".into(), None),
        ("https:\\\\evil.example/x".into(), None),
        (
            format!("https://alice:12345/{at}api.deepseek.com"),
            Some("https://alice:12345"),
        ),
        ("ftp://api.deepseek.com".into(), None),
        // the parser reads 0x7f.1 as 127.0.0.1; this keeps it, so the realm is another one
        ("https://0x7f.1".into(), Some("https://0x7f.1")),
        ("https://127.0.0.1:0".into(), None),
        // a backslash in the userinfo, the host, or right after the scheme ends the authority for a parser
        (
            format!("https://user\\name:pw{at}api.deepseek.com/v1"),
            None,
        ),
        ("https://\\evil.example/x".into(), None),
        ("https://api.deepseek.com\\".into(), None),
        // after the first / ? or # a backslash is path, as the parser reads it
        (
            "https://api.deepseek.com/v1\\x".into(),
            Some("https://api.deepseek.com"),
        ),
        (
            "https://api.deepseek.com?q=a\\b".into(),
            Some("https://api.deepseek.com"),
        ),
        (
            "https://api.deepseek.com#a\\b".into(),
            Some("https://api.deepseek.com"),
        ),
    ];
    for (base_url, origin) in &table {
        assert_eq!(super::origin(base_url).as_deref(), *origin, "{base_url}");
        assert_eq!(realm(base_url).is_some(), origin.is_some(), "{base_url}");
        let encoded = encode(&request(json!({"modelRef": "acme/m"})), base_url);
        assert_eq!(
            encoded.error.as_ref().is_none(),
            origin.is_some(),
            "{base_url}"
        );
    }
}

#[test]
fn a_secret_in_the_address_never_reaches_the_realm() {
    let realm = realm(&format!("https://user:hunter2{}api.deepseek.com/v1", "@")).unwrap();
    assert_eq!(realm, "openai-chat@https://api.deepseek.com");
    assert!(!realm.contains("hunter2") && !realm.contains("user"));
}

#[test]
fn another_scheme_or_port_is_another_realm() {
    let base = realm("https://api.deepseek.com").unwrap();
    assert_eq!(
        realm("https://API.deepseek.com:443/other?x#y").unwrap(),
        base
    );
    assert_ne!(realm("http://api.deepseek.com").unwrap(), base);
    assert_ne!(realm("https://api.deepseek.com:8443").unwrap(), base);
}

#[test]
fn reasoning_is_replayed_only_to_its_own_realm() {
    let request = request(json!({
        "modelRef": "acme/m",
        "steps": [{
            "kind": "STEP_KIND_AGENT",
            "parts": [
                {"reasoning": {"text": "why", "realm": REALM}},
                {"reasoning": {"text": "other", "realm": "anthropic-messages@https://api.anthropic.com"}},
                {"text": "answer"},
            ],
            "toolCalls": [{"id": "c", "name": "exec", "arguments": "{\"command\":\"ls\"}"}],
        }],
    }));
    let body = body_of(&encode(&request, "https://api.deepseek.com/v1"));
    let message = &body["messages"][0];
    assert_eq!(message["role"].as_str(), Some("assistant"));
    assert_eq!(message["reasoning_content"].as_str(), Some("why"));
    assert_eq!(message["content"].as_str(), Some("answer"));
    let arguments = message["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("the arguments string");
    let arguments: Value = serde_json::from_str(arguments).expect("JSON arguments");
    assert_eq!(arguments["command"].as_str(), Some("ls"));
}

/// `RetainWithinTurnTools` keeps the active turn's reasoning on its tool-call message even when
/// turn-local notes (such as the date) follow the conversation as a trailing user message: the notes
/// are no user turn, so a mid-turn tool pass keeps its `reasoning_content` and the provider's KV cache.
#[test]
fn retain_within_turn_tools_keeps_mid_turn_reasoning_when_notes_follow() {
    let request = request(json!({
        "modelRef": "deepseek/deepseek-chat",
        "settings": {"reasoning_policy": "retain_within_turn_tools"},
        "blocks": [
            {"id": "sys", "order": 0, "content": "system"},
            {"id": "date", "order": 9, "cache": "CACHE_CLASS_VOLATILE", "content": "Date: 2026-12-08"},
        ],
        "tools": [{"name": "exec", "inputSchema": r#"{"type":"object","properties":{}}"#}],
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "old question"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [
                {"reasoning": {"text": "old why", "realm": REALM}},
                {"text": "old answer"},
            ]},
            {"kind": "STEP_KIND_USER", "parts": [{"text": "list files"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [{"reasoning": {"text": "active why", "realm": REALM}}],
                "toolCalls": [{"id": "c1", "name": "exec", "arguments": "{\"command\":\"ls\"}"}],
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "a.txt"}]},
        ],
    }));
    let body = body_of(&encode(&request, "https://api.deepseek.com/v1"));
    let messages = body["messages"].as_array().expect("messages");
    let last = messages.last().expect("a last message");
    assert_eq!(last["role"].as_str(), Some("user"));
    assert_eq!(
        last["content"].as_str(),
        Some("Date: 2026-12-08"),
        "the notes come last"
    );
    let active = messages
        .iter()
        .find(|m| m.get("tool_calls").is_some())
        .expect("the active tool-call message");
    assert_eq!(
        active["reasoning_content"].as_str(),
        Some("active why"),
        "the mid-turn tool-call message keeps its reasoning: {body}"
    );
    let old = messages
        .iter()
        .find(|m| m["content"].as_str() == Some("old answer"))
        .expect("the earlier turn's answer");
    assert!(
        old.get("reasoning_content").is_none(),
        "an earlier turn's reasoning is stripped"
    );
}

#[test]
fn reasoning_stored_with_the_old_host_only_realm_is_dropped_as_another_realm() {
    // Before the realm was the endpoint's origin it was the wire and the host: "openai-chat@api.deepseek.com".
    // Such a part is never matched, so it is not replayed, like a part another provider tagged.
    let request = request(json!({
        "modelRef": "acme/m",
        "steps": [{
            "kind": "STEP_KIND_AGENT",
            "parts": [
                {"reasoning": {"text": "old", "realm": "openai-chat@api.deepseek.com"}},
                {"reasoning": {"text": "new", "realm": REALM}},
                {"text": "answer"},
            ],
        }],
    }));
    let body = body_of(&encode(&request, "https://api.deepseek.com/v1"));
    assert_eq!(
        body["messages"][0]["reasoning_content"].as_str(),
        Some("new")
    );
}

#[test]
fn a_split_tool_call_ends_as_one_complete_call_with_usage_and_done() {
    let mut decoder = decoder();
    let mut events = decoder
        .push(&sse(json!({"choices": [{"index": 0, "delta": {"reasoning_content": "Simple.", "content": ""}, "finish_reason": null}]})))
        .events;
    events.extend(
        decoder
            .push(&sse(json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_0", "function": {"name": "exec", "arguments": ""}}]}, "finish_reason": null}]})))
            .events,
    );
    events.extend(
        decoder
            .push(&sse(json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"command\""}}]}, "finish_reason": null}]})))
            .events,
    );
    events.extend(
        decoder
            .push(&sse(json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": \"ls\"}"}}]}, "finish_reason": null}]})))
            .events,
    );
    events.extend(
        decoder
            .push(&sse(json!({"choices": [{"index": 0, "delta": {"content": "", "reasoning_content": null}, "finish_reason": "tool_calls"}], "usage": usage_json()})))
            .events,
    );
    events.extend(decoder.push(&finished()).events);

    let names: Vec<String> = events.iter().map(event_name).collect();
    assert_eq!(
        names,
        [
            "thinkingDelta",
            "toolCallDelta",
            "toolCallDelta",
            "toolCallDelta",
            "reasoning",
            "toolCall",
            "usage",
            "done"
        ]
    );
    let delta = event_json(&events[1]);
    assert_eq!(delta["toolCallDelta"]["name"].as_str(), Some("exec"));
    let delta = event_json(&events[2]);
    assert_eq!(delta["toolCallDelta"]["name"].as_str().unwrap_or(""), "");
    let reasoning = event_json(&events[4]);
    assert_eq!(reasoning["reasoning"]["realm"].as_str(), Some(REALM));
    assert_eq!(reasoning["reasoning"]["text"].as_str(), Some("Simple."));
    let call = event_json(&events[5]);
    assert_eq!(call["toolCall"]["id"].as_str(), Some("call_0"));
    assert_eq!(
        call["toolCall"]["arguments"].as_str(),
        Some("{\"command\":\"ls\"}")
    );
    let usage = event_json(&events[6]);
    assert_eq!(usage["usage"]["cachedTokens"].as_str(), Some("512"));
    let done = event_json(&events[7]);
    assert_eq!(
        done["done"]["stopReason"].as_str(),
        Some("STOP_REASON_END_TURN")
    );
}

/// Decode one reasoning delta then the end of the stream; return the thinking text and the final reasoning text.
fn decode_reasoning(mut decoder: Decoder, delta: Value) -> (String, String) {
    let mut events = decoder
        .push(&sse(
            json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}]}),
        ))
        .events;
    events.extend(
        decoder
            .push(&sse(
                json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            ))
            .events,
    );
    events.extend(decoder.push(&finished()).events);
    let thinking = events
        .iter()
        .find(|e| event_name(e) == "thinkingDelta")
        .map(|e| {
            event_json(e)["thinkingDelta"]
                .as_str()
                .unwrap_or("")
                .to_string()
        })
        .unwrap_or_default();
    let part = events
        .iter()
        .find(|e| event_name(e) == "reasoning")
        .map(|e| {
            event_json(e)["reasoning"]["text"]
                .as_str()
                .unwrap_or("")
                .to_string()
        })
        .unwrap_or_default();
    (thinking, part)
}

fn ollama_decoder() -> Decoder {
    let flavor = Flavor {
        wire: "ollama",
        reasoning: "reasoning",
        tool_call_deltas: false,
    };
    Decoder::with_flavor("ollama@http://localhost:11434", flavor, MAX_STREAM_BYTES)
}

#[test]
fn chat_decodes_reasoning_and_reasoning_text_past_an_empty_reasoning_content() {
    for delta in [
        json!({"reasoning": "why"}),
        json!({"reasoning_content": "", "reasoning": "why"}),
        json!({"reasoning_content": null, "reasoning_text": "why"}),
        json!({"reasoning_text": "why"}),
    ] {
        assert_eq!(
            decode_reasoning(decoder(), delta.clone()),
            ("why".to_string(), "why".to_string()),
            "{delta}"
        );
    }
}

#[test]
fn ollama_decodes_reasoning_and_reasoning_content() {
    for delta in [
        json!({"reasoning": "why"}),
        json!({"reasoning_content": "why"}),
    ] {
        assert_eq!(
            decode_reasoning(ollama_decoder(), delta.clone()),
            ("why".to_string(), "why".to_string()),
            "{delta}"
        );
    }
}

#[test]
fn usage_after_the_finish_chunk_still_counts() {
    let mut decoder = decoder();
    let _ = decoder.push(&sse(
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    ));
    let _ = decoder.push(&sse(json!({"choices": [], "usage": usage_json()})));
    let events = decoder.push(&finished()).events;
    let names: Vec<String> = events.iter().map(event_name).collect();
    assert_eq!(names, ["usage", "done"]);
}

#[test]
fn a_finish_that_is_not_an_answer_is_a_failure() {
    for (finish, class) in [
        ("content_filter", "terminal"),
        ("insufficient_system_resource", "retryable"),
        ("aborted", "retryable"),
    ] {
        let mut decoder = decoder();
        let _ = decoder.push(&sse(
            json!({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}),
        ));
        let response = decoder.push(&finished());
        assert_eq!(failure(&response).failure_class, class);
    }
    let mut decoder = decoder();
    let _ = decoder.push(&sse(
        json!({"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": null}]}),
    ));
    let response = decoder.push(&finished());
    assert_eq!(failure(&response).failure_class, "retryable");
}

#[test]
fn arguments_that_are_not_json_are_a_malformed_response() {
    let mut decoder = decoder();
    let _ = decoder.push(&sse(json!({"choices": [{
        "index": 0,
        "delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "exec", "arguments": "{oops"}}]},
        "finish_reason": null
    }]})));
    let _ = decoder.push(&sse(
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
    ));
    let response = decoder.push(&finished());
    assert_eq!(failure(&response).failure_class, "retryable");
    assert_eq!(failure(&response).kind, types::ErrorKind::MalformedResponse);
}

#[test]
fn a_call_cut_off_at_the_output_limit_is_no_call_and_the_pass_ends_max_tokens() {
    let mut decoder = decoder();
    let mut events = decoder
        .push(&sse(json!({"choices": [{
            "index": 0,
            "delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "exec", "arguments": "{\"command\": \"ls"}}]},
            "finish_reason": null
        }]})))
        .events;
    events.extend(
        decoder
            .push(&sse(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "usage": usage_json()})))
            .events,
    );
    events.extend(decoder.push(&finished()).events);
    let names: Vec<String> = events.iter().map(event_name).collect();
    assert_eq!(names, ["toolCallDelta", "usage", "done"]);
    let done = event_json(&events[2]);
    assert_eq!(
        done["done"]["stopReason"].as_str(),
        Some("STOP_REASON_MAX_TOKENS")
    );
}

#[test]
fn an_error_inside_a_200_stream_is_classified() {
    let mut decoder = decoder();
    let response = decoder.push(&sse(json!({"error": {"message": "server busy"}})));
    assert_eq!(failure(&response).failure_class, "retryable");
    assert_eq!(failure(&response).kind, types::ErrorKind::ServerError);
}

#[test]
fn classify_gives_the_class_of_11_7_5() {
    let cases = [
        (401, "auth", types::ErrorKind::Unauthenticated),
        (403, "auth", types::ErrorKind::Unauthenticated),
        (402, "quota", types::ErrorKind::QuotaExhausted),
        (429, "rate_limited", types::ErrorKind::RateLimited),
        (503, "overloaded", types::ErrorKind::ServerError),
        (529, "overloaded", types::ErrorKind::ServerError),
        (413, "terminal", types::ErrorKind::PayloadTooLarge),
        (422, "terminal", types::ErrorKind::ClientError),
        (500, "retryable", types::ErrorKind::ServerError),
    ];
    for (status, class, kind) in cases {
        let failure = classify(status, &[], b"{\"error\":{\"message\":\"no\"}}");
        assert_eq!(failure.class, class);
        assert_eq!(failure.kind, kind);
    }
    let failure = classify(
        400,
        &[],
        b"{\"error\":{\"message\":\"maximum context length\"}}",
    );
    assert_eq!(failure.class, "overflow");
    assert_eq!(failure.kind, types::ErrorKind::ContextTooLong);
}

#[test]
fn retry_after_comes_from_the_header() {
    let headers = vec![types::Header {
        name: "Retry-After".to_string(),
        value: "2".to_string(),
    }];
    let failure = classify(429, &headers, b"{}");
    assert_eq!(failure.retry_after_ms, 2000);
}

#[test]
fn a_retry_after_that_cannot_be_a_wait_reads_as_none() {
    for value in [
        "inf",
        "-inf",
        "NaN",
        "-5",
        "-0.5",
        "",
        "  ",
        "Wed, 21 Oct 2015 07:28:00 GMT",
        "soon",
    ] {
        let headers = vec![types::Header {
            name: "Retry-After".to_string(),
            value: value.to_string(),
        }];
        assert_eq!(
            classify(429, &headers, b"{}").retry_after_ms,
            0,
            "{value:?}"
        );
    }
    let ms = vec![types::Header {
        name: "retry-after-ms".to_string(),
        value: "-7".to_string(),
    }];
    assert_eq!(classify(429, &ms, b"{}").retry_after_ms, 0);
    let padded = vec![types::Header {
        name: "Retry-After".to_string(),
        value: " 3 ".to_string(),
    }];
    assert_eq!(classify(429, &padded, b"{}").retry_after_ms, 3000);
}

// With serde_json's `raw_value` feature on, a `Value` reads an object keyed `$serde_json::private::RawValue` as
// the JSON text its value holds, so this payload would be the error event it wraps. It stays an object with
// one key, which the decoder has no use for.
#[test]
fn an_sse_payload_keyed_as_serde_jsons_raw_value_is_not_the_event_it_wraps() {
    let wrapped = json!({"error": {"message": "boom"}}).to_string();
    let mut decoder = decoder();
    let _ = decoder.push(&sse(json!({"$serde_json::private::RawValue": wrapped})));
    let _ = decoder.push(&finished());
    assert!(decoder.finish().error.as_ref().is_none());
    let key: Value =
        serde_json::from_str(r#"{"$serde_json::private::RawValue":"1"}"#).expect("an object");
    assert_eq!(
        key.as_object()
            .map(|o| o.keys().cloned().collect::<Vec<_>>()),
        Some(vec!["$serde_json::private::RawValue".to_string()])
    );
}

#[test]
fn a_stream_without_done_is_a_dropped_stream() {
    let mut decoder = decoder();
    let _ = decoder.push(&sse(
        json!({"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": null}]}),
    ));
    let response = decoder.finish();
    assert_eq!(failure(&response).failure_class, "retryable");
    assert_eq!(failure(&response).kind, types::ErrorKind::Disconnected);
}

#[test]
fn the_sse_buffer_holds_across_arbitrary_chunk_boundaries() {
    let mut stream = sse(
        json!({"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}),
    );
    stream.extend(finished());
    let mut decoder = decoder();
    let mut events = Vec::new();
    for byte in stream {
        events.extend(decoder.push(&[byte]).events);
    }
    let names: Vec<String> = events.iter().map(event_name).collect();
    assert_eq!(names, ["textDelta", "done"]);
}

/// A failed or finished stream decodes nothing more, so its decoder keeps none of what it gathered: the rest of
/// the chunk, an unfinished event, the reasoning and the tool calls.
#[test]
fn a_failed_or_finished_decoder_holds_no_bytes() {
    let started = || {
        let mut decoder = decoder();
        let mut stream = sse(
            json!({"choices": [{"index": 0, "delta": {"reasoning_content": "why"}, "finish_reason": null}]}),
        );
        let call =
            json!({"index": 0, "id": "c1", "function": {"name": "f", "arguments": "{\"a\":1}"}});
        stream.extend(sse(json!({"choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": null}]})));
        let _ = decoder.push(&stream);
        decoder
    };
    let held = |decoder: &Decoder| {
        (
            decoder.sse.held(),
            decoder.thought.len(),
            decoder.calls.len(),
        )
    };
    assert_ne!(
        held(&started()),
        (0, 0, 0),
        "an open stream holds its reasoning and its call"
    );
    let mut failed = started();
    let response = failed.push(b"data: not json\n\ndata: {\"choices\": [");
    assert!(response.error.as_ref().is_some());
    assert_eq!(held(&failed), (0, 0, 0), "a failed decoder");
    let mut done = started();
    let mut end =
        sse(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}));
    end.extend(b"data: [DONE]\n\ndata: {\"choices\": [");
    let response = done.push(&end);
    assert!(
        done.done && response.error.as_ref().is_none(),
        "{response:?}"
    );
    assert_eq!(held(&done), (0, 0, 0), "a finished decoder");
}

#[test]
fn many_lines_in_one_chunk_decode_as_they_do_byte_by_byte() {
    let mut stream = Vec::new();
    for i in 0..50 {
        stream.extend(sse(json!({"choices": [{"index": 0, "delta": {"content": format!("w{i} ")}, "finish_reason": null}]})));
    }
    // A CRLF line, a comment and a blank line, then a final line cut across the next chunk.
    stream.extend(b": keep-alive\r\n\r\n");
    let last = sse(
        json!({"choices": [{"index": 0, "delta": {"content": "end"}, "finish_reason": "stop"}]}),
    );
    let (head, tail) = last.split_at(10);
    stream.extend(head);
    let mut whole = decoder();
    let mut at_once = whole.push(&stream).events;
    at_once.extend(whole.push(tail).events);
    at_once.extend(whole.push(&finished()).events);
    let mut single = decoder();
    let mut by_byte = Vec::new();
    for byte in stream.iter().chain(tail).copied().chain(finished()) {
        by_byte.extend(single.push(&[byte]).events);
    }
    assert_eq!(
        at_once.iter().map(event_json).collect::<Vec<_>>(),
        by_byte.iter().map(event_json).collect::<Vec<_>>()
    );
    let names: Vec<String> = at_once.iter().map(event_name).collect();
    assert_eq!(names.len(), 52, "{names:?}");
    assert_eq!(
        names[50..],
        ["textDelta", "done"],
        "the cut line, then done: {names:?}"
    );
}

/// What one open stream holds is counted whole, each part it keeps for the stream's life: an unfinished line,
/// the joined `data:` lines of an unfinished event, the reasoning and a tool call's arguments. An event's own
/// text counts while it is read, so a case filled by events stops short of the cap by what the next event's text
/// brings. Filled so, it still decodes; one byte past the cap fails `MALFORMED_RESPONSE`, `retryable`, and the
/// decoder frees what it held.
#[test]
fn a_stream_that_holds_past_its_most_bytes_fails() {
    let reasoning = |text: &str| {
        sse(
            json!({"choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}]}),
        )
    };
    let call = |args: &str| {
        let call = json!({"index": 0, "id": "c1", "function": {"name": "f", "arguments": args}});
        sse(
            json!({"choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": null}]}),
        )
    };
    // Each case: the chunks that fill the stream, what it then holds, and the chunk that brings it one byte past
    // the cap: the unread byte, the `\n` that joins a data line, or the next event's text.
    let line = |n: usize| [b"data: ".to_vec(), vec![b'x'; n - 6]].concat();
    let joined = |n: usize| [b"data: ".to_vec(), vec![b'x'; n], b"\n".to_vec()].concat();
    let reasoning_text = text_of(&reasoning("r"));
    let call_text = text_of(&call("a"));
    let cases: [(&str, Vec<u8>, usize, Vec<u8>); 4] = [
        ("an unfinished line", line(CAP), CAP, b"x".to_vec()),
        (
            "an unfinished event's data lines",
            joined(CAP),
            CAP,
            b"data: \n".to_vec(),
        ),
        (
            "the reasoning",
            reasoning(&"r".repeat(CAP + 1 - reasoning_text)),
            CAP + 1 - reasoning_text,
            reasoning("r"),
        ),
        (
            "a tool call's arguments",
            call(&"a".repeat(CAP + 1 - call_text - CALL_ENTRY_BYTES - 3)),
            CAP + 1 - call_text,
            call("a"),
        ),
    ];
    for (what, filled, holds, past) in cases {
        let mut decoder = capped();
        let at = decoder.push(&filled);
        assert!(at.error.as_ref().is_none(), "{what}: filled, it decodes");
        assert_eq!(decoder.held(), holds, "{what}");
        let over = decoder.push(&past);
        assert_eq!(
            failure(&over).kind,
            types::ErrorKind::MalformedResponse,
            "{what}"
        );
        assert_eq!(failure(&over).failure_class, "retryable", "{what}");
        assert_eq!(
            decoder.held(),
            0,
            "{what}: the failed decoder frees what it held"
        );
    }
}

/// Each tool call the stream opens costs its entry, text or none, and the finish reason it keeps counts too:
/// calls of nothing but an index, or a long finish reason, fill the stream to its cap as text does. At the cap it
/// still decodes; past it the stream fails `MALFORMED_RESPONSE`, `retryable`, and frees what it held.
#[test]
fn a_stream_counts_its_call_entries_and_its_finish_reason() {
    let calls = |from: usize, to: usize| {
        let calls: Vec<Value> = (from..to).map(|index| json!({"index": index})).collect();
        sse(
            json!({"choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": null}]}),
        )
    };
    let most = CAP / CALL_ENTRY_BYTES;
    let mut entries = capped();
    assert!(
        entries.push(&calls(0, most)).error.as_ref().is_none(),
        "at the cap it decodes"
    );
    assert_eq!(entries.held(), most * CALL_ENTRY_BYTES);
    let over = entries.push(&calls(most, most + 1));
    assert_eq!(
        failure(&over).kind,
        types::ErrorKind::MalformedResponse,
        "one more call"
    );
    assert_eq!(failure(&over).failure_class, "retryable");
    assert_eq!(entries.held(), 0, "the failed decoder frees what it held");

    let finish = |reason: &str| {
        sse(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}))
    };
    let reasoning = |text: &str| {
        sse(
            json!({"choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}]}),
        )
    };
    // The finish reason fills the stream short of the cap by the next reasoning event's text, which is read
    // whole at the cap; the one after it goes a byte past.
    let reasoning_text = text_of(&reasoning("r"));
    let mut finished = capped();
    assert!(
        finished
            .push(&finish(&"f".repeat(CAP - reasoning_text)))
            .error
            .as_ref()
            .is_none()
    );
    assert!(
        finished.push(&reasoning("r")).error.as_ref().is_none(),
        "at the cap it decodes"
    );
    assert_eq!(finished.held(), CAP + 1 - reasoning_text);
    let over = finished.push(&reasoning("r"));
    assert_eq!(
        failure(&over).kind,
        types::ErrorKind::MalformedResponse,
        "the finish reason counts"
    );
    assert_eq!(finished.held(), 0);
}

/// The cap holds at each event, not only at the chunk's end: a chunk whose events fill the stream past it and then
/// end it with `[DONE]` fails `MALFORMED_RESPONSE`, `retryable`, rather than handing the oversized reasoning or tool
/// calls on as final events. The same chunk filled to exactly the cap still decodes to its `done`.
#[test]
fn a_stream_past_its_most_bytes_fails_though_done_ends_its_chunk() {
    let reasoning = |text: &str| {
        sse(
            json!({"choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}]}),
        )
    };
    let calls = |from: usize, to: usize| {
        let calls: Vec<Value> = (from..to).map(|index| json!({"index": index})).collect();
        sse(
            json!({"choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": null}]}),
        )
    };
    let finish = |reason: &str| {
        sse(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}))
    };
    let most = CAP / CALL_ENTRY_BYTES;
    // Each case: one chunk at exactly the cap, then one a byte or a call past it; each ends with its finish
    // reason and `[DONE]`, whose bytes count too. The reasoning event's own text counts while it is read.
    let at_cap = CAP - text_of(&reasoning(""));
    let cases: [(&str, Vec<u8>, Vec<u8>); 2] = [
        (
            "the reasoning",
            [reasoning(&"r".repeat(at_cap)), finish("stop"), finished()].concat(),
            [
                reasoning(&"r".repeat(at_cap + 1)),
                finish("stop"),
                finished(),
            ]
            .concat(),
        ),
        (
            "the tool calls",
            [calls(0, most), finish("stop"), finished()].concat(),
            [calls(0, most + 1), finish("stop"), finished()].concat(),
        ),
    ];
    for (what, at_cap, past) in cases {
        let decoded = capped().push(&at_cap);
        assert!(
            decoded.error.as_ref().is_none(),
            "{what}: at the cap it decodes"
        );
        assert_eq!(
            decoded.events.last().map(event_name).as_deref(),
            Some("done"),
            "{what}"
        );
        let mut decoder = capped();
        let over = decoder.push(&past);
        assert_eq!(
            failure(&over).kind,
            types::ErrorKind::MalformedResponse,
            "{what}"
        );
        assert_eq!(failure(&over).failure_class, "retryable", "{what}");
        assert!(over.events.is_empty(), "{what}: no final events");
        assert_eq!(
            decoder.held(),
            0,
            "{what}: the failed decoder frees what it held"
        );
    }
}

/// A tool call's id is held to [`MAX_TOOL_CALL_ID_BYTES`], since every delta hands it on: at the most, a chunk of
/// bare index deltas hands on one copy per delta; one byte past it, or an id of 64 KiB, fails the stream
/// `MALFORMED_RESPONSE`, `retryable`, and hands on nothing.
#[test]
fn a_tool_call_id_past_its_most_bytes_fails_malformed() {
    let deltas = 1000;
    let chunk = |id: &str| {
        let mut calls =
            vec![json!({"index": 0, "id": id, "function": {"name": "f", "arguments": ""}})];
        calls.extend((0..deltas).map(|_| json!({"index": 0})));
        sse(
            json!({"choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": null}]}),
        )
    };
    let handed_on = |response: &types::DecodeResponse| -> usize {
        response
            .events
            .iter()
            .filter_map(|event| match &event {
                types::ModelEvent::ToolCallDelta(delta) => Some(delta.tool_call_id.len()),
                _ => None,
            })
            .sum()
    };
    let mut at_most = decoder();
    let decoded = at_most.push(&chunk(&"i".repeat(MAX_TOOL_CALL_ID_BYTES)));
    assert!(decoded.error.as_ref().is_none(), "at the most it decodes");
    assert_eq!(
        handed_on(&decoded),
        (deltas + 1) * MAX_TOOL_CALL_ID_BYTES,
        "one copy per delta"
    );
    for (what, id) in [
        ("one byte past", MAX_TOOL_CALL_ID_BYTES + 1),
        ("64 KiB", 64 << 10),
    ] {
        let mut past = decoder();
        let over = past.push(&chunk(&"i".repeat(id)));
        assert_eq!(
            failure(&over).kind,
            types::ErrorKind::MalformedResponse,
            "{what}"
        );
        assert_eq!(failure(&over).failure_class, "retryable", "{what}");
        assert_eq!(handed_on(&over), 0, "{what}: nothing handed on");
        assert_eq!(
            past.held(),
            0,
            "{what}: the failed decoder frees what it held"
        );
    }
}

/// A tool call's id and name count once, however many of its deltas repeat them, as some OpenAI-compatible servers
/// do on every delta: a long call isn't failed early for the copies it was sent.
#[test]
fn a_tool_call_counts_its_id_and_name_once_however_often_they_repeat() {
    let delta = |args: &str| {
        let call =
            json!({"index": 0, "id": "call_1", "function": {"name": "lookup", "arguments": args}});
        sse(
            json!({"choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": null}]}),
        )
    };
    let mut decoder = decoder();
    for _ in 0..1000 {
        assert!(decoder.push(&delta("a")).error.as_ref().is_none());
    }
    assert_eq!(
        decoder.held(),
        CALL_ENTRY_BYTES + "call_1".len() + "lookup".len() + 1000
    );
}

/// What a chunk carries after `[DONE]` is never decoded and goes with the finished stream, however long: the
/// stream ends `done`, not failed for bytes it won't read.
#[test]
fn the_bytes_after_done_are_dropped_not_counted() {
    let finish = sse(json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}));
    let mut decoder = capped();
    let decoded = decoder.push(&[finish, finished(), vec![b'x'; CAP + 1]].concat());
    assert!(
        decoded.error.as_ref().is_none(),
        "the stream ended at [DONE]"
    );
    assert_eq!(
        decoded.events.last().map(event_name).as_deref(),
        Some("done")
    );
    assert_eq!(decoder.held(), 0, "the finished decoder frees the rest");
}

/// The HTTP stream's end decodes the unfinished line it left, and that line counts toward the cap as any other
/// does: an unfinished event whose few bytes open more tool calls than the cap holds fails `MALFORMED_RESPONSE`,
/// `retryable`, not `DISCONNECTED`. One that opens exactly the cap's worth ends as a dropped stream.
#[test]
fn a_stream_ending_past_its_most_bytes_fails_malformed() {
    let unfinished = |to: usize| {
        let calls: Vec<Value> = (0..to).map(|index| json!({"index": index})).collect();
        format!("data: {}", json!({"choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": null}]})).into_bytes()
    };
    let most = CAP / CALL_ENTRY_BYTES;
    let mut at_cap = capped();
    assert!(
        at_cap.push(&unfinished(most)).error.as_ref().is_none(),
        "the unfinished line is under the cap"
    );
    let dropped = at_cap.finish();
    assert_eq!(
        failure(&dropped).kind,
        types::ErrorKind::Disconnected,
        "at the cap"
    );

    let mut past = capped();
    assert!(
        past.push(&unfinished(most + 1)).error.as_ref().is_none(),
        "the unfinished line is under the cap"
    );
    let over = past.finish();
    assert_eq!(
        failure(&over).kind,
        types::ErrorKind::MalformedResponse,
        "one call past it"
    );
    assert_eq!(failure(&over).failure_class, "retryable");
}

/// The cases of `tests/data/tools-and-keys.json` that have `field`.
fn order_cases(field: &str) -> Vec<Value> {
    const ORDER: &str = include_str!("../../tests/data/tools-and-keys.json");
    let fixture: Value = serde_json::from_str(ORDER).expect("the order fixture");
    let cases = fixture["cases"].as_array().expect("the fixture's cases");
    cases
        .iter()
        .filter(|case| case.get(field).is_some())
        .cloned()
        .collect()
}

/// The body's text for the first tool's `parameters`, up to the brace that closes `function`.
fn parameters_of(encoded: &types::EncodeResponse) -> String {
    let http = encoded.request.as_ref().expect("the encoded request");
    let body = std::str::from_utf8(&http.body).expect("a UTF-8 body");
    let (_, rest) = body
        .split_once("\"parameters\":")
        .expect("the tool's parameters");
    let (parameters, _) = rest
        .split_once("},\"type\":\"function\"}")
        .expect("the tool's end");
    parameters.to_string()
}

/// The order fixture's two schema cases: the request carries `ToolDef`'s text token for
/// token, where a body built from a map would sort the first case's keys.
#[test]
fn a_schema_goes_into_the_request_token_for_token() {
    let cases = order_cases("declared");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let request = request(json!({
            "modelRef": "acme/m",
            "tools": [{"name": case["tool"], "inputSchema": case["expect"]["tool_def_schema"]}],
        }));
        let encoded = encode(&request, "https://api.deepseek.com/v1");
        assert_eq!(
            json!(parameters_of(&encoded)),
            case["expect"]["request_schema"],
            "{}",
            case["name"]
        );
        assert_eq!(
            body_of(&encoded)["tools"][0]["function"]["name"],
            case["tool"],
            "{}",
            case["name"]
        );
    }

    // A tool with no schema, or with a text that isn't a JSON object, takes no arguments.
    for tool in [
        json!({"name": "list"}),
        json!({"name": "list", "inputSchema": "[1, 2"}),
    ] {
        let encoded = encode(
            &request(json!({"modelRef": "acme/m", "tools": [tool]})),
            "https://api.deepseek.com/v1",
        );
        assert_eq!(
            parameters_of(&encoded),
            "{\"properties\":{},\"type\":\"object\"}"
        );
        assert_eq!(
            body_of(&encoded)["tools"][0]["function"]["parameters"]["type"].as_str(),
            Some("object")
        );
    }
}

/// The order fixture's four call cases: the complete call holds the model's
/// text as JSON text, in its key order and with its numbers, and the next request carries that.
#[test]
fn a_call_is_written_as_json_text_and_goes_back_as_the_step_holds_it() {
    let cases = order_cases("model_wrote");
    assert_eq!(cases.len(), 4);
    for case in cases {
        let wrote = case["model_wrote"].as_str().expect("the model's text");
        let mut cut = wrote.len() / 2;
        while !wrote.is_char_boundary(cut) {
            cut -= 1;
        }
        let (head, tail) = wrote.split_at(cut);
        let mut decoder = decoder();
        let mut events = decoder
            .push(&sse(json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_0", "function": {"name": case["tool"], "arguments": head}}]}, "finish_reason": null}]})))
            .events;
        events.extend(
            decoder
                .push(&sse(json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": tail}}]}, "finish_reason": "tool_calls"}]})))
                .events,
        );
        events.extend(decoder.push(&finished()).events);
        let call = events
            .iter()
            .find_map(|event| event_json(event).get("toolCall").cloned())
            .expect("the complete call");
        assert_eq!(
            call["arguments"], case["expect"]["agent_step_arguments"],
            "{}",
            case["name"]
        );

        let request = request(json!({
            "modelRef": "acme/m",
            "steps": [{"kind": "STEP_KIND_AGENT", "toolCalls": [call]}],
        }));
        let body = body_of(&encode(&request, "https://api.deepseek.com/v1"));
        assert_eq!(
            body["messages"][0]["tool_calls"][0]["function"]["arguments"],
            case["expect"]["next_request_arguments"],
            "{}",
            case["name"]
        );
    }
}

#[test]
fn arguments_that_are_null_are_no_arguments_and_another_value_that_is_not_an_object_is_malformed() {
    let stream = |arguments: &str| {
        let mut decoder = decoder();
        let _ = decoder.push(&sse(json!({"choices": [{
            "index": 0,
            "delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "exec", "arguments": arguments}}]},
            "finish_reason": "tool_calls"
        }]})));
        decoder.push(&finished())
    };
    let call = event_json(&stream(" null ").events[0]);
    assert_eq!(call["toolCall"]["arguments"].as_str(), Some("{}"));
    for arguments in ["[\"ls\"]", "\"ls\"", "5"] {
        let response = stream(arguments);
        assert_eq!(failure(&response).failure_class, "retryable", "{arguments}");
        assert_eq!(
            failure(&response).kind,
            types::ErrorKind::MalformedResponse,
            "{arguments}"
        );
    }
}

// --- the `embedding` kind: the embeddings request, and the one JSON answer it decodes ----------------

/// An `embedding` request over `texts`, with its `dimensions`.
fn embedding_request(texts: &[&str], dimensions: i32) -> types::ModelRequest {
    request(json!({
        "modelRef": "acme/text-embedding-3",
        "kind": "embedding",
        "embed": {"texts": texts, "dimensions": dimensions},
    }))
}

/// An OpenAI embeddings answer's body: its `data`, in the order given, and its `usage`.
fn embeddings_body(data: Value, usage: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"object": "list", "data": data, "usage": usage}))
        .expect("an embeddings body")
}

/// The vectors an answer carries, and its usage.
fn vectors_of(response: &types::DecodeResponse) -> (Vec<Vec<f32>>, Option<types::Usage>) {
    let output = response.output.as_ref().expect("a ModelCallResponse");
    let vectors = match output.output.as_ref().expect("an output oneof") {
        types::ModelOutput::Embed(embed) => embed
            .vectors
            .iter()
            .map(|vector| vector.values.clone())
            .collect(),
        other => panic!("not an embed output: {other:?}"),
    };
    (vectors, output.usage.as_ref().cloned())
}

/// The answer an embeddings body gives when it arrives whole, then its end.
fn decoded_embedding(body: &[u8]) -> types::DecodeResponse {
    let mut decoder = decoder();
    assert!(
        decoder.push(body).output.as_ref().is_none(),
        "a body decodes at its end, not before"
    );
    decoder.finish()
}

#[test]
fn an_embedding_request_encodes_the_embeddings_body_and_its_headers() {
    let encoded = encode(
        &embedding_request(&["first", "second"], 3),
        "https://api.example/v1/",
    );
    let http = encoded.request.as_ref().expect("the encoded request");
    assert_eq!(http.method, "POST");
    assert_eq!(http.url, "https://api.example/v1/embeddings");
    assert!(
        header_pairs(&encoded)
            .contains(&("content-type".to_string(), "application/json".to_string())),
        "the chat encoder content-type"
    );
    let body = body_of(&encoded);
    assert_eq!(
        body["model"].as_str(),
        Some("text-embedding-3"),
        "the model id, as the chat body's model"
    );
    assert_eq!(body["input"], json!(["first", "second"]));
    assert_eq!(body["dimensions"], json!(3));
    assert!(
        body.get("stream").is_none(),
        "an embeddings answer isn't a stream"
    );
}

#[test]
fn an_embedding_with_no_dimensions_sends_no_dimensions_member() {
    let body = body_of(&encode(
        &embedding_request(&["only"], 0),
        "https://api.example/v1",
    ));
    assert_eq!(
        body,
        json!({"model": "text-embedding-3", "input": ["only"]})
    );
}

#[test]
fn an_embeddings_input_type_has_no_openai_field_and_is_not_sent() {
    let request = request(json!({
        "modelRef": "acme/e",
        "kind": "embedding",
        "embed": {"texts": ["a"], "inputType": "query"},
    }));
    let body = body_of(&encode(&request, "https://api.example/v1"));
    assert!(
        body.get("input_type").is_none() && body.get("inputType").is_none(),
        "{body}"
    );
}

#[test]
fn an_embedding_request_with_no_texts_or_no_embed_input_is_a_client_error() {
    for encoded in [
        encode(&embedding_request(&[], 0), "https://api.example/v1"),
        encode(
            &request(json!({"modelRef": "acme/e", "kind": "embedding"})),
            "https://api.example/v1",
        ),
    ] {
        assert!(encoded.request.as_ref().is_none(), "nothing is sent");
        assert_eq!(
            encoded.error.as_ref().expect("an encode error").kind,
            types::ErrorKind::ClientError
        );
    }
}

#[test]
fn a_kind_this_wire_does_not_encode_still_encodes_as_a_chat_request() {
    let request =
        request(json!({"modelRef": "acme/m", "kind": "rerank", "blocks": [{"content": "hi"}]}));
    let body = body_of(&encode(&request, "https://api.example/v1"));
    assert_eq!(body["messages"][0]["content"].as_str(), Some("hi"));
}

#[test]
fn an_embeddings_body_decodes_to_its_vectors_in_index_order_with_usage() {
    let body = embeddings_body(
        json!([
            {"index": 1, "embedding": [3.0, 4.0]},
            {"index": 0, "embedding": [1.0, 2.0]},
        ]),
        json!({"prompt_tokens": 7, "total_tokens": 7}),
    );
    let response = decoded_embedding(&body);
    assert!(response.error.as_ref().is_none());
    let (vectors, usage) = vectors_of(&response);
    assert_eq!(
        vectors,
        vec![vec![1.0f32, 2.0], vec![3.0, 4.0]],
        "ordered by index, not by place in data"
    );
    let usage = usage.expect("the answer's usage");
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (7, 0));
}

#[test]
fn an_embeddings_body_that_names_no_index_keeps_its_array_order() {
    let body = embeddings_body(
        json!([{"embedding": [1.0]}, {"embedding": [2.0]}]),
        json!(null),
    );
    let (vectors, usage) = vectors_of(&decoded_embedding(&body));
    assert_eq!(vectors, vec![vec![1.0f32], vec![2.0]]);
    assert!(usage.is_none(), "no usage is no usage");
}

#[test]
fn an_embeddings_body_split_across_chunks_decodes_at_the_end() {
    let body = embeddings_body(
        json!([{"index": 0, "embedding": [1.5, 2.5]}]),
        json!({"prompt_tokens": 2}),
    );
    let (first, second) = body.split_at(body.len() / 2);
    let mut decoder = decoder();
    assert!(
        decoder.push(first).output.as_ref().is_none(),
        "nothing decodes before the body ends"
    );
    assert!(decoder.push(second).output.as_ref().is_none());
    let (vectors, _) = vectors_of(&decoder.finish());
    assert_eq!(vectors, vec![vec![1.5f32, 2.5]]);
}

#[test]
fn an_embeddings_value_at_an_f32s_limit_decodes() {
    let body = embeddings_body(
        json!([{"index": 0, "embedding": [f32::MAX, f32::MIN]}]),
        json!(null),
    );
    let response = decoded_embedding(&body);
    assert!(
        response.error.as_ref().is_none(),
        "the twin of a value beyond an f32"
    );
    assert_eq!(vectors_of(&response).0, vec![vec![f32::MAX, f32::MIN]]);
}

#[test]
fn an_embeddings_body_that_is_not_the_shape_is_a_malformed_response() {
    let cases: [(&str, &[u8]); 7] = [
        ("not JSON", b"{\"data\": ["),
        ("no data", br#"{"object": "list"}"#),
        (
            "a value that isn't a number",
            br#"{"data": [{"index": 0, "embedding": [1.0, "two"]}]}"#,
        ),
        (
            "a value beyond an f32",
            br#"{"data": [{"index": 0, "embedding": [1.0, 3.5e38]}]}"#,
        ),
        (
            "a negative value beyond an f32",
            br#"{"data": [{"index": 0, "embedding": [-1e39]}]}"#,
        ),
        (
            "a repeated index",
            br#"{"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]}"#,
        ),
        (
            "an index out of range",
            br#"{"data": [{"index": 1, "embedding": [1.0]}]}"#,
        ),
    ];
    for (name, body) in cases {
        let response = decoded_embedding(body);
        assert!(response.output.as_ref().is_none(), "{name}");
        let error = failure(&response);
        assert_eq!(error.kind, types::ErrorKind::MalformedResponse, "{name}");
        assert_eq!(error.failure_class, "retryable", "{name}");
    }
}

#[test]
fn an_embeddings_error_body_classifies_as_a_chat_error_body_does() {
    let body = br#"{"error": {"message": "dimensions is not supported by this model", "type": "invalid_request_error"}}"#;
    let classified = classify(400, &[], body);
    assert_eq!(
        classified.message,
        "dimensions is not supported by this model"
    );
    assert_eq!(classified.class, "terminal");
    assert_eq!(classified.kind, types::ErrorKind::ClientError);
    assert_eq!(classified.provider_code, "invalid_request_error");
}

// Regression + harmless twin: by default DeepSeek Thinking Mode retains `reasoning_content` on every
// assistant turn when `tools` are present (a byte-stable cross-turn prefix for the KV cache), strips it
// when `tools` are absent, and the explicit `retain_within_turn_tools` setting still strips turns
// before the last `user` message.
#[test]
fn deepseek_thinking_mode_echoes_reasoning_with_tools_and_strips_without_tools() {
    let steps = json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "first"}]},
        {
            "kind": "STEP_KIND_AGENT",
            "parts": [
                {"reasoning": {"text": "turn 1 thought", "realm": REALM}},
                {"text": "turn 1 answer"},
            ],
        },
        {"kind": "STEP_KIND_USER", "parts": [{"text": "second"}]},
        {
            "kind": "STEP_KIND_AGENT",
            "parts": [
                {"reasoning": {"text": "turn 2 thought", "realm": REALM}},
                {"text": ""},
            ],
            "toolCalls": [{"id": "c1", "name": "exec", "arguments": "{\"command\":\"ls\"}"}],
        },
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "ok"}]},
    ]);

    let with_tools = request(json!({
        "modelRef": "deepseek/deepseek-reasoner",
        "steps": steps,
        "tools": [{"name": "exec", "description": "run", "inputSchema": "{\"type\":\"object\"}"}],
    }));
    let body_with_tools = body_of(&encode(&with_tools, "https://api.deepseek.com/v1"));
    assert_eq!(
        body_with_tools["messages"][1]["reasoning_content"].as_str(),
        Some("turn 1 thought"),
        "prior-turn reasoning must be retained by default when tools are present"
    );
    assert_eq!(
        body_with_tools["messages"][3]["reasoning_content"].as_str(),
        Some("turn 2 thought"),
        "active tool turn reasoning must be retained when tools are present"
    );

    // The explicit within-turn setting still strips the prior turn and keeps the active one.
    let within_turn = request(json!({
        "modelRef": "deepseek/deepseek-reasoner",
        "steps": steps,
        "tools": [{"name": "exec", "description": "run", "inputSchema": "{\"type\":\"object\"}"}],
        "settings": {"reasoning_policy": "retain_within_turn_tools"},
    }));
    let body_within_turn = body_of(&encode(&within_turn, "https://api.deepseek.com/v1"));
    assert!(
        body_within_turn["messages"][1]
            .get("reasoning_content")
            .is_none(),
        "retain_within_turn_tools strips reasoning before the last user message"
    );
    assert_eq!(
        body_within_turn["messages"][3]["reasoning_content"].as_str(),
        Some("turn 2 thought"),
        "retain_within_turn_tools keeps the active tool turn's reasoning"
    );

    // Harmless twin: same DeepSeek history without `tools` strips `reasoning_content`.
    let without_tools = request(json!({
        "modelRef": "deepseek/deepseek-reasoner",
        "steps": steps,
    }));
    let body_without_tools = body_of(&encode(&without_tools, "https://api.deepseek.com/v1"));
    assert!(
        body_without_tools["messages"][1]
            .get("reasoning_content")
            .is_none(),
        "prior assistant reasoning must be stripped when tools are absent"
    );
    assert!(
        body_without_tools["messages"][3]
            .get("reasoning_content")
            .is_none(),
        "assistant reasoning must be stripped when tools are absent"
    );
}

// Regression: a large requested output passes through verbatim, never clamped to a fixed 32,768 ceiling,
// because the provider's own limit is the only ceiling the wire knows about.
#[test]
fn high_max_output_tokens_pass_through_unclamped() {
    let encode_settings = |settings: Value| {
        body_of(&encode(
            &request(json!({
                "modelRef": "openai/gpt-5",
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
                "settings": settings,
            })),
            "https://api.openai.com/v1",
        ))
    };
    assert_eq!(
        encode_settings(json!({"max_output_tokens": 65536}))["max_tokens"].as_i64(),
        Some(65536)
    );
    assert_eq!(
        encode_settings(json!({"max_output_tokens": 131072}))["max_tokens"].as_i64(),
        Some(131072)
    );
    assert_eq!(
        encode_settings(json!({"max_tokens": 131072}))["max_tokens"].as_i64(),
        Some(131072)
    );
    assert_eq!(
        encode_settings(json!({"max_output_tokens": 393216}))["max_tokens"].as_i64(),
        Some(393216)
    );
    // An input estimate alone is no ceiling: only a declared window clamps.
    assert_eq!(
        encode_settings(json!({"max_output_tokens": 131072, "estimated_input_tokens": 100000}))["max_tokens"].as_i64(),
        Some(131072)
    );
}

// Unset or non-positive values omit the field rather than synthesizing one.
#[test]
fn unset_or_non_positive_max_tokens_is_omitted() {
    let no_settings = body_of(&encode(
        &request(json!({
            "modelRef": "openai/gpt-5",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
        })),
        "https://api.openai.com/v1",
    ));
    assert!(
        no_settings.get("max_tokens").is_none(),
        "unset omits max_tokens: {no_settings}"
    );
    for settings in [
        json!({"max_tokens": 0}),
        json!({"max_output_tokens": 0}),
        json!({"max_tokens": -5}),
    ] {
        let body = crate::test_support::encoded_body(
            json!({"modelRef": "openai/gpt-5", "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}], "settings": settings}),
            "https://api.openai.com/v1",
            encode,
        );
        assert!(
            body.get("max_tokens").is_none(),
            "a non-positive value omits max_tokens: {body}"
        );
    }
}

// A declared context window is the one ceiling besides the provider's own: the room left after the declared
// input (or a conservative estimate) caps the output, and a value that fits keeps what it asked for.
#[test]
fn max_tokens_clamps_only_to_the_remaining_context_room() {
    let encode_settings = |settings: Value| {
        body_of(&encode(
            &request(json!({
                "modelRef": "openai/gpt-5",
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
                "settings": settings,
            })),
            "https://api.openai.com/v1",
        ))
    };
    // 131072 - 100000 = 31072: the requested 65,536 doesn't fit in the room left. The
    // context_window_tokens alias reads the same; a request that fits keeps its value.
    for (settings, expected) in [
        (
            json!({"max_output_tokens": 65536, "context_window": 131072, "estimated_input_tokens": 100000}),
            31072,
        ),
        (
            json!({"max_output_tokens": 65536, "context_window_tokens": 131072, "estimated_input_tokens": 100000}),
            31072,
        ),
        (
            json!({"max_output_tokens": 16384, "context_window": 131072, "estimated_input_tokens": 100000}),
            16384,
        ),
    ] {
        assert_eq!(
            encode_settings(settings)["max_tokens"].as_i64(),
            Some(expected)
        );
    }

    // Without a declared input, the estimate over the messages leaves almost the whole window free.
    let estimated = encode_settings(json!({
        "max_output_tokens": 200000,
        "context_window": 131072,
    }));
    let clamped = estimated["max_tokens"]
        .as_i64()
        .expect("a clamped max_tokens");
    assert!(
        clamped < 200000,
        "the declared window is a ceiling: {clamped}"
    );
    assert!(
        clamped > 100_000 && clamped <= 131072 - 1_024,
        "only the estimate and its margin separate the value from the window: {clamped}"
    );
    // The same window leaves room for 65,536.
    let fits_estimate = encode_settings(json!({
        "max_output_tokens": 65536,
        "context_window": 131072,
    }));
    assert_eq!(fits_estimate["max_tokens"].as_i64(), Some(65536));
}

#[test]
fn effort_setting_maps_to_reasoning_effort() {
    let encode_settings = |settings: Value| {
        let req = request(json!({
            "modelRef": "openai/o3",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": settings,
        }));
        body_of(&encode(&req, "https://api.openai.com/v1"))
    };
    let off = encode_settings(json!({"effort": "off"}));
    assert!(
        off.get("reasoning_effort").is_none(),
        "off omits reasoning_effort: {off}"
    );

    for (level, expected) in [
        ("minimal", "minimal"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ] {
        let body = encode_settings(json!({"effort": level}));
        assert_eq!(body["reasoning_effort"], json!(expected), "{level}");
    }

    let max = request(json!({"modelRef": "openai/o3", "settings": {"effort": "max"}}));
    assert!(
        encode(&max, "https://api.openai.com/v1")
            .error
            .as_ref()
            .is_some(),
        "max is never sent as another level"
    );

    let explicit = encode_settings(json!({"effort": "high", "reasoning_effort": "low"}));
    assert_eq!(explicit["reasoning_effort"], json!("low"));
}

#[test]
fn tool_choice_and_prompt_cache_key_encode_on_chat() {
    let with_tools = body_of(&encode(
        &request(json!({
            "modelRef": "openai/gpt-5",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "tools": [{"name": "read", "inputSchema": "{\"type\":\"object\"}"}],
            "settings": {"tool_choice": "none", "prompt_cache_key": "x".repeat(80)}
        })),
        "https://api.openai.com/v1",
    ));
    assert_eq!(with_tools["tool_choice"], json!("none"));
    assert_eq!(with_tools["prompt_cache_key"], json!("x".repeat(64)));

    // Without tools, tool_choice is omitted so Chat Completions never rejects it.
    let no_tools = body_of(&encode(
        &request(json!({
            "modelRef": "openai/gpt-5",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": {"tool_choice": "none", "prompt_cache_key": "sess-1", "cache_retention": "none"}
        })),
        "https://api.openai.com/v1",
    ));
    assert!(no_tools.get("tool_choice").is_none());
    assert!(no_tools.get("prompt_cache_key").is_none());

    // Non-OpenAI compatible chat endpoints omit prompt_cache_key unless explicitly opted in.
    let non_openai = body_of(&encode(
        &request(json!({
            "modelRef": "stub/deepseek-flash",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": {"prompt_cache_key": "sess-1"}
        })),
        "http://127.0.0.1:9999/v1",
    ));
    assert!(non_openai.get("prompt_cache_key").is_none());

    let opted_in = body_of(&encode(
        &request(json!({
            "modelRef": "proxy/gpt-5",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": {"prompt_cache_key": "sess-1", "compatibility": {"prompt_cache_key": true}}
        })),
        "https://proxy.example.com/v1",
    ));
    assert_eq!(opted_in["prompt_cache_key"], json!("sess-1"));
}

fn affinity_request(settings: Value) -> types::ModelRequest {
    request(json!({
        "modelRef": "ollama/llama3.2:latest",
        "blocks": [{"id": "sys", "content": "Be brief.", "order": 1}],
        "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
        "tools": [{"name": "read", "inputSchema": "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}"}],
        "settings": settings
    }))
}

#[test]
fn a_session_id_adds_the_x_session_id_affinity_header() {
    let base = "http://127.0.0.1:11434/v1";
    let defaults = vec![
        ("content-type".to_string(), "application/json".to_string()),
        ("accept".to_string(), "text/event-stream".to_string()),
    ];
    // Unset, blank or carrying a line break, the headers stay exactly the default pair.
    for settings in [
        json!({}),
        json!({"session_id": "   "}),
        json!({"session_id": "sess\r\nx-evil: 1"}),
        json!({"prompt_cache_affinity_header": "a\nb"}),
        json!({"session_id": 7}),
    ] {
        assert_eq!(
            header_pairs(&encode(&affinity_request(settings.clone()), base)),
            defaults,
            "{settings}"
        );
    }
    let with = |settings: Value| {
        let mut expected = defaults.clone();
        expected.push(("x-session-id".to_string(), "sess-1".to_string()));
        assert_eq!(
            header_pairs(&encode(&affinity_request(settings.clone()), base)),
            expected,
            "{settings}"
        );
    };
    with(json!({"session_id": "sess-1"}));
    with(json!({"session_id": "  sess-1 "}));
    with(json!({"prompt_cache_affinity_header": "sess-1"}));
    // An explicit affinity header wins over session_id; an unusable session_id is skipped too.
    {
        let mut expected = defaults.clone();
        expected.push(("x-session-id".to_string(), "other".to_string()));
        assert_eq!(
            header_pairs(&encode(
                &affinity_request(
                    json!({"session_id": "sess-1", "prompt_cache_affinity_header": "other"})
                ),
                base
            )),
            expected
        );
    }
    with(json!({"session_id": "bad\nid", "prompt_cache_affinity_header": "sess-1"}));

    // The header never reaches the body.
    let body = body_of(&encode(
        &affinity_request(json!({"session_id": "sess-1"})),
        base,
    ));
    assert!(!body.to_string().contains("sess-1"), "{body}");
}

#[test]
fn prompt_cache_key_wins_over_child_session_id_for_x_session_id_affinity() {
    let base = "http://127.0.0.1:11434/v1";
    let x = |settings: Value| x_session_id(&encode(&affinity_request(settings), base));

    // (a) Inherited root prompt_cache_key beats the child's own session_id, and parent and
    // child emit the identical header, so both route to the replica holding the parent KV cache.
    let parent = x(json!({"session_id": "root-1", "prompt_cache_key": "root-1"}));
    let child = x(json!({"session_id": "child-1", "prompt_cache_key": "root-1"}));
    assert_eq!(parent.as_deref(), Some("root-1"));
    assert_eq!(child.as_deref(), Some("root-1"));
    assert_eq!(parent, child);
    assert_eq!(
        x(json!({"session_id": "child-2", "prompt_cache_key": "root-1"})).as_deref(),
        Some("root-1")
    );

    // (b) Without a usable prompt_cache_key, or with caching off, session_id is the fallback.
    assert_eq!(
        x(json!({"session_id": "child-1"})).as_deref(),
        Some("child-1")
    );
    for off in ["none", "off", "disabled"] {
        assert_eq!(
            x(json!({"session_id": "child-1", "prompt_cache_key": "root-1", "cache_retention": off})).as_deref(),
            Some("child-1"),
            "cache_retention={off}"
        );
    }
    assert_eq!(
        x(json!({"session_id": "child-1", "prompt_cache_key": "  "})).as_deref(),
        Some("child-1")
    );

    // (c) An explicit affinity override still wins over both prompt_cache_key and session_id,
    // even when caching is off; an unusable override falls through to the prompt_cache_key.
    for key in ["prompt_cache_affinity_header", "session_affinity_header"] {
        let mut settings = serde_json::Map::new();
        settings.insert(key.to_string(), json!("explicit-1"));
        settings.insert("prompt_cache_key".to_string(), json!("root-1"));
        settings.insert("session_id".to_string(), json!("child-1"));
        assert_eq!(
            x(Value::Object(settings.clone())).as_deref(),
            Some("explicit-1"),
            "{key}"
        );
        settings.insert("cache_retention".to_string(), json!("none"));
        assert_eq!(
            x(Value::Object(settings)).as_deref(),
            Some("explicit-1"),
            "{key} caching off"
        );
    }
    assert_eq!(
        x(json!({"session_id": "child-1", "prompt_cache_key": "root-1", "prompt_cache_affinity_header": "bad\nid"})).as_deref(),
        Some("root-1")
    );
}

fn x_session_id(encoded: &types::EncodeResponse) -> Option<String> {
    header_pairs(encoded)
        .into_iter()
        .find(|(name, _)| name == "x-session-id")
        .map(|(_, value)| value)
}

#[test]
fn disabled_cache_writes_keep_prompt_cache_key_on_openai_and_omit_it_on_strict_endpoints() {
    let chat = |model_ref: &str, settings: Value| {
        request(json!({
            "modelRef": model_ref,
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": settings
        }))
    };
    // A cache-safe fork reads its parent's warm cache: the key stays, and doubles as the header.
    for (model_ref, settings, base) in [
        (
            "openai/gpt-5",
            json!({"disable_prompt_cache_writes": true, "prompt_cache_key": "parent-1"}),
            "https://api.openai.com/v1",
        ),
        (
            "proxy/gpt-5",
            json!({"disable_prompt_cache_writes": true, "prompt_cache_key": "parent-1", "compatibility": {"prompt_cache_key": true}}),
            "https://proxy.example.com/v1",
        ),
    ] {
        let encoded = encode(&chat(model_ref, settings), base);
        assert_eq!(body_of(&encoded)["prompt_cache_key"], json!("parent-1"));
        assert_eq!(x_session_id(&encoded).as_deref(), Some("parent-1"));
    }

    // Strict OpenAI-compatible servers never get the key in the body, but always get the header.
    for (model_ref, base) in [
        ("deepseek/deepseek-chat", "https://api.deepseek.com/v1"),
        ("ollama/llama3.2", "http://127.0.0.1:11434/v1"),
        ("huggingface/qwen", "https://router.huggingface.co/v1"),
    ] {
        let settings = json!({"session_id": "sess-1", "prompt_cache_key": "sess-1", "disable_prompt_cache_writes": true});
        let encoded = encode(&chat(model_ref, settings), base);
        let body = body_of(&encoded);
        assert!(
            body.get("prompt_cache_key").is_none(),
            "{model_ref}: {body}"
        );
        assert_eq!(
            x_session_id(&encoded).as_deref(),
            Some("sess-1"),
            "{model_ref}"
        );

        // Without session_id, the key alone still routes the session.
        let key_only = encode(
            &chat(model_ref, json!({"prompt_cache_key": "sess-2"})),
            base,
        );
        assert!(
            body_of(&key_only).get("prompt_cache_key").is_none(),
            "{model_ref}"
        );
        assert_eq!(
            x_session_id(&key_only).as_deref(),
            Some("sess-2"),
            "{model_ref}"
        );
    }

    // Caching off drops both the key and the key-derived header; an explicit session_id still routes.
    for (settings, header) in [
        (
            json!({"cache_retention": "none", "prompt_cache_key": "sess-1"}),
            None,
        ),
        (
            json!({"cache_retention": "none", "prompt_cache_key": "sess-1", "session_id": "sess-9"}),
            Some("sess-9"),
        ),
    ] {
        let encoded = encode(&chat("openai/gpt-5", settings), "https://api.openai.com/v1");
        assert!(body_of(&encoded).get("prompt_cache_key").is_none());
        assert_eq!(x_session_id(&encoded).as_deref(), header);
    }

    // session_affinity_header is read too; a key with a line break is never a header.
    for (settings, header) in [
        (
            json!({"session_affinity_header": "aff-1", "prompt_cache_key": "k"}),
            Some("aff-1"),
        ),
        (json!({"prompt_cache_key": "bad\nkey"}), None),
    ] {
        let encoded = encode(
            &chat("ollama/llama3.2", settings),
            "http://127.0.0.1:11434/v1",
        );
        assert_eq!(x_session_id(&encoded).as_deref(), header);
    }
}

#[test]
fn two_passes_of_one_request_encode_byte_identical_bodies_and_headers() {
    let base = "http://127.0.0.1:11434/v1";
    let settings = json!({
        "session_id": "sess-1",
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 512,
        "effort": "high",
        "tool_choice": "auto"
    });
    let first = encode(&affinity_request(settings.clone()), base);
    let second = encode(&affinity_request(settings), base);
    let bytes =
        |encoded: &types::EncodeResponse| encoded.request.as_ref().expect("a request").body.clone();
    assert_eq!(bytes(&first), bytes(&second));
    assert_eq!(header_pairs(&first), header_pairs(&second));
    // The members keep one order: the serialized ones first, then the tools appended as text,
    // with the schema's own key order kept token for token.
    let text = String::from_utf8(bytes(&first)).unwrap();
    let at = |key: &str| {
        text.find(&format!("\"{key}\":"))
            .unwrap_or_else(|| panic!("{key} in {text}"))
    };
    assert!(
        at("messages") < at("tools") && at("model") < at("tools"),
        "{text}"
    );
    assert!(
        text.contains(r#"{"type":"object","properties":{"path":{"type":"string"}}}"#),
        "{text}"
    );
}

const PNG: &str = "iVBORw0KGgo=";

fn image_part() -> Value {
    json!({"image": {"mediaType": "image/png", "data": PNG}})
}

fn image_url() -> Value {
    json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{PNG}")}})
}

#[test]
fn a_diff_part_reads_as_text_in_a_tool_result_and_a_user_step() {
    let diff = "--- a/foo.rs\n+++ b/foo.rs\n@@ -1 +1 @@\n-old\n+new";
    let request = request(json!({
        "modelRef": "acme/m",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "apply this"}, {"diff": diff}]},
            {"kind": "STEP_KIND_AGENT", "toolCalls": [{"id": "c1", "name": "edit", "arguments": "{}"}]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "Edited foo.rs"}, {"diff": diff}, {"diff": ""}]},
        ],
    }));
    let body = body_of(&encode(&request, "https://api.example.test/v1"));
    let messages = body["messages"].as_array().expect("messages");
    assert_eq!(
        messages[0]["content"].as_str(),
        Some(format!("apply this\n{diff}").as_str()),
        "{body}"
    );
    assert_eq!(messages[2]["role"], "tool");
    assert_eq!(
        messages[2]["content"].as_str(),
        Some("Edited foo.rs\ndiff summary: +1/-1 lines in foo.rs"),
        "{body}"
    );
}

#[test]
fn a_diff_past_3_kib_is_cut_on_a_line_boundary_and_marked() {
    assert_eq!(format_diff_part(""), "");
    let line = "+ a line of the diff, with é multi-byte ünïcödé text\n";
    let diff = line.repeat(MAX_DIFF_PART_BYTES / line.len() + 10);
    let formatted = format_diff_part(&diff);
    let (kept, marker) = formatted
        .split_once("\n... [diff truncated: ")
        .expect("a truncation marker");
    assert!(kept.len() <= MAX_DIFF_PART_BYTES, "{}", kept.len());
    assert!(kept.ends_with("text"), "cut at a line break: {kept:?}");
    assert!(diff.starts_with(kept));
    assert_eq!(
        marker,
        format!("{} bytes omitted]", diff.len() - kept.len())
    );
    let exact = "x".repeat(MAX_DIFF_PART_BYTES);
    assert_eq!(
        format_diff_part(&exact),
        exact,
        "a diff at the cap is whole"
    );

    // No line break within the cap: cut at the cap's last char boundary, never inside a character.
    let wide = "é".repeat(MAX_DIFF_PART_BYTES);
    let formatted = format_diff_part(&wide);
    let (kept, _) = formatted
        .split_once("\n... [diff truncated: ")
        .expect("a truncation marker");
    assert!(kept.len() <= MAX_DIFF_PART_BYTES && kept.len() > MAX_DIFF_PART_BYTES - 2);
    assert!(kept.chars().all(|c| c == 'é'));
}

/// A mid-turn tool pass and, separately, the next user turn, for `model_ref`.
fn thinking_turns(model_ref: &str, settings: Value) -> (Value, Value) {
    let mid_turn = json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "old question"}]},
        {"kind": "STEP_KIND_AGENT", "parts": [{"reasoning": {"text": "old why", "realm": REALM}}, {"text": "old answer"}]},
        {"kind": "STEP_KIND_USER", "parts": [{"text": "list files"}]},
        {
            "kind": "STEP_KIND_AGENT",
            "parts": [{"reasoning": {"text": "active why", "realm": REALM}}],
            "toolCalls": [{"id": "c1", "name": "exec", "arguments": "{}"}],
        },
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "a.txt"}]},
    ]);
    let mut next_turn = mid_turn.clone();
    next_turn
        .as_array_mut()
        .expect("steps")
        .push(json!({"kind": "STEP_KIND_USER", "parts": [{"text": "thanks"}]}));
    let encoded = |steps: Value| {
        body_of(&encode(
            &request(json!({
                "modelRef": model_ref,
                "tools": [{"name": "exec", "inputSchema": r#"{"type":"object"}"#}],
                "steps": steps,
                "settings": settings.clone(),
            })),
            "https://api.deepseek.com/v1",
        ))
    };
    (encoded(mid_turn), encoded(next_turn))
}

fn reasoning_of(body: &Value) -> Vec<&str> {
    body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter_map(|message| message["reasoning_content"].as_str())
        .collect()
}

#[test]
fn a_proxy_hosted_thinking_model_echoes_reasoning_across_turns_with_tools() {
    for model_ref in [
        "gateway/deepseek-flash",
        "ollama-cloud/deepseek-v4.1-flash:1017",
        "openrouter/deepseek/deepseek-r1",
        "deepinfra/deepseek-ai/DeepSeek-V3.2",
        "moonshot/kimi-k2.5",
        "openrouter/qwen/qwen3-235b-a22b-thinking",
    ] {
        let (mid, next) = thinking_turns(model_ref, json!({}));
        assert_eq!(
            reasoning_of(&mid),
            ["old why", "active why"],
            "{model_ref}: {mid}"
        );
        assert_eq!(
            reasoning_of(&next),
            ["old why", "active why"],
            "{model_ref}: {next}"
        );
    }
    for model_ref in [
        "stub/gpt-4o",
        "openai/gpt-5",
        "ollama/llama3.2:latest",
        "openrouter/qwen/qwen-2.5-72b-instruct",
    ] {
        let (mid, next) = thinking_turns(model_ref, json!({}));
        assert_eq!(
            reasoning_of(&mid),
            ["old why", "active why"],
            "{model_ref}: no policy: {mid}"
        );
        assert_eq!(
            reasoning_of(&next),
            ["old why", "active why"],
            "{model_ref}: no policy: {next}"
        );
    }
    let (mid, next) = thinking_turns(
        "gateway/deepseek-flash",
        json!({"reasoning_policy": "retain_within_turn_tools"}),
    );
    assert_eq!(
        reasoning_of(&mid),
        ["active why"],
        "the setting overrides the family default: {mid}"
    );
    assert!(
        reasoning_of(&next).is_empty(),
        "the setting overrides the family default: {next}"
    );
}

#[test]
fn a_user_image_makes_content_parts_and_text_alone_stays_a_string() {
    let request = request(json!({
        "modelRef": "acme/m",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "what is this?"}, image_part(), {"text": ""}]},
            {"kind": "STEP_KIND_AGENT", "parts": [{"text": "a logo"}]},
            {"kind": "STEP_KIND_USER", "parts": [{"text": "thanks"}]},
        ],
    }));
    let body = body_of(&encode(&request, "https://api.example.test/v1"));
    assert_eq!(
        body["messages"][0]["content"],
        json!([{"type": "text", "text": "what is this?"}, image_url()]),
        "{body}"
    );
    assert_eq!(body["messages"][2]["content"], json!("thanks"), "{body}");
}

#[test]
fn tool_images_follow_their_tool_block_in_one_user_message() {
    let request = request(json!({
        "modelRef": "acme/m",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "shoot both"}]},
            {"kind": "STEP_KIND_AGENT", "toolCalls": [
                {"id": "c1", "name": "shot", "arguments": "{}"},
                {"id": "c2", "name": "read", "arguments": "{}"},
            ]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "captured"}, image_part()]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c2", "parts": [{"text": "file text"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [{"text": "done"}]},
        ],
    }));
    let body = body_of(&encode(&request, "https://api.example.test/v1"));
    let messages = body["messages"].as_array().expect("messages");
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        roles,
        ["user", "assistant", "tool", "tool", "user", "assistant"],
        "{body}"
    );
    assert_eq!(messages[2]["content"], json!("captured"));
    assert_eq!(messages[3]["content"], json!("file text"));
    assert_eq!(
        messages[4]["content"],
        json!([{"type": "text", "text": "[Attached image(s) from tool result]"}, image_url()]),
        "{body}"
    );
}

#[test]
fn a_tool_image_bridge_keeps_a_proxied_deepseeks_mid_turn_reasoning() {
    let request = request(json!({
        "modelRef": "gateway/deepseek-flash",
        "blocks": [{"id": "date", "order": 9, "cache": "CACHE_CLASS_VOLATILE", "content": "Date: 2026-12-08"}],
        "tools": [{"name": "shot", "inputSchema": r#"{"type":"object"}"#}],
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "take a screenshot"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [{"reasoning": {"text": "active why", "realm": REALM}}],
                "toolCalls": [{"id": "c1", "name": "shot", "arguments": "{}"}],
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "captured"}, image_part()]},
        ],
    }));
    let body = body_of(&encode(&request, "https://api.deepseek.com/v1"));
    let messages = body["messages"].as_array().expect("messages");
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        roles,
        ["user", "assistant", "tool", "user", "user"],
        "{body}"
    );
    assert_eq!(messages[3]["content"][1], image_url(), "{body}");
    assert_eq!(
        messages[4]["content"],
        json!("Date: 2026-12-08"),
        "the notes stay last"
    );
    assert_eq!(
        messages[1]["reasoning_content"].as_str(),
        Some("active why"),
        "{body}"
    );
}

#[test]
fn a_non_image_or_malformed_media_type_is_no_image() {
    for media_type in [
        "text/plain",
        "image/",
        "image/png;evil",
        "image/png base64",
        "imagepng",
    ] {
        let bad = json!({"image": {"mediaType": media_type, "data": "aGVsbG8="}});
        let request = request(json!({
            "modelRef": "acme/m",
            "steps": [
                {"kind": "STEP_KIND_USER", "parts": [{"text": "look"}, bad.clone()]},
                {"kind": "STEP_KIND_AGENT", "toolCalls": [{"id": "c1", "name": "shot", "arguments": "{}"}]},
                {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "captured"}, bad]},
            ],
        }));
        let body = body_of(&encode(&request, "https://api.example.test/v1"));
        let messages = body["messages"].as_array().expect("messages");
        let roles: Vec<&str> = messages
            .iter()
            .map(|m| m["role"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(
            roles,
            ["user", "assistant", "tool"],
            "{media_type}: no synthetic user message: {body}"
        );
        assert_eq!(
            messages[0]["content"],
            json!("look"),
            "{media_type}: a plain string: {body}"
        );
        assert_eq!(
            messages[2]["content"],
            json!("captured"),
            "{media_type}: {body}"
        );
    }
    assert!(
        image_url_part(&json!({"image": {"mediaType": "IMAGE/svg+xml", "data": "aGVsbG8="}}))
            .is_some()
    );
}

/// The per-repo project rules (`toshi.rules`) ride in a durable user message right after the system message, so
/// the system message stays byte-identical across repositories and the rules stay in the cached prefix.
fn rules_request(rules: &[(&str, &str)], extra: Value) -> types::ModelRequest {
    let mut blocks = vec![
        json!({"id": "base", "order": 0, "content": "base"}),
        json!({"id": "sysinfo", "order": 2, "content": "sysinfo"}),
        json!({"id": "notes", "order": 9, "cache": "CACHE_CLASS_VOLATILE", "content": "Date: 2026-12-08"}),
    ];
    for (id, content) in rules {
        blocks.push(json!({"id": id, "order": 1, "content": content}));
    }
    let mut value = json!({"modelRef": "deepseek/deepseek-chat", "blocks": blocks});
    for (key, item) in extra.as_object().expect("an object") {
        value[key] = item.clone();
    }
    request(value)
}

#[test]
fn project_rules_block_rides_as_durable_user_prefix_after_system() {
    let steps = json!({"steps": [
        {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
        {"kind": "STEP_KIND_AGENT", "parts": [{"text": "hello"}]},
        {"kind": "STEP_KIND_USER", "parts": [{"text": "next"}]},
    ]});
    let messages_of = |rules: &[(&str, &str)]| -> Vec<Value> {
        let body = body_of(&encode(
            &rules_request(rules, steps.clone()),
            "https://api.deepseek.com/v1",
        ));
        body["messages"].as_array().expect("messages").clone()
    };
    let without = messages_of(&[]);
    let first = messages_of(&[("toshi.rules", "Use tabs.")]);
    let second = messages_of(&[
        ("toshi.rules", "Use spaces."),
        ("toshi.rules#nested", "Run the checks."),
    ]);
    let blank = messages_of(&[("toshi.rules", "  \n\t ")]);

    for messages in [&without, &first, &second, &blank] {
        assert_eq!(
            messages[0],
            json!({"role": "system", "content": "base\n\nsysinfo"}),
            "{messages:?}"
        );
        let last = messages.last().expect("a last message");
        assert_eq!(
            last,
            &json!({"role": "user", "content": "Date: 2026-12-08"}),
            "the notes stay last"
        );
    }
    assert_eq!(
        first[1],
        json!({"role": "user", "content": "<project_rules>\nUse tabs.\n</project_rules>"})
    );
    assert_eq!(
        second[1],
        json!({"role": "user", "content": "<project_rules>\nUse spaces.\n\nRun the checks.\n</project_rules>"})
    );
    assert_eq!(
        first[2..],
        without[1..],
        "the conversation follows the rules unchanged"
    );
    assert_eq!(second[2..], without[1..]);
    assert_eq!(first[2]["content"].as_str(), Some("hi"));
    assert_eq!(
        blank, without,
        "whitespace-only rules emit no <project_rules> message"
    );
    assert!(
        !without
            .iter()
            .any(|m| m.to_string().contains("<project_rules>"))
    );
}

#[test]
fn project_rules_preserves_reasoning_policy_across_single_and_multi_turn() {
    let tools = json!([{"name": "exec", "inputSchema": r#"{"type":"object","properties":{}}"#}]);
    let single_turn = json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "list files"}]},
        {
            "kind": "STEP_KIND_AGENT",
            "parts": [{"reasoning": {"text": "why one", "realm": REALM}}],
            "toolCalls": [{"id": "c1", "name": "exec", "arguments": "{\"command\":\"ls\"}"}],
        },
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "a.txt"}]},
        {
            "kind": "STEP_KIND_AGENT",
            "parts": [{"reasoning": {"text": "why two", "realm": REALM}}],
            "toolCalls": [{"id": "c2", "name": "exec", "arguments": "{\"command\":\"cat a.txt\"}"}],
        },
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c2", "parts": [{"text": "contents"}]},
    ]);
    let multi_turn = json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "old question"}]},
        {"kind": "STEP_KIND_AGENT", "parts": [{"reasoning": {"text": "old why", "realm": REALM}}, {"text": "old answer"}]},
        {"kind": "STEP_KIND_USER", "parts": [{"text": "list files"}]},
        {
            "kind": "STEP_KIND_AGENT",
            "parts": [{"reasoning": {"text": "active why", "realm": REALM}}],
            "toolCalls": [{"id": "c1", "name": "exec", "arguments": "{\"command\":\"ls\"}"}],
        },
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "a.txt"}]},
    ]);
    let rules = [("toshi.rules", "Use tabs.")];
    let wrapped =
        json!({"role": "user", "content": "<project_rules>\nUse tabs.\n</project_rules>"});
    let reasoning = |messages: &[Value]| -> Vec<Option<String>> {
        messages
            .iter()
            .filter(|m| m["role"].as_str() == Some("assistant"))
            .map(|m| {
                m.get("reasoning_content")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect()
    };
    let some = |text: &str| Some(text.to_owned());
    let cases = [
        (
            "retain_within_turn_tools",
            &single_turn,
            true,
            vec![some("why one"), some("why two")],
        ),
        (
            "retain_within_turn_tools",
            &multi_turn,
            true,
            vec![None, some("active why")],
        ),
        (
            "echo_all_when_tools_present",
            &multi_turn,
            true,
            vec![some("old why"), some("active why")],
        ),
        (
            "echo_all_when_tools_present",
            &multi_turn,
            false,
            vec![None, None],
        ),
        (
            "echo_all_when_tools_present",
            &single_turn,
            false,
            vec![None, None],
        ),
    ];
    for (policy, steps, has_tools, expected) in cases {
        let mut extra = json!({"settings": {"reasoning_policy": policy}, "steps": steps});
        if has_tools {
            extra["tools"] = tools.clone();
        }
        let messages_of = |rules: &[(&str, &str)]| -> Vec<Value> {
            let body = body_of(&encode(
                &rules_request(rules, extra.clone()),
                "https://api.deepseek.com/v1",
            ));
            body["messages"].as_array().expect("messages").clone()
        };
        let without = messages_of(&[]);
        let with = messages_of(&rules);
        let case = format!("{policy}, tools: {has_tools}");
        assert_eq!(reasoning(&without), expected, "{case}: {without:?}");
        assert_eq!(reasoning(&with), expected, "{case}: {with:?}");
        assert_eq!(with[1], wrapped, "{case}: the rules stay byte-identical");
        assert_eq!(with[0], without[0], "{case}");
        assert_eq!(
            with[2..],
            without[1..],
            "{case}: the rules change nothing after them"
        );
    }
}

#[test]
fn invalid_utf8_in_a_tool_call_delta_fails_closed() {
    let mut decoder = decoder();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(
        b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",",
    );
    bytes.extend_from_slice(b"\"function\":{\"name\":\"exec\",\"arguments\":\"x");
    bytes.push(0xff);
    bytes.extend_from_slice(b"y\"}}]},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n");
    let response = decoder.push(&bytes);
    assert!(response.events.is_empty());
    assert_eq!(failure(&response).kind, types::ErrorKind::MalformedResponse);
    assert_eq!(
        failure(&response).message.as_str(),
        "the SSE line isn't UTF-8"
    );
}

/// vLLM sends reasoning as `reasoning` or `reasoning_content`, on `delta` in a stream chunk or on
/// `message` when the chunk carries the finished fields: every spelling becomes a `ThinkingDelta`.
#[test]
fn vllm_reasoning_spellings_on_delta_and_message_become_thinking_deltas() {
    for (object_key, field, text) in [
        ("delta", "reasoning_content", "deepseek on delta"),
        ("delta", "reasoning", "vllm on delta"),
        ("message", "reasoning_content", "deepseek on message"),
        ("message", "reasoning", "vllm on message"),
    ] {
        let mut decoder = decoder();
        let chunk =
            json!({"choices": [{"index": 0, object_key: {field: text}, "finish_reason": null}]});
        let response = decoder.push(&sse(chunk));
        let thinking: Vec<&str> = response
            .events
            .iter()
            .filter_map(|event| match &event {
                types::ModelEvent::ThinkingDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(thinking, [text], "{object_key}.{field}");
        let stop = decoder.push(&sse(json!({"choices": [{"finish_reason": "stop"}]})));
        assert!(
            stop.error.as_ref().is_none(),
            "{object_key}.{field}: {:?}",
            stop.error
        );
        let done = decoder.push(&finished());
        assert!(
            done.error.as_ref().is_none(),
            "{object_key}.{field}: {:?}",
            done.error
        );
    }
}

/// vLLM 0.20+ answers HTTP 400 to `"tools": []`: an empty (or absent) tool list omits the key
/// entirely, tool_choice included, and never emits an empty tools array.
/// Complete `message.tool_calls` items carry no `index` (OpenAI Chat Completions sends the finished
/// calls, not deltas): each keeps its own slot by position, so two calls stay two calls, each with its
/// own id, name and arguments, instead of the second overwriting the first in slot 0.
#[test]
fn unindexed_message_tool_calls_keep_their_own_slots() {
    let chunk = json!({"choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "first", "arguments": r#"{"x":1}"#}},
        {"id": "call_2", "type": "function", "function": {"name": "second", "arguments": r#"{"y":2}"#}},
    ]}, "finish_reason": "tool_calls"}]});
    let mut decoder = decoder();
    let mut events = decoder.push(&sse(chunk)).events;
    let done = decoder.push(&finished());
    assert!(done.error.as_ref().is_none(), "{:?}", done.error);
    events.extend(done.events);
    let deltas: Vec<(i32, String)> = events
        .iter()
        .filter_map(|event| match &event {
            types::ModelEvent::ToolCallDelta(delta) => {
                Some((delta.index, delta.tool_call_id.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        deltas,
        [(0, "call_1".to_string()), (1, "call_2".to_string())]
    );
    let calls: Vec<(String, String, String)> = events
        .iter()
        .filter_map(|event| match &event {
            types::ModelEvent::ToolCall(call) => {
                Some((call.id.clone(), call.name.clone(), call.arguments.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        calls,
        [
            (
                "call_1".to_string(),
                "first".to_string(),
                r#"{"x":1}"#.to_string()
            ),
            (
                "call_2".to_string(),
                "second".to_string(),
                r#"{"y":2}"#.to_string()
            ),
        ]
    );
}

/// A non-streaming JSON chat completion (vLLM / OpenAI-compatible servers answering one JSON document
/// instead of an SSE stream) decodes through `finish` into its thinking, text and done events, under
/// either reasoning spelling, rather than being refused as an embeddings body.
#[test]
fn a_non_streaming_json_chat_completion_decodes_in_finish() {
    for field in ["reasoning", "reasoning_content"] {
        let mut decoder = decoder();
        let body = json!({"choices": [{"message": {"role": "assistant", field: "step 1", "content": "ok"}, "finish_reason": "stop"}]});
        let pushed = decoder.push(body.to_string().as_bytes());
        assert!(
            pushed.error.as_ref().is_none() && pushed.events.is_empty(),
            "{field}: {:?}",
            pushed.error
        );
        let response = decoder.finish();
        assert!(
            response.error.as_ref().is_none(),
            "{field}: {:?}",
            response.error
        );
        let kinds: Vec<&str> = response
            .events
            .iter()
            .map(|event| match &event {
                types::ModelEvent::ThinkingDelta(_) => "thinkingDelta",
                types::ModelEvent::TextDelta(_) => "textDelta",
                types::ModelEvent::Reasoning(_) => "reasoning",
                types::ModelEvent::Done(_) => "done",
                _ => "other",
            })
            .collect();
        assert_eq!(
            kinds,
            ["thinkingDelta", "textDelta", "reasoning", "done"],
            "{field}"
        );
        let thinking: Vec<&str> = response
            .events
            .iter()
            .filter_map(|event| match &event {
                types::ModelEvent::ThinkingDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let text: Vec<&str> = response
            .events
            .iter()
            .filter_map(|event| match &event {
                types::ModelEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(thinking, ["step 1"], "{field}");
        assert_eq!(text, ["ok"], "{field}");
    }
}
#[test]
fn an_empty_tools_list_omits_the_tools_key_entirely() {
    for tools in [json!([]), json!(null)] {
        let mut value = json!({
            "modelRef": "vllm/qwen3",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": {"tool_choice": "none"},
        });
        if !tools.is_null() {
            value["tools"] = tools;
        }
        let encoded = encode(&request(value), "http://127.0.0.1:8000/v1");
        assert!(encoded.error.as_ref().is_none(), "{:?}", encoded.error);
        let body = body_of(&encoded);
        assert!(body.get("tools").is_none(), "tools omitted: {body}");
        assert!(
            body.get("tool_choice").is_none(),
            "tool_choice omitted: {body}"
        );
        assert!(!body.to_string().contains("\"tools\""), "{body}");
    }
}

#[test]
fn classify_summarizes_html_error_pages_for_openai_chat_and_ollama() {
    let html = concat!(
        "<!DOCTYPE html><html><head><title>503 Service Unavailable</title>",
        "<style>body{color:#222}</style></head>",
        "<body><h1>503 Service Unavailable</h1><p>no_server_available</p></body></html>",
    );
    let headers = [types::Header {
        name: "Content-Type".into(),
        value: "text/html; charset=utf-8".into(),
    }];
    for failure in [
        classify(503, &headers, html.as_bytes()),
        crate::ollama::classify(503, &headers, html.as_bytes()),
    ] {
        assert_eq!(failure.class, "overloaded");
        assert_eq!(failure.kind, types::ErrorKind::ServerError);
        assert_eq!(
            failure.message,
            "HTTP 503 Service Unavailable: no_server_available"
        );
    }

    let gateway_502 = "<html><head><title>502 Bad Gateway</title></head><body><h1>502 Bad Gateway</h1><p>nginx</p></body></html>";
    let bad_gw = classify(502, &[], gateway_502.as_bytes());
    assert_eq!(bad_gw.class, "retryable");
    assert_eq!(bad_gw.kind, types::ErrorKind::ServerError);
    assert_eq!(bad_gw.message, "HTTP 502 Bad Gateway: nginx");

    let plain = classify(502, &[], b"plain upstream error");
    assert_eq!(plain.class, "retryable");
    assert_eq!(plain.message, "plain upstream error");

    // HTML tag stripping for display must not alter legacy classification inputs.
    let split_word = b"<html><body>Con<b>text</b> window exceeded</body></html>";
    let f400 = classify(400, &headers, split_word);
    assert_eq!(f400.class, "terminal");
    assert_eq!(f400.kind, types::ErrorKind::ClientError);
    assert_eq!(
        f400.message,
        "HTTP 400 Bad Request: Context window exceeded"
    );
}

#[test]
fn mistral_content_array_decodes_thinking_and_transition_text_chunks() {
    use crate::test_support::{reasonings, texts, thinking_text};

    let mistral_realm = realm("https://api.mistral.ai/v1").expect("mistral realm");
    let mut d = Decoder::new(&mistral_realm);
    let stream = [
        sse(json!({
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        })),
        sse(json!({
            "choices": [{"index": 0, "delta": {"content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "Plan step 1"}]}
            ]}, "finish_reason": null}]
        })),
        sse(json!({
            "choices": [{"index": 0, "delta": {"content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "."}]},
                {"type": "text", "text": "The file contains"}
            ]}, "finish_reason": null}]
        })),
        sse(json!({
            "choices": [{"index": 0, "delta": {"content": " smoke-token-42."}, "finish_reason": "stop"}],
            "usage": usage_json()
        })),
        finished(),
    ]
    .concat();
    let decoded = d.push(&stream);
    assert!(decoded.error.is_none(), "{:?}", decoded.error);
    assert_eq!(thinking_text(&decoded.events), "Plan step 1.");
    assert_eq!(texts(&decoded.events), "The file contains smoke-token-42.");
    let rs = reasonings(&decoded.events);
    assert_eq!(rs.len(), 1);
    assert_eq!(rs[0].text, "Plan step 1.");
    assert_eq!(rs[0].realm, mistral_realm);
}

#[test]
fn mistral_non_streaming_message_content_array_decodes_thinking_and_text() {
    use crate::test_support::{reasonings, texts, thinking_text};

    let mistral_realm = realm("https://api.mistral.ai/v1").expect("mistral realm");
    let mut d = Decoder::new(&mistral_realm);
    let body = serde_json::to_vec(&json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "check"}]},
                    {"type": "text", "text": "done"}
                ]
            },
            "finish_reason": "stop"
        }]
    }))
    .unwrap();
    let _ = d.push(&body);
    let decoded = d.finish();
    assert!(decoded.error.is_none(), "{:?}", decoded.error);
    assert_eq!(thinking_text(&decoded.events), "check");
    assert_eq!(texts(&decoded.events), "done");
    let rs = reasonings(&decoded.events);
    assert_eq!(rs.len(), 1);
    assert_eq!(rs[0].text, "check");
}

#[test]
fn mistral_encode_folds_replayed_reasoning_into_content_array_without_reasoning_content() {
    let mistral_realm = realm("https://api.mistral.ai/v1").expect("mistral realm");
    let req = request(json!({
        "modelRef": "mistral/mistral-5-flash",
        "tools": [{"name": "read", "inputSchema": r#"{"type":"object"}"#}],
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "read foo"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [{"reasoning": {"text": "call read", "realm": mistral_realm}}],
                "toolCalls": [{"id": "abc123456", "name": "read", "arguments": "{}"}]
            },
            {"kind": "STEP_KIND_TOOL", "toolCallId": "abc123456", "parts": [{"text": "hello"}]},
            {
                "kind": "STEP_KIND_AGENT",
                "parts": [
                    {"reasoning": {"text": "summarize", "realm": mistral_realm}},
                    {"text": "It says hello."}
                ]
            },
            {"kind": "STEP_KIND_USER", "parts": [{"text": "thanks"}]}
        ]
    }));
    let encoded = encode(&req, "https://api.mistral.ai/v1");
    assert!(encoded.error.is_none(), "{:?}", encoded.error);
    let body = body_of(&encoded);
    let msgs = body["messages"].as_array().expect("messages");
    // Assistant with tool_calls and empty text: thinking-only content array, no reasoning_content.
    assert!(msgs[1].get("reasoning_content").is_none(), "{}", msgs[1]);
    assert_eq!(
        msgs[1]["content"],
        json!([{"type": "thinking", "thinking": [{"type": "text", "text": "call read"}]}])
    );
    // Assistant with both thinking and text: thinking part followed by text part.
    assert!(msgs[3].get("reasoning_content").is_none(), "{}", msgs[3]);
    assert_eq!(
        msgs[3]["content"],
        json!([
            {"type": "thinking", "thinking": [{"type": "text", "text": "summarize"}]},
            {"type": "text", "text": "It says hello."}
        ])
    );
    // Non-Mistral provider still uses reasoning_content when tools are present.
    let ds_realm = realm("https://api.deepseek.com/v1").expect("deepseek realm");
    let ds_req = request(json!({
        "modelRef": "deepseek/deepseek-chat",
        "tools": [{"name": "read", "inputSchema": r#"{"type":"object"}"#}],
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [{"reasoning": {"text": "think", "realm": ds_realm}}, {"text": "yo"}]}
        ]
    }));
    let ds_body = body_of(&encode(&ds_req, "https://api.deepseek.com/v1"));
    assert_eq!(
        ds_body["messages"][1]["reasoning_content"].as_str(),
        Some("think")
    );
    assert_eq!(ds_body["messages"][1]["content"].as_str(), Some("yo"));

    // Custom provider pointing at api.mistral.ai also folds; lookalike host does not.
    let custom_mistral = request(json!({
        "modelRef": "custom/mistral-5-flash",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [
                {"reasoning": {"text": "plan", "realm": mistral_realm}},
                {"text": "hello"}
            ]}
        ]
    }));
    let custom_body = body_of(&encode(&custom_mistral, "https://api.mistral.ai/v1"));
    assert!(
        custom_body["messages"][1]
            .get("reasoning_content")
            .is_none()
    );
    assert_eq!(
        custom_body["messages"][1]["content"],
        json!([
            {"type": "thinking", "thinking": [{"type": "text", "text": "plan"}]},
            {"type": "text", "text": "hello"}
        ])
    );

    let lookalike_realm = realm("https://evilmistral.ai/v1").expect("lookalike realm");
    let lookalike = request(json!({
        "modelRef": "custom/mistral-5-flash",
        "steps": [
            {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
            {"kind": "STEP_KIND_AGENT", "parts": [
                {"reasoning": {"text": "plan", "realm": lookalike_realm}},
                {"text": "hello"}
            ]}
        ]
    }));
    let lookalike_body = body_of(&encode(&lookalike, "https://evilmistral.ai/v1"));
    assert_eq!(
        lookalike_body["messages"][1]["reasoning_content"].as_str(),
        Some("plan")
    );
    assert_eq!(
        lookalike_body["messages"][1]["content"].as_str(),
        Some("hello")
    );
}

#[test]
fn mistral_content_array_thinking_enforces_stream_cap() {
    let mut small = capped();
    let chunk = sse(json!({
        "choices": [{
            "index": 0,
            "delta": {
                "content": [{
                    "type": "thinking",
                    "thinking": [{"type": "text", "text": "t".repeat(CAP + 1)}]
                }]
            },
            "finish_reason": null
        }]
    }));
    let resp = small.push(&chunk);
    assert_eq!(
        failure(&resp).message,
        format!("the stream holds more than {CAP} bytes, the most one stream may")
    );
}
