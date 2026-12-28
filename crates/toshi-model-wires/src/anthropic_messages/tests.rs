//! This wire's cases: the request layout, the stream's events, the stop
//! reasons, and the failure classes.

use super::*;

use serde_json::{Value, json};

use crate::openai_chat::CALL_ENTRY_BYTES;
use crate::test_support::{
    body_of, body_text, calls, done_json, done_of, encoded_body, encoded_body_and_headers,
    encoded_with, event_json, event_name, failure, http, kind_json, reasonings, sse, texts,
    thinking_text, usage_of,
};
use crate::types;

const REALM: &str = "anthropic-messages@https://api.anthropic.com";
const BASE: &str = "https://api.anthropic.com";

fn decoder() -> Decoder {
    Decoder::new(REALM)
}

fn push(decoder: &mut Decoder, payloads: &[Value]) -> Vec<types::ModelEvent> {
    let mut events = Vec::new();
    for payload in payloads {
        events.extend(decoder.push(&sse(payload.clone())).events);
    }
    events
}

fn one(payloads: &[Value]) -> Vec<types::ModelEvent> {
    push(&mut decoder(), payloads)
}

/// Citation.start/end: both native shapes cite answer characters, not source-document offsets.
#[test]
fn native_citations_survive_split_sse_without_changing_text() {
    let mut dec = decoder();
    let mut events = Vec::new();
    for frame in [
        json!({"type":"message_start","message":{"role":"assistant"}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"前 "}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"A",
            "citations":[{"type":"char_location","document_index":0,"document_title":"Notes",
                "start_char_index":19,"end_char_index":23,"cited_text":"line"}]}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"citations_delta",
            "citation":{"type":"web_search_result_location","url":"https://example.org/paper",
                "title":"Study\u{1b}","cited_text":"é".repeat(1100)}}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"citations_delta",
            "citation":{"url":"https://example.org/\nwrong"}}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"界"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ] {
        for chunk in sse(frame).chunks(13) {
            let response = dec.push(chunk);
            assert!(response.error.as_ref().is_none());
            events.extend(response.events);
        }
    }
    assert!(dec.finish().error.as_ref().is_none());
    assert_eq!(texts(&events), "前 A界");
    let [doc, web] = dec.citations() else {
        panic!("expected exactly two sources")
    };
    assert_eq!(doc.source.title, "Notes");
    assert_eq!(doc.citation.quoted, "line");
    assert_eq!(web.source.title, "Study");
    assert_eq!(web.source.uri, "https://example.org/paper");
    assert_eq!(web.citation.quoted, "é".repeat(1024));
    for item in [doc, web] {
        assert_eq!(item.citation.source_id, item.source.id);
        assert!(item.source.untrusted && !item.citation.inferred);
        assert_eq!((item.citation.start, item.citation.end), (2, 4));
    }
}

/// Missing, invalid and wrapping indices must not alias an active text block or its citations.
#[test]
fn only_matching_block_events_can_change_a_cited_span() {
    let mut dec = decoder();
    let mut frames = vec![json!({"type":"content_block_start","index":0,
        "content_block":{"type":"text","text":"A"}})];
    for index in [
        None,
        Some(json!(-1)),
        Some(json!("0")),
        Some(json!(4294967296_u64)),
    ] {
        for mut frame in [
            json!({"type":"content_block_start","content_block":{"type":"text","text":"bad"}}),
            json!({"type":"content_block_delta","delta":{"type":"citations_delta",
                "citation":{"url":"https://wrong.example"}}}),
            json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"bad"}}),
            json!({"type":"content_block_stop"}),
        ] {
            if let Some(value) = &index {
                frame["index"] = value.clone();
            }
            frames.push(frame);
        }
    }
    frames.extend([
        json!({"type":"content_block_delta","index":0,"delta":{"type":"citations_delta",
            "citation":{"url":"https://right.example"}}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"wrong block"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"界"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    assert_eq!(texts(&push(&mut dec, &frames)), "A界");
    let [item] = dec.citations() else {
        panic!("expected only the valid citation")
    };
    assert_eq!(item.source.uri, "https://right.example");
    assert_eq!((item.citation.start, item.citation.end), (0, 2));
}

/// An overlapping text start must not steal a citation or suppress the original continuation.
#[test]
fn mismatched_text_start_preserves_the_open_citation_span() {
    let mut dec = decoder();
    let events = push(
        &mut dec,
        &[
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"A",
            "citations":[{"url":"https://original.example"}]}}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"wrong",
            "citations":[{"url":"https://wrong.example"}]}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"B"}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"C"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
            json!({"type":"message_stop"}),
        ],
    );
    assert_eq!(texts(&events), "ABC");
    let [item] = dec.citations() else {
        panic!("expected only the original citation")
    };
    assert_eq!(item.source.uri, "https://original.example");
    assert_eq!((item.citation.start, item.citation.end), (0, 3));
}

/// Part.citations: bounded, pass-relative attribution events precede Done, even across blocks.
#[test]
fn emits_only_valid_bounded_native_attributions() {
    let mut frames = vec![
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"前"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"é"}}),
    ];
    for citation in [
        json!({}),
        json!({"document_index":-1}),
        json!({"url":"a".repeat(2049)}),
        json!({"document_index":1,"document_title":"Notes","cited_text":"界".repeat(2000)}),
    ]
    .into_iter()
    .chain((0..80).map(|i| json!({"url":format!("https://example.org/{i}")})))
    {
        frames.push(json!({"type":"content_block_delta","index":1,
            "delta":{"type":"citations_delta","citation":citation}}));
    }
    frames.extend([
        json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"界"}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    let events = one(&frames);
    assert_eq!(texts(&events), "前é界");
    let refs = &events[3..events.len() - 1];
    assert_eq!(event_name(events.last().unwrap()), "done");
    assert_eq!(refs.len(), 64);
    for item in refs {
        let wire = event_json(item);
        let a = &wire["attribution"];
        assert_eq!(a["citation"]["sourceId"], a["source"]["id"]);
        assert_eq!(a["citation"]["start"], 1);
        assert_eq!(a["citation"]["end"], 3);
    }
    let doc = event_json(&refs[0]);
    assert_eq!(doc["attribution"]["source"]["id"], "Document 2");
    assert_eq!(doc["attribution"]["citation"]["quoted"], "界".repeat(1024));
}

/// A stream of text: usage at the start, two deltas, the stop reason, and the end mark.
fn text_stream() -> Vec<Value> {
    vec![
        json!({"type":"message_start","message":{"usage":{"input_tokens":10,"cache_creation_input_tokens":3,"cache_read_input_tokens":4,"output_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":7}}),
        json!({"type":"message_stop"}),
    ]
}

/// The request is POST {base}/v1/messages, carries the API version, and no credentials.
#[test]
fn the_request_is_a_messages_call_with_the_version_and_no_auth_header() {
    let encoded = encoded_with(
        json!({"modelRef":"acme/claude-sonnet-4","steps":[{"kind":"STEP_KIND_USER","parts":[{"text":"hi"}]}]}),
        BASE,
        encode,
    );
    let http = http(&encoded);
    assert_eq!(http.method, "POST");
    assert_eq!(http.url, "https://api.anthropic.com/v1/messages");
    let header = |name: &str| {
        http.headers
            .iter()
            .find(|header| header.name == name)
            .map(|header| header.value.as_str())
    };
    assert_eq!(header("content-type"), Some("application/json"));
    assert_eq!(header("accept"), Some("text/event-stream"));
    assert_eq!(header("anthropic-version"), Some(ANTHROPIC_VERSION));
    assert!(
        http.headers
            .iter()
            .all(|header| !header.name.contains("authorization")),
        "the caller adds credentials"
    );
    let body = body_of(&encoded);
    assert_eq!(body["stream"], json!(true));
    assert_eq!(body["model"], json!("claude-sonnet-4"));
    assert_eq!(body["max_tokens"], json!(DEFAULT_MAX_TOKENS));
    assert_eq!(body["messages"][0]["role"], json!("user"));
    assert_eq!(body["messages"][0]["content"][0]["text"], json!("hi"));
}

/// The endpoint appends /v1/messages once.
#[test]
fn the_endpoint_appends_v1_messages_once() {
    assert_eq!(endpoint(BASE), "https://api.anthropic.com/v1/messages");
    assert_eq!(
        endpoint("https://api.anthropic.com/v1/messages"),
        "https://api.anthropic.com/v1/messages"
    );
    let encoded = encoded_with(
        json!({"modelRef":"a/m"}),
        "https://api.anthropic.com/",
        encode,
    );
    assert_eq!(http(&encoded).url, "https://api.anthropic.com/v1/messages");
}

/// A base_url with no http or https origin is an encode error, not a panic.
#[test]
fn a_base_url_with_no_origin_is_an_encode_error() {
    let encoded = encoded_with(json!({"modelRef":"a/m"}), "ftp://example.com", encode);
    assert!(encoded.request.as_ref().is_none());
    assert!(
        encoded
            .error
            .as_ref()
            .expect("an error")
            .message
            .contains("base_url")
    );
}

/// The stable blocks are the system array, its last block the cache's end, and the turn-local
/// notes follow the conversation uncached.
#[test]
fn stable_blocks_are_the_system_array_and_volatile_blocks_the_last_user_turn() {
    let encoded = encoded_with(
        json!({
            "modelRef":"a/m",
            "blocks":[
                {"id":"base","order":0,"content":"system one"},
                {"id":"sys","order":1,"content":"system two"},
                {"id":"note","order":9,"cache":"CACHE_CLASS_VOLATILE","content":"note"}
            ],
            "steps":[{"kind":"STEP_KIND_USER","parts":[{"text":"hi"}]}]
        }),
        BASE,
        encode,
    );
    let body = body_of(&encoded);
    let system = body["system"].as_array().expect("system blocks");
    assert_eq!(system.len(), 2);
    assert_eq!(system[0]["text"], json!("system one"));
    assert!(system[0].get("cache_control").is_none());
    assert_eq!(system[1]["cache_control"], json!({"type":"ephemeral"}));
    // The note is a user turn too, so it joins the user turn before it: the roles alternate.
    let messages = body["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), 1, "{messages:?}");
    assert_eq!(messages[0]["role"], json!("user"));
    let blocks = messages[0]["content"].as_array().expect("blocks");
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0]["text"], json!("hi"));
    assert_eq!(
        blocks[0]["cache_control"],
        json!({"type":"ephemeral"}),
        "the last block before the notes"
    );
    assert_eq!(blocks[1]["text"], json!("note"));
    assert!(
        blocks[1].get("cache_control").is_none(),
        "the notes are never cached"
    );
}

/// Four breakpoints at most (system, tools, and the conversation's penultimate and tail messages),
/// never on a thinking block.
#[test]
fn the_request_carries_at_most_four_cache_breakpoints_and_never_on_thinking() {
    let encoded = encoded_with(
        json!({
            "modelRef":"a/m",
            "blocks":[{"id":"sys","order":0,"content":"system"}],
            "tools":[{"name":"exec","inputSchema":r#"{"type":"object","properties":{}}"#}],
            "steps":[
                {"kind":"STEP_KIND_USER","parts":[{"text":"hi"}]},
                {"kind":"STEP_KIND_AGENT","parts":[
                    {"reasoning":{"text":"why","realm":REALM,"opaque":"c2ln"}},
                    {"text":"hello"}
                ]}
            ]
        }),
        BASE,
        encode,
    );
    let text = body_text(&encoded);
    // Two cacheable messages: system + tools + penultimate ("hi") + tail ("hello") = 4, the limit.
    assert_eq!(text.matches("cache_control").count(), 4, "{text}");
    let body = body_of(&encoded);
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"],
        json!({"type":"ephemeral"}),
        "the penultimate message carries the second conversation breakpoint"
    );
    let blocks = body["messages"][1]["content"].as_array().expect("blocks");
    assert!(
        blocks[0].get("cache_control").is_none(),
        "the thinking block carries no breakpoint"
    );
    assert_eq!(blocks[1]["cache_control"], json!({"type":"ephemeral"}));
    const { assert!(MAX_CACHE_BREAKPOINTS >= 4) };
}

/// Every `cache_control` in `value`, with whether the block carrying it is a thinking block.
fn cache_breakpoints(value: &Value, found: &mut Vec<bool>) {
    match value {
        Value::Object(map) => {
            if map.contains_key("cache_control") {
                let kind = map.get("type").and_then(Value::as_str).unwrap_or_default();
                found.push(matches!(kind, "thinking" | "redacted_thinking"));
            }
            map.values().for_each(|v| cache_breakpoints(v, found));
        }
        Value::Array(items) => items.iter().for_each(|v| cache_breakpoints(v, found)),
        _ => {}
    }
}

/// A multi-turn conversation carries the conversation's tail and penultimate breakpoints, four in
/// all, none on a thinking block, and the turn-local notes stay uncached; automatic caching still
/// puts exactly one top-level breakpoint and none per block.
#[test]
fn a_multi_turn_request_marks_the_penultimate_and_tail_messages_within_four_breakpoints() {
    let request = |settings: Value| {
        json!({
            "modelRef":"a/m",
            "blocks":[
                {"id":"sys","order":0,"content":"system"},
                {"id":"note","order":9,"cache":"CACHE_CLASS_VOLATILE","content":"Date: today"}
            ],
            "tools":[{"name":"exec","inputSchema":r#"{"type":"object","properties":{}}"#}],
            "steps":[
                {"kind":"STEP_KIND_USER","parts":[{"text":"turn 1"}]},
                {"kind":"STEP_KIND_AGENT","parts":[
                    {"reasoning":{"text":"why 1","realm":REALM,"opaque":"c2lnLTE="}},
                    {"text":"answer 1"}
                ]},
                {"kind":"STEP_KIND_USER","parts":[{"text":"turn 2"}]},
                {
                    "kind":"STEP_KIND_AGENT",
                    "parts":[{"reasoning":{"text":"why 2","realm":REALM,"opaque":"c2lnLTI="}}],
                    "toolCalls":[{"id":"c1","name":"exec","arguments":"{\"command\":\"ls\"}"}]
                },
                {"kind":"STEP_KIND_TOOL","toolCallId":"c1","parts":[{"text":"ok"}]}
            ],
            "settings": settings
        })
    };
    let body = encoded_body(request(json!({})), BASE, encode);
    let mut found = Vec::new();
    cache_breakpoints(&body, &mut found);
    assert_eq!(found.len(), MAX_CACHE_BREAKPOINTS, "{body}");
    assert!(
        found.iter().all(|thinking| !thinking),
        "never on thinking: {body}"
    );

    let messages = body["messages"].as_array().expect("messages");
    let marked: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            m["content"]
                .as_array()
                .is_some_and(|blocks| blocks.iter().any(|b| b.get("cache_control").is_some()))
        })
        .map(|(at, _)| at)
        .collect();
    assert_eq!(marked.len(), 2, "tail and penultimate: {body}");
    let tail = &messages[marked[1]]["content"];
    let tail_block = tail
        .as_array()
        .and_then(|blocks| blocks.iter().find(|b| b.get("cache_control").is_some()))
        .expect("the tail breakpoint");
    assert_eq!(tail_block["type"], json!("tool_result"), "{body}");
    let penultimate = messages[marked[0]]["content"]
        .as_array()
        .and_then(|blocks| blocks.iter().find(|b| b.get("cache_control").is_some()))
        .expect("the penultimate breakpoint");
    assert_eq!(penultimate["type"], json!("tool_use"), "{body}");
    let notes = messages
        .iter()
        .flat_map(|m| m["content"].as_array().into_iter().flatten())
        .find(|b| b["text"] == json!("Date: today"))
        .expect("the notes block");
    assert!(
        notes.get("cache_control").is_none(),
        "the notes are never cached"
    );

    let automatic = encoded_body(request(json!({"automatic_caching": true})), BASE, encode);
    let mut found = Vec::new();
    cache_breakpoints(&automatic, &mut found);
    assert_eq!(
        found.len(),
        1,
        "automatic caching is one top-level breakpoint: {automatic}"
    );
    assert!(automatic.get("cache_control").is_some());
}

/// Without a request-level thinking config, turn 1 (nothing replayed) and turn 2 (a replayed
/// thinking block) send the same `thinking` member and `anthropic-beta` header, so the prompt
/// cache survives; no `thinking` object is ever sent without its `type`. With an adaptive config
/// both turns carry the same prefix binding.
#[test]
fn turn_one_and_turn_two_send_the_same_thinking_config_and_betas() {
    let turn_one = |settings: Value| {
        json!({
            "modelRef":"anthropic/claude-sonnet-4-5",
            "steps":[{"kind":"STEP_KIND_USER","parts":[{"text":"turn 1"}]}],
            "settings": settings
        })
    };
    let turn_two = |settings: Value| {
        json!({
            "modelRef":"anthropic/claude-sonnet-4-5",
            "steps":[
                {"kind":"STEP_KIND_USER","parts":[{"text":"turn 1"}]},
                {"kind":"STEP_KIND_AGENT","parts":[
                    {"reasoning":{"text":"why","realm":REALM,"opaque":"c2lnLTE="}},
                    {"text":"answer 1"}
                ]},
                {"kind":"STEP_KIND_USER","parts":[{"text":"turn 2"}]}
            ],
            "settings": settings
        })
    };
    let betas = |encoded: &types::EncodeResponse| {
        http(encoded)
            .headers
            .iter()
            .filter(|h| h.name == "anthropic-beta")
            .map(|h| h.value.clone())
            .collect::<Vec<_>>()
    };
    for settings in [json!({}), json!({"thinking": {"type": "adaptive"}})] {
        let one = encoded_with(turn_one(settings.clone()), BASE, encode);
        let two = encoded_with(turn_two(settings.clone()), BASE, encode);
        let (one_body, two_body) = (body_of(&one), body_of(&two));
        assert_eq!(
            one_body.get("thinking"),
            two_body.get("thinking"),
            "{settings}"
        );
        assert_eq!(betas(&one), betas(&two), "{settings}");
        for body in [&one_body, &two_body] {
            if let Some(thinking) = body.get("thinking") {
                assert!(
                    thinking["type"].is_string(),
                    "thinking without a type: {body}"
                );
            }
        }
    }

    let none = encoded_with(turn_two(json!({})), BASE, encode);
    let none_body = body_of(&none);
    assert_eq!(
        none_body["messages"][1]["content"][0]["type"],
        json!("thinking"),
        "turn 2 replays a thinking block: {none_body}"
    );
    assert!(none_body.get("thinking").is_none());
    assert!(
        betas(&none)
            .iter()
            .all(|value| !value.contains(replay::ANTHROPIC_THINKING_BINDING_BETA)),
        "no binding beta without a thinking config"
    );
    let adaptive = encoded_with(
        turn_two(json!({"thinking": {"type": "adaptive"}})),
        BASE,
        encode,
    );
    let adaptive_body = body_of(&adaptive);
    assert_eq!(adaptive_body["thinking"]["type"], json!("adaptive"));
    assert_eq!(
        adaptive_body["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        json!("drop_block")
    );
    assert!(
        betas(&adaptive)
            .iter()
            .any(|value| value.contains(replay::ANTHROPIC_THINKING_BINDING_BETA))
    );
}

/// The tool's schema goes in as it was written, the last tool after all of them.
#[test]
fn tools_are_written_after_every_other_member_and_the_last_one_is_cached() {
    let encoded = encoded_with(
        json!({
            "modelRef":"a/m",
            "tools":[
                {"name":"exec","description":"run","inputSchema":r#"{"type":"object","properties":{"command":{"type":"string"}}}"#},
                {"name":"read","inputSchema":r#"{"type":"object","properties":{}}"#}
            ]
        }),
        BASE,
        encode,
    );
    let body = body_of(&encoded);
    let tools = body["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0]["name"], json!("exec"));
    assert_eq!(tools[0]["description"], json!("run"));
    assert_eq!(
        tools[0]["input_schema"]["properties"]["command"]["type"],
        json!("string")
    );
    assert!(tools[0].get("cache_control").is_none());
    assert_eq!(tools[1]["cache_control"], json!({"type":"ephemeral"}));
    let text = body_text(&encoded);
    assert!(text.contains(r#""tools":[{"name":"exec""#), "{text}");
    assert!(text.ends_with("]}"), "the tools go last");
    assert!(!body["tools"][0]["input_schema"].is_null());
}

/// Max_tokens takes the settings, then the default; temperature and top_p pass through.
#[test]
fn max_tokens_comes_from_the_settings_before_the_default() {
    let body =
        |settings: Value| encoded_body(json!({"modelRef":"a/m","settings":settings}), BASE, encode);
    for (settings, expected) in [
        (json!({"max_tokens": 64}), 64),
        (json!({"max_output_tokens": 32}), 32),
        (json!({"max_tokens": 64, "max_output_tokens": 32}), 64),
    ] {
        assert_eq!(body(settings)["max_tokens"], json!(expected));
    }
    let defaults = body(json!({"temperature": 0.2, "top_p": 0.9}));
    assert_eq!(defaults["max_tokens"], json!(DEFAULT_MAX_TOKENS));
    assert_eq!(defaults["temperature"], json!(0.2));
    assert_eq!(defaults["top_p"], json!(0.9));
}

/// Thinking false says so in the body; unset leaves the field out.
#[test]
fn thinking_false_is_sent_as_disabled() {
    let off = encoded_body(
        json!({"modelRef":"a/m","settings":{"thinking": false}}),
        BASE,
        encode,
    );
    assert_eq!(off["thinking"], json!({"type":"disabled"}));
    let unset = encoded_body(json!({"modelRef":"a/m"}), BASE, encode);
    assert!(unset.get("thinking").is_none());
}

/// An assistant turn is its thinking and redacted thinking, its text, and its tool_use blocks, and
/// only this realm's reasoning replays.
#[test]
fn an_assistant_turn_replays_thinking_text_and_tool_use_blocks() {
    let encoded = encoded_with(
        json!({
            "modelRef":"a/m",
            "steps":[
                {"kind":"STEP_KIND_USER","parts":[{"text":"run it"}]},
                {"kind":"STEP_KIND_AGENT","parts":[
                    {"reasoning":{"text":"because","realm":REALM,"opaque":"c2lnbmF0dXJl"}},
                    {"reasoning":{"text":"foreign","realm":"openai-chat@https://api.deepseek.com","opaque":"b3BhcXVl"}},
                    {"reasoning":{"text":"","realm":REALM,"opaque":"cmVkYWN0ZWQ="}},
                    {"text":"running"}
                ],"toolCalls":[
                    {"id":"toolu_1","name":"exec","arguments":r#"{"command":"ls"}"#},
                    {"id":"toolu_2","name":"read","arguments":""}
                ]}
            ]
        }),
        BASE,
        encode,
    );
    let body = body_of(&encoded);
    let assistant = &body["messages"][1];
    assert_eq!(assistant["role"], json!("assistant"));
    let blocks = assistant["content"].as_array().expect("blocks");
    assert_eq!(blocks.len(), 5, "{blocks:?}");
    assert_eq!(blocks[0]["type"], json!("thinking"));
    assert_eq!(blocks[0]["thinking"], json!("because"));
    assert_eq!(
        blocks[0]["signature"],
        json!("signature"),
        "opaque's JSON form is base64 of the signature"
    );
    assert_eq!(blocks[1]["type"], json!("redacted_thinking"));
    assert_eq!(blocks[1]["data"], json!("redacted"));
    assert_eq!(blocks[2]["type"], json!("text"));
    assert_eq!(blocks[2]["text"], json!("running"));
    assert_eq!(blocks[3]["type"], json!("tool_use"));
    assert_eq!(blocks[3]["id"], json!("toolu_1"));
    assert_eq!(blocks[3]["name"], json!("exec"));
    assert_eq!(blocks[3]["input"], json!({"command":"ls"}));
    assert_eq!(blocks[4]["id"], json!("toolu_2"));
    assert_eq!(blocks[4]["input"], json!({}));
}

/// Tool results are user turns with tool_result blocks, and consecutive same-role steps merge.
#[test]
fn tool_results_merge_into_one_user_turn_with_their_ids() {
    let body = encoded_body(
        json!({
            "modelRef":"a/m",
            "steps":[
                {"kind":"STEP_KIND_USER","parts":[{"text":"go"}]},
                {"kind":"STEP_KIND_AGENT","parts":[{"text":"ok"}],"toolCalls":[
                    {"id":"t1","name":"exec","arguments":"{}"},
                    {"id":"t2","name":"exec","arguments":"{}"}
                ]},
                {"kind":"STEP_KIND_TOOL","toolCallId":"t1","parts":[{"text":"one"}]},
                {"kind":"STEP_KIND_TOOL","toolCallId":"t2","parts":[{"text":"two"}]},
                {"kind":"STEP_KIND_USER","parts":[{"text":"now what"}]}
            ]
        }),
        BASE,
        encode,
    );
    let messages = body["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), 3, "{messages:?}");
    assert_eq!(messages[2]["role"], json!("user"));
    let blocks = messages[2]["content"].as_array().expect("blocks");
    assert_eq!(blocks.len(), 3);
    assert_eq!(blocks[0]["type"], json!("tool_result"));
    assert_eq!(blocks[0]["tool_use_id"], json!("t1"));
    assert_eq!(blocks[0]["content"], json!("one"));
    assert_eq!(blocks[1]["tool_use_id"], json!("t2"));
    assert_eq!(blocks[2]["text"], json!("now what"));
}

/// Text deltas, the cumulative usage and the stop reason of one message.
#[test]
fn a_text_stream_decodes_deltas_usage_and_the_stop_reason() {
    let events = one(&text_stream());
    assert_eq!(texts(&events), "Hello");
    let usage = usage_of(&events).expect("a usage event");
    assert_eq!(
        usage.prompt_tokens, 17,
        "input plus the cache's read and write"
    );
    assert_eq!(usage.completion_tokens, 7);
    assert_eq!(usage.cached_tokens, 4);
    assert_eq!(usage.cache_write_tokens, 3);
    assert_eq!(
        done_json(&events)["done"]["stopReason"],
        json!("STOP_REASON_END_TURN")
    );
}

/// An event split across pushes completes when its last byte arrives.
#[test]
fn a_chunk_split_across_pushes_completes_the_event() {
    let stream: Vec<u8> = text_stream()
        .iter()
        .flat_map(|payload| sse(payload.clone()))
        .collect();
    let mut decoder = decoder();
    let mut events = Vec::new();
    for chunk in stream.chunks(7) {
        events.extend(decoder.push(chunk).events);
    }
    assert_eq!(texts(&events), "Hello");
    assert!(done_of(&events).is_some());
}

/// A tool_use block's input_json_delta events reassemble its arguments text.
#[test]
fn tool_use_input_deltas_reassemble_the_arguments() {
    let events = one(&[
        json!({"type":"message_start","message":{"usage":{"input_tokens":5,"output_tokens":1}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec","input":{}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":r#"{"comm"#}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":r#"and":"ls"}"#}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}),
        json!({"type":"message_stop"}),
    ]);
    let deltas: Vec<Value> = events
        .iter()
        .filter(|event| event_name(event) == "toolCallDelta")
        .map(event_json)
        .collect();
    assert_eq!(deltas.len(), 3, "{deltas:?}");
    assert_eq!(deltas[0]["toolCallDelta"]["toolCallId"], json!("toolu_1"));
    assert_eq!(deltas[0]["toolCallDelta"]["name"], json!("exec"));
    assert_eq!(deltas[1]["toolCallDelta"]["inputDelta"], json!(r#"{"comm"#));
    let calls = calls(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "toolu_1");
    assert_eq!(calls[0].name, "exec");
    assert_eq!(calls[0].arguments, r#"{"command":"ls"}"#);
    assert_eq!(
        done_json(&events)["done"]["stopReason"],
        json!("STOP_REASON_END_TURN")
    );
}

/// Valid tool calls emit on their content_block_stop, before later blocks and message_stop.
#[test]
fn valid_tool_calls_emit_on_block_stop_before_message_stop() {
    let mut dec = decoder();
    let started = push(
        &mut dec,
        &[
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":r#"{"command":"ls"}"#}}),
        ],
    );
    assert!(
        calls(&started).is_empty(),
        "no complete call before block_stop"
    );
    let at_stop_0 = push(&mut dec, &[json!({"type":"content_block_stop","index":0})]);
    let first = calls(&at_stop_0);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].id, "toolu_1");
    assert_eq!(first[0].name, "exec");
    assert_eq!(first[0].arguments, r#"{"command":"ls"}"#);
    let streaming_1 = push(
        &mut dec,
        &[
            json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_2","name":"read","input":{}}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":r#"{"path":"a.txt"}"#}}),
        ],
    );
    assert!(
        calls(&streaming_1).is_empty(),
        "second call not complete yet"
    );
    let at_stop_1 = push(&mut dec, &[json!({"type":"content_block_stop","index":1})]);
    let second = calls(&at_stop_1);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].id, "toolu_2");
    assert_eq!(second[0].arguments, r#"{"path":"a.txt"}"#);
    push(
        &mut dec,
        &[json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}})],
    );
    let at_message_stop = dec.push(&sse(json!({"type":"message_stop"})));
    assert!(at_message_stop.error.as_ref().is_none());
    assert!(
        calls(&at_message_stop.events).is_empty(),
        "no duplicate call at message_stop"
    );
    assert_eq!(
        done_json(&at_message_stop.events)["done"]["stopReason"],
        json!("STOP_REASON_END_TURN")
    );
}

/// Invalid or non-object tool arguments stay for final_events: dropped under max_tokens,
/// a malformed response otherwise, and never emitted at block_stop.
#[test]
fn invalid_tool_arguments_are_not_emitted_on_block_stop() {
    let run = |arguments: &str, stop_reason: &str| {
        let mut dec = decoder();
        push(
            &mut dec,
            &[
                json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec","input":{}}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":arguments}}),
            ],
        );
        let at_stop = push(&mut dec, &[json!({"type":"content_block_stop","index":0})]);
        push(
            &mut dec,
            &[json!({"type":"message_delta","delta":{"stop_reason":stop_reason}})],
        );
        let fin = dec.push(&sse(json!({"type":"message_stop"})));
        (at_stop, fin)
    };
    let (at_stop, fin) = run(r#"{"command":"#, "max_tokens");
    assert!(
        calls(&at_stop).is_empty(),
        "truncated call not emitted at block_stop"
    );
    assert!(
        fin.error.as_ref().is_none(),
        "truncated call dropped cleanly under max_tokens"
    );
    assert!(calls(&fin.events).is_empty());
    assert_eq!(
        done_json(&fin.events)["done"]["stopReason"],
        json!("STOP_REASON_MAX_TOKENS")
    );
    let (at_stop, fin) = run(r#"{"command":"#, "tool_use");
    assert!(calls(&at_stop).is_empty());
    assert_eq!(
        kind_json(failure(&fin)),
        json!("ERROR_KIND_MALFORMED_RESPONSE")
    );
    assert_eq!(failure(&fin).message, "a tool call's arguments aren't JSON");
    let (at_stop, fin) = run("[1,2]", "end_turn");
    assert!(
        calls(&at_stop).is_empty(),
        "non-object call not emitted at block_stop"
    );
    assert_eq!(
        kind_json(failure(&fin)),
        json!("ERROR_KIND_MALFORMED_RESPONSE")
    );
    assert_eq!(
        failure(&fin).message,
        "a tool call's input isn't a JSON object"
    );
}

/// A `null` input is not a call with no arguments: it must never run as `{}`.
#[test]
fn null_tool_arguments_are_refused_not_run_as_an_empty_object() {
    let mut dec = decoder();
    push(
        &mut dec,
        &[
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"null"}}),
        ],
    );
    let at_stop = push(&mut dec, &[json!({"type":"content_block_stop","index":0})]);
    assert!(calls(&at_stop).is_empty(), "not emitted at block_stop");
    push(
        &mut dec,
        &[json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}})],
    );
    let fin = dec.push(&sse(json!({"type":"message_stop"})));
    assert!(calls(&fin.events).is_empty());
    assert_eq!(
        kind_json(failure(&fin)),
        json!("ERROR_KIND_MALFORMED_RESPONSE")
    );
    assert_eq!(
        failure(&fin).message,
        "a tool call's input isn't a JSON object"
    );
}

/// A valid first call emits on its block_stop; a truncated second call under max_tokens
/// is not emitted and drops cleanly, so the stream ends with exactly one call.
#[test]
fn valid_then_truncated_under_max_tokens_emits_only_the_valid_call() {
    let mut dec = decoder();
    push(
        &mut dec,
        &[
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":r#"{"command":"ls"}"#}}),
        ],
    );
    let at_stop_0 = push(&mut dec, &[json!({"type":"content_block_stop","index":0})]);
    assert_eq!(calls(&at_stop_0).len(), 1);
    assert_eq!(calls(&at_stop_0)[0].id, "toolu_1");
    push(
        &mut dec,
        &[
            json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_2","name":"read","input":{}}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":r#"{"path":"#}}),
        ],
    );
    let at_stop_1 = push(&mut dec, &[json!({"type":"content_block_stop","index":1})]);
    assert!(
        calls(&at_stop_1).is_empty(),
        "truncated second call not emitted at block_stop"
    );
    push(
        &mut dec,
        &[json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"}})],
    );
    let fin = dec.push(&sse(json!({"type":"message_stop"})));
    assert!(fin.error.as_ref().is_none());
    assert!(
        calls(&fin.events).is_empty(),
        "no duplicate or truncated call at message_stop"
    );
    assert_eq!(
        done_json(&fin.events)["done"]["stopReason"],
        json!("STOP_REASON_MAX_TOKENS")
    );
}
/// A thinking block's deltas and signature are one reasoning event, realm and all.
#[test]
fn thinking_and_its_signature_become_one_reasoning_event() {
    let events = one(&[
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"abc"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    assert_eq!(thinking_text(&events), "hmm");
    let reasonings = reasonings(&events);
    assert_eq!(reasonings.len(), 1);
    assert_eq!(reasonings[0].text, "hmm");
    assert_eq!(reasonings[0].realm, REALM);
    assert_eq!(reasonings[0].opaque, b"abc".to_vec());
}

/// A redacted thinking block is a reasoning event with no text and its data in opaque.
#[test]
fn a_redacted_thinking_block_carries_its_data() {
    let events = one(&[
        json!({"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"cmVk"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    let reasonings = reasonings(&events);
    assert_eq!(reasonings.len(), 1);
    assert_eq!(reasonings[0].text, "");
    assert_eq!(reasonings[0].opaque, b"cmVk".to_vec());
}

/// A signature and redacted data the stream sent replay on the next request exactly as sent: the
/// decoder's reasoning, carried as an assistant step, encodes back to the provider's own strings.
#[test]
fn a_streamed_signature_and_redacted_data_replay_as_the_provider_sent_them() {
    let events = one(&[
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"abc+/="}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"cmVk"}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ]);
    let parts: Vec<Value> = reasonings(&events)
            .into_iter()
            .map(|reasoning| json!({"reasoning": serde_json::to_value(reasoning).expect("a reasoning part")}))
            .collect();
    let body = encoded_body(
        json!({"modelRef":"a/m","steps":[
            {"kind":"STEP_KIND_USER","parts":[{"text":"go"}]},
            {"kind":"STEP_KIND_AGENT","parts":parts}
        ]}),
        BASE,
        encode,
    );
    let blocks = body["messages"][1]["content"].as_array().expect("blocks");
    assert_eq!(blocks[0]["signature"], json!("abc+/="));
    assert_eq!(blocks[1]["data"], json!("cmVk"));
}

/// Opaque that doesn't decode back to a UTF-8 string isn't replayed; its harmless twin, the same part
/// with base64 of a string, is.
#[test]
fn opaque_that_is_not_base64_of_a_string_does_not_replay() {
    let step = |opaque: &str| {
        json!({"modelRef":"a/m","steps":[
            {"kind":"STEP_KIND_USER","parts":[{"text":"go"}]},
            {"kind":"STEP_KIND_AGENT","parts":[
                {"reasoning":{"text":"t","realm":REALM,"opaque":opaque}},
                {"text":"ok"}
            ]}
        ]})
    };
    assert_eq!(base64_decode("//8="), Some(vec![0xff, 0xff]));
    assert_eq!(replayed("//8="), None, "0xff 0xff isn't UTF-8");
    assert_eq!(base64_decode("a"), None);
    let dropped = encoded_body(step("//8="), BASE, encode);
    let kinds: Vec<&Value> = dropped["messages"][1]["content"]
        .as_array()
        .expect("blocks")
        .iter()
        .map(|b| &b["type"])
        .collect();
    assert_eq!(
        kinds,
        [&json!("text")],
        "the thinking block whose opaque doesn't decode is left out"
    );
    let twin = encoded_body(step("YWJj"), BASE, encode);
    assert_eq!(twin["messages"][1]["content"][0]["signature"], json!("abc"));
}

/// Usage is cumulative, so the last value of each field is the one handed on.
#[test]
fn the_last_usage_value_wins() {
    let events = one(&[
        json!({"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":4}}}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":12,"output_tokens":20,"cache_creation_input_tokens":2}}),
        json!({"type":"message_stop"}),
    ]);
    let usage = usage_of(&events).expect("a usage event");
    assert_eq!(
        usage.prompt_tokens, 18,
        "12 input plus 4 read plus 2 written"
    );
    assert_eq!(usage.completion_tokens, 20);
    assert_eq!(usage.cached_tokens, 4);
    assert_eq!(usage.cache_write_tokens, 2);
}

/// A ping and an event kind this wire doesn't know change nothing.
#[test]
fn unknown_events_and_pings_are_tolerated() {
    let mut payloads = vec![
        json!({"type":"ping"}),
        json!({"type":"some_future_event","at":1}),
    ];
    payloads.extend(text_stream());
    let events = one(&payloads);
    assert_eq!(texts(&events), "Hello");
    assert!(done_of(&events).is_some());
}

/// A mid-stream error event is a failure classified by its error.type.
#[test]
fn a_stream_cut_at_any_byte_decodes_the_same_events_as_the_whole_stream() {
    let stream: Vec<u8> = [
            json!({"type":"message_start","message":{"usage":{"input_tokens":3}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hel"}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
            json!({"type":"message_stop"}),
        ]
        .into_iter()
        .flat_map(sse)
        .collect();
    let decode = |chunks: Vec<&[u8]>| {
        let mut decoder = decoder();
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(decoder.push(chunk).events);
        }
        events
    };
    let whole = decode(vec![&stream]);
    assert_eq!(texts(&whole), "hello");
    for cut in 0..stream.len() {
        assert_eq!(
            decode(vec![&stream[..cut], &stream[cut..]]),
            whole,
            "cut at {cut}"
        );
    }
}

#[test]
fn a_mid_stream_error_event_is_classified_by_its_type() {
    let cases: [(Value, &str, &str, Option<&str>); 2] = [
        (
            json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}),
            "overloaded",
            "Overloaded",
            Some("ERROR_KIND_SERVER_ERROR"),
        ),
        (
            json!({"type":"error","error":{"type":"something_new"}}),
            "retryable",
            "the error type something_new",
            None,
        ),
    ];
    for (payload, class, message, kind) in cases {
        let mut decoder = decoder();
        let response = decoder.push(&sse(payload));
        assert_eq!(failure(&response).failure_class, class);
        assert_eq!(failure(&response).message, message);
        if let Some(kind) = kind {
            assert_eq!(kind_json(failure(&response)), json!(kind));
        }
    }
}

/// A stream that ends without message_stop is a dropped stream, retryable.
#[test]
fn a_cut_stream_is_a_dropped_stream() {
    let mut decoder = decoder();
    decoder.push(&sse(
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}),
    ));
    let response = decoder.finish();
    assert_eq!(failure(&response).failure_class, "retryable");
    assert!(failure(&response).retryable);
    assert_eq!(
        kind_json(failure(&response)),
        json!("ERROR_KIND_DISCONNECTED")
    );
    assert!(
        failure(&response).message.contains("message_stop"),
        "{}",
        failure(&response).message
    );
}

/// A stream past its cap fails naming the cap, and holds no more.
#[test]
fn a_stream_past_its_cap_fails() {
    let mut decoder = Decoder::with_max(REALM, 64);
    let over = decoder.push(&[b"data: ".to_vec(), vec![b'x'; 128]].concat());
    assert_eq!(failure(&over).failure_class, "retryable");
    assert!(failure(&over).retryable);
    assert_eq!(
        failure(&over).message,
        "the stream holds more than 64 bytes, the most one stream may"
    );
}

/// A tool call's argument bytes count once toward the cap: a stream whose arguments bring it exactly to
/// its cap goes on, and its twin with a cap one byte smaller fails.
#[test]
fn a_tool_calls_arguments_count_once_toward_the_cap() {
    let start = json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec","input":{}}});
    let arguments = "x".repeat(1000);
    let delta = json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":arguments}});
    let mut probe = decoder();
    push(&mut probe, std::slice::from_ref(&start));
    let base = probe.held();
    assert_eq!(base, CALL_ENTRY_BYTES + "toolu_1".len() + "exec".len());
    push(&mut probe, std::slice::from_ref(&delta));
    assert_eq!(
        probe.held(),
        base + arguments.len(),
        "each argument byte counts once"
    );

    let run = |max: usize| {
        let mut decoder = Decoder::with_max(REALM, max);
        assert!(decoder.push(&sse(start.clone())).error.as_ref().is_none());
        decoder.push(&sse(delta.clone()))
    };
    let delta_json = delta.to_string();
    assert!(
        run(base + delta_json.len()).error.as_ref().is_none(),
        "at the cap, the stream goes on"
    );
    assert_eq!(
        failure(&run(base + delta_json.len() - 1)).failure_class,
        "retryable"
    );
}

/// A delta and its block_stop in the same chunk: the cap is enforced before block_stop
/// releases the call's bytes, so an oversized call fails instead of being emitted.
#[test]
fn an_oversized_call_in_the_same_chunk_as_its_block_stop_fails_without_a_tool_call() {
    let start = json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"exec","input":{}}});
    let arguments = format!("{{\"command\":\"{}\"}}", "x".repeat(64));
    let delta = json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":arguments}});
    let mut probe = decoder();
    push(&mut probe, std::slice::from_ref(&start));
    let base = probe.held();

    let mut dec = Decoder::with_max(REALM, base + arguments.len() - 1);
    assert!(dec.push(&sse(start)).error.as_ref().is_none());
    let chunk: Vec<u8> = [
        sse(delta),
        sse(json!({"type":"content_block_stop","index":0})),
    ]
    .concat();
    let response = dec.push(&chunk);
    assert_eq!(
        kind_json(failure(&response)),
        json!("ERROR_KIND_MALFORMED_RESPONSE")
    );
    assert!(calls(&response.events).is_empty(), "no ToolCall is emitted");
}

/// Each provider stop reason ends as its neutral one.
#[test]
fn every_stop_reason_ends_as_its_neutral_one() {
    let stop_reason = |stop: &str| {
        done_json(&one(&[
            json!({"type":"message_delta","delta":{"stop_reason":stop}}),
            json!({"type":"message_stop"}),
        ]))["done"]["stopReason"]
            .clone()
    };
    for stop in ["end_turn", "stop_sequence", "tool_use"] {
        assert_eq!(stop_reason(stop), json!("STOP_REASON_END_TURN"), "{stop}");
    }
    for stop in ["max_tokens", "model_context_window_exceeded", "pause_turn"] {
        assert_eq!(stop_reason(stop), json!("STOP_REASON_MAX_TOKENS"), "{stop}");
    }

    let mut decoder = decoder();
    decoder.push(&sse(
        json!({"type":"message_delta","delta":{"stop_reason":"mystery"}}),
    ));
    let response = decoder.push(&sse(json!({"type":"message_stop"})));
    assert_eq!(failure(&response).failure_class, "retryable");
    assert_eq!(
        kind_json(failure(&response)),
        json!("ERROR_KIND_MALFORMED_RESPONSE")
    );
    assert_eq!(failure(&response).message, "the stop_reason mystery");
}

/// A refusal is the model's answer, its own class, never terminal.
#[test]
fn a_refusal_is_a_refusal_failure_and_not_terminal() {
    let mut decoder = decoder();
    decoder.push(&sse(
        json!({"type":"message_delta","delta":{"stop_reason":"refusal"}}),
    ));
    let response = decoder.push(&sse(json!({"type":"message_stop"})));
    assert_eq!(failure(&response).failure_class, "refusal");
    assert_ne!(failure(&response).failure_class, "terminal");
    assert!(
        response.events.is_empty(),
        "a refusal hands on no done event"
    );
}

/// The refusal case's harmless twin: the same stream ending end_turn is no failure at all.
#[test]
fn the_same_stream_ending_end_turn_is_no_failure() {
    let mut decoder = decoder();
    decoder.push(&sse(
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
    ));
    let response = decoder.push(&sse(json!({"type":"message_stop"})));
    assert!(response.error.as_ref().is_none());
    assert_eq!(
        done_json(&response.events)["done"]["stopReason"],
        json!("STOP_REASON_END_TURN")
    );
}

/// HTTP failures take the class the status and error.type name.
#[test]
fn http_failures_are_classified_by_status_and_error_type() {
    let cases: &[(u32, Option<&str>, &str)] = &[
        (400, Some("invalid_request_error"), "terminal"),
        (400, None, "terminal"),
        (401, Some("authentication_error"), "auth"),
        (402, None, "quota"),
        (403, Some("permission_error"), "auth"),
        (404, Some("not_found_error"), "unavailable"),
        (413, Some("request_too_large"), "terminal"),
        (429, Some("rate_limit_error"), "rate_limited"),
        (429, None, "rate_limited"),
        (500, Some("api_error"), "retryable"),
        (504, None, "retryable"),
        (529, Some("overloaded_error"), "overloaded"),
    ];
    for (status, kind, class) in cases {
        let body = match kind {
            Some(kind) => json!({"type":"error","error":{"type":kind,"message":"no"}}),
            None => json!({}),
        };
        let body = serde_json::to_vec(&body).expect("a JSON body");
        let failure = classify(*status, &[], &body);
        assert_eq!(failure.class, *class, "{status} {kind:?}");
    }
}

/// A 400 that says the context ran out is overflow, not terminal; a missing retry-after is no wait.
#[test]
fn a_context_overflow_is_overflow_and_a_missing_wait_is_zero() {
    let body = json!({"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 300000 tokens over the window"}});
    let failure = classify(400, &[], &serde_json::to_vec(&body).expect("a JSON body"));
    assert_eq!(failure.class, "overflow");
    assert_eq!(
        serde_json::to_value(&failure).expect("a failure")["kind"],
        json!("ERROR_KIND_CONTEXT_TOO_LONG")
    );
    assert_eq!(failure.retry_after_ms, 0);
}

/// The provider's retry-after becomes the wait in milliseconds, and a 429 may send none.
#[test]
fn a_retry_after_header_becomes_the_wait_in_milliseconds() {
    let headers = vec![types::Header {
        name: "retry-after".to_string(),
        value: "7".to_string(),
    }];
    let body = serde_json::to_vec(&json!({"type":"error","error":{"type":"rate_limit_error"}}))
        .expect("a JSON body");
    assert_eq!(classify(429, &headers, &body).retry_after_ms, 7000);
    assert_eq!(classify(429, &[], &body).retry_after_ms, 0);
}

/// The wire keeps one decoder per stream, tags its reasoning with the base_url's realm, and drops
/// a stream at its end.
#[test]
fn the_wire_keeps_one_decoder_per_stream_and_drops_it_at_the_end() {
    let wire = AnthropicMessages::default();
    let call = |stream: &str, chunk: Vec<u8>, end: bool| types::DecodeRequest {
        stream: stream.to_string(),
        chunk,
        base_url: BASE.to_string(),
        end,
    };
    let first = wire
            .decode(
                call(
                    "s1",
                    sse(json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}})),
                    false,
                ),
            )
            .expect("a decode");
    assert!(first.events.is_empty());
    wire.decode(
            call("s1", sse(json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hm"}})), false),
        )
        .expect("a decode");
    wire.decode(
        call(
            "s1",
            sse(json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}})),
            false,
        ),
    )
    .expect("a decode");
    let stop = wire
        .decode(call(
            "s1",
            sse(json!({"type":"content_block_stop","index":0})),
            false,
        ))
        .expect("a decode");
    let reasonings = reasonings(&stop.events);
    assert_eq!(reasonings.len(), 1);
    assert_eq!(reasonings[0].text, "hm");
    assert_eq!(reasonings[0].realm, REALM);

    // Another stream keeps its own state.
    let other = wire
            .decode(
                call("s2", sse(json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"b"}})), false),
            )
            .expect("a decode");
    assert_eq!(texts(&other.events), "b");

    // Its end finishes s1, which never reached message_stop: a dropped stream, and s1 goes.
    let end = wire.decode(call("s1", Vec::new(), true)).expect("a finish");
    assert_eq!(failure(&end).failure_class, "retryable");
    // s2 is still open after s1's end: a further delta continues its stream.
    let more = wire.decode(
        call("s2", sse(json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"c"}})), false),
    )
    .expect("a decode");
    assert_eq!(texts(&more.events), "c");
}

#[test]
fn endpoint_handles_root_v1_and_full_messages_paths() {
    assert_eq!(
        endpoint("https://api.anthropic.com"),
        "https://api.anthropic.com/v1/messages"
    );
    assert_eq!(
        endpoint("https://api.minimax.io/anthropic/v1"),
        "https://api.minimax.io/anthropic/v1/messages"
    );
    assert_eq!(
        endpoint("https://api.anthropic.com/v1/messages"),
        "https://api.anthropic.com/v1/messages"
    );
}

#[test]
fn effort_setting_maps_to_thinking_budgets_and_clamps_max_tokens() {
    let off = encoded_body(
        json!({"modelRef": "a/m", "settings": {"effort": "off"}}),
        BASE,
        encode,
    );
    assert_eq!(off["thinking"], json!({"type": "disabled"}));
    assert_eq!(off["max_tokens"], json!(DEFAULT_MAX_TOKENS));

    for (level, budget) in [
        ("minimal", 2048),
        ("low", 2048),
        ("medium", 8192),
        ("high", 16384),
        ("max", 32768),
        ("xhigh", 32768),
        ("HIGH", 16384),
    ] {
        let (body, headers) = encoded_body_and_headers(
            json!({"modelRef": "a/m", "settings": {"effort": level, "temperature": 0.5, "top_p": 0.9}}),
            BASE,
            encode,
        );
        assert_eq!(body["thinking"]["type"], json!("enabled"), "{level}");
        assert_eq!(body["thinking"]["budget_tokens"], json!(budget), "{level}");
        assert_eq!(
            body["thinking"]["block_binding"]["prefix_mismatch_behavior"],
            json!("drop_block"),
            "{level}"
        );
        assert_eq!(
            body["max_tokens"],
            json!(budget + 8192),
            "{level}: raises default max_tokens"
        );
        assert!(
            body.get("temperature").is_none(),
            "{level}: omits temperature under effort thinking"
        );
        assert!(
            body.get("top_p").is_none(),
            "{level}: omits top_p under effort thinking"
        );
        assert!(
            headers.iter().any(|(name, value)| name == "anthropic-beta"
                && value == replay::ANTHROPIC_THINKING_BINDING_BETA),
            "{level}: enables thinking prefix binding beta"
        );
    }

    // Explicit max_tokens clamps budget to max_tokens - 1024; below 1024 disables/omits thinking.
    // An explicit thinking setting takes precedence over effort (boolean true emits a valid
    // enabled thinking object, never a bare block_binding), and model_max_output_tokens caps
    // raised max_tokens, clamping budget_tokens for smaller models.
    let cases: [(Value, Option<i64>, Option<Value>); 5] = [
        (
            json!({"effort": "high", "max_tokens": 4096}),
            Some(4096),
            Some(json!(3072)),
        ),
        (
            json!({"effort": "high", "max_tokens": 1500}),
            Some(1500),
            None,
        ),
        (
            json!({"effort": "high", "thinking": {"type": "enabled", "budget_tokens": 5000}}),
            None,
            Some(json!(5000)),
        ),
        (json!({"thinking": true}), None, Some(json!(8192))),
        (
            json!({"effort": "max", "model_max_output_tokens": 4096}),
            Some(4096),
            Some(json!(3072)),
        ),
    ];
    for (settings, max_tokens, budget) in cases {
        let body = encoded_body(
            json!({"modelRef": "a/m", "settings": settings}),
            BASE,
            encode,
        );
        if let Some(max_tokens) = max_tokens {
            assert_eq!(body["max_tokens"], json!(max_tokens));
        }
        match budget {
            Some(budget) => {
                assert_eq!(body["thinking"]["type"], json!("enabled"));
                assert_eq!(body["thinking"]["budget_tokens"], budget);
            }
            None => assert!(
                body.get("thinking").is_none(),
                "budget below 1024 is omitted"
            ),
        }
    }
}

#[test]
fn mark_last_cacheable_walks_past_thinking_only_tail() {
    let mut messages = vec![
        json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "first" },
                { "type": "text", "text": "second" }
            ]
        }),
        json!({
            "role": "assistant",
            "content": [
                { "type": "thinking", "thinking": "hmm", "signature": "sig1" },
                { "type": "redacted_thinking", "data": "opaque" }
            ]
        }),
    ];
    mark_last_cacheable_message(&mut messages);
    assert!(messages[1]["content"][0].get("cache_control").is_none());
    assert!(messages[1]["content"][1].get("cache_control").is_none());
    assert!(messages[0]["content"][0].get("cache_control").is_none());
    assert_eq!(
        messages[0]["content"][1]["cache_control"],
        json!({ "type": "ephemeral" })
    );
}

#[test]
fn tool_spec_joins_description_and_guidance() {
    let both: Value = serde_json::from_str(&tool_spec(
            &json!({ "name": "read", "description": "Read a file.", "guidance": "Prefer line ranges." }),
            false,
        ))
        .unwrap();
    assert_eq!(
        both["description"],
        json!("Read a file.\n\nPrefer line ranges.")
    );

    let only_guidance: Value = serde_json::from_str(&tool_spec(
        &json!({ "name": "read", "guidance": "Prefer line ranges." }),
        false,
    ))
    .unwrap();
    assert_eq!(only_guidance["description"], json!("Prefer line ranges."));

    let only_desc: Value = serde_json::from_str(&tool_spec(
        &json!({ "name": "read", "description": "Read a file." }),
        false,
    ))
    .unwrap();
    assert_eq!(only_desc["description"], json!("Read a file."));
}

#[test]
fn cache_retention_supports_1h_ttl_and_none_and_bedrock_downgrade() {
    let base_req = |settings: Value| {
        json!({
            "modelRef": "anthropic/claude-sonnet-4-5",
            "blocks": [{"id": "sys", "order": 0, "content": "system"}],
            "tools": [{"name": "read", "inputSchema": r#"{"type":"object","properties":{}}"#}],
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": settings,
        })
    };

    // 1h TTL sets ttl: "1h" on all 3 breakpoints and adds extended-cache-ttl beta header.
    let long = encoded_with(base_req(json!({"cache_retention": "long"})), BASE, encode);
    let long_body = body_of(&long);
    for control in [
        &long_body["system"][0]["cache_control"],
        &long_body["tools"][0]["cache_control"],
        &long_body["messages"][0]["content"][0]["cache_control"],
    ] {
        assert_eq!(control, &json!({"type": "ephemeral", "ttl": "1h"}));
    }
    assert!(
        http(&long)
            .headers
            .iter()
            .any(|h| h.name == "anthropic-beta"
                && h.value.contains(replay::ANTHROPIC_EXTENDED_CACHE_TTL_BETA))
    );

    // cacheRetention: "none" omits all cache_control markers and extended TTL beta.
    let none = encoded_with(base_req(json!({"cacheRetention": "none"})), BASE, encode);
    let none_text = body_text(&none);
    assert!(
        !none_text.contains("cache_control"),
        "none must emit zero cache_control: {none_text}"
    );
    assert!(
        http(&none)
            .headers
            .iter()
            .all(|h| h.name != "anthropic-beta")
    );

    // Legacy Bedrock Claude 3.5 downgrades 1h TTL cleanly to 5m ephemeral.
    let legacy = encoded_with(
        json!({
            "modelRef": "bedrock/claude-3-5-sonnet",
            "blocks": [{"id": "sys", "order": 0, "content": "system"}],
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": {"cache_retention": "long"},
        }),
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        encode,
    );
    let legacy_body = body_of(&legacy);
    assert_eq!(
        legacy_body["system"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
}

#[test]
fn tool_choice_none_encodes_with_tools_and_omits_without_tools() {
    let with_tools = encoded_body(
        json!({
            "modelRef": "anthropic/claude-sonnet-4-5",
            "tools": [{"name": "read", "inputSchema": r#"{"type":"object","properties":{}}"#}],
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "wrap up"}]}],
            "settings": {"tool_choice": "none"},
        }),
        BASE,
        encode,
    );
    assert_eq!(with_tools["tool_choice"], json!({"type": "none"}));
    assert_eq!(with_tools["tools"].as_array().unwrap().len(), 1);

    let without_tools = encoded_body(
        json!({
            "modelRef": "anthropic/claude-sonnet-4-5",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": {"tool_choice": "none"},
        }),
        BASE,
        encode,
    );
    assert!(without_tools.get("tool_choice").is_none());
}

#[test]
fn gateway_aware_breakpoints_suppress_tail_for_gemini_only() {
    // Claude through OpenRouter retains its conversation-tail breakpoint; Gemini does not.
    for (model_ref, tail) in [
        ("openrouter/google/gemini-2.5-pro", None),
        (
            "openrouter/anthropic/claude-sonnet-4-5",
            Some(json!({"type": "ephemeral"})),
        ),
    ] {
        let body = encoded_body(
            json!({"modelRef": model_ref, "blocks": [{"id": "sys", "order": 0, "content": "system"}], "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}]}),
            "https://openrouter.ai/api/v1",
            encode,
        );
        match tail {
            Some(expected) => assert_eq!(
                body["messages"][0]["content"][0]["cache_control"], expected,
                "{model_ref}"
            ),
            None => {
                assert_eq!(
                    body["system"][0]["cache_control"],
                    json!({"type": "ephemeral"})
                );
                assert!(
                    body["messages"][0]["content"][0]
                        .get("cache_control")
                        .is_none(),
                    "Gemini through gateway must not carry a conversation-tail breakpoint"
                );
            }
        }
    }
}

#[test]
fn inline_tools_placeholder_and_mid_conversation_output_config_preserve_prefix() {
    let resp = encoded_with(
        json!({
            "modelRef": "anthropic/claude-sonnet-4-5",
            "blocks": [{"id": "sys", "order": 0, "content": "system"}],
            "tools": [{"name": "read", "inputSchema": r#"{"type":"object","properties":{}}"#}],
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "settings": {
                "inline_tools": true,
                "tool_updates": [
                    {"op": "add", "tool": {"name": "search", "description": "find", "inputSchema": r#"{"type":"object","properties":{}}"#}},
                    {"op": "remove", "name": "legacy"}
                ],
                "mid_conversation_output_config": true,
                "base_effort": "medium",
                "effort": "high"
            }
        }),
        BASE,
        encode,
    );
    let body = body_of(&resp);
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(
        tools[1]["name"],
        json!(replay::DEFERRED_TOOL_PLACEHOLDER_NAME)
    );
    assert_eq!(tools[1]["defer_loading"], json!(true));
    // Anthropic refuses `cache_control` on a `defer_loading: true` tool with HTTP 400: the
    // breakpoint goes on the last non-deferred tool instead.
    assert!(tools[1].get("cache_control").is_none(), "{body}");
    assert_eq!(tools[0]["cache_control"], json!({"type": "ephemeral"}));

    // Top-level output_config & thinking stay frozen at base_effort ("medium" -> 8192).
    assert_eq!(body["output_config"], json!({"effort": "medium"}));
    assert_eq!(body["thinking"]["budget_tokens"], json!(8192));

    // Inline tool updates appear in messages, followed by mid-conversation system output_config.
    let messages = body["messages"].as_array().unwrap();
    let user_blocks = messages[0]["content"].as_array().unwrap();
    assert!(
        user_blocks
            .iter()
            .any(|b| b["type"] == "tool_addition" && b["tool"]["name"] == "search")
    );
    assert!(
        user_blocks
            .iter()
            .any(|b| b["type"] == "tool_removal" && b["tool_name"] == "legacy")
    );
    let sys_msg = messages.last().unwrap();
    assert_eq!(sys_msg["role"], json!("system"));
    assert_eq!(sys_msg["content"], json!([]));
    assert_eq!(sys_msg["output_config"], json!({"effort": "high"}));

    let beta = http(&resp)
        .headers
        .iter()
        .find(|h| h.name == "anthropic-beta")
        .expect("anthropic-beta header");
    assert!(
        beta.value.contains(replay::ANTHROPIC_INLINE_TOOLS_BETA),
        "{beta:?}"
    );
    assert!(
        beta.value
            .contains(replay::ANTHROPIC_MID_CONVERSATION_OUTPUT_CONFIG_BETA),
        "{beta:?}"
    );
}

fn strip_cache_control(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("cache_control");
            map.values_mut().for_each(strip_cache_control);
        }
        Value::Array(items) => items.iter_mut().for_each(strip_cache_control),
        _ => {}
    }
}

fn anchored_tool_updates_request(steps: Value, update: Value) -> Value {
    json!({
        "modelRef": "anthropic/claude-sonnet-4-5",
        "blocks": [{"id": "sys", "order": 0, "content": "system"}],
        "tools": [{"name": "read", "inputSchema": r#"{"type":"object","properties":{}}"#}],
        "steps": steps,
        "settings": { "inline_tools": true, "tool_updates": [update] }
    })
}

fn search_tool_update(after_step_id: Option<&str>) -> Value {
    let mut update = json!({
        "type": "tool_addition",
        "tool": {"name": "search", "description": "find", "inputSchema": r#"{"type":"object","properties":{}}"#}
    });
    if let Some(id) = after_step_id {
        update["after_step_id"] = json!(id);
    }
    update
}

#[test]
fn anchored_tool_addition_keeps_prefix_byte_identical_across_turns() {
    let s1 = json!({"id": "s1", "kind": "STEP_KIND_USER", "parts": [{"text": "go"}]});
    let a1 = json!({"id": "a1", "kind": "STEP_KIND_AGENT", "toolCalls": [{"id": "c1", "name": "read", "arguments": "{}"}]});
    let s2 = json!({"id": "s2", "kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "done"}]});
    let s3 = json!({"id": "s3", "kind": "STEP_KIND_AGENT", "parts": [{"text": "ok"}]});
    let s4 = json!({"id": "s4", "kind": "STEP_KIND_USER", "parts": [{"text": "next"}]});
    let update = search_tool_update(Some("s2"));

    let turn1 = encoded_body(
        anchored_tool_updates_request(json!([s1, a1, s2]), update.clone()),
        BASE,
        encode,
    );
    let turn2 = encoded_body(
        anchored_tool_updates_request(json!([s1, a1, s2, s3, s4]), update),
        BASE,
        encode,
    );

    assert_eq!(turn1["tools"], turn2["tools"]);
    assert_eq!(turn1["system"], turn2["system"]);

    let prefix = |body: &Value| {
        let mut messages = Value::Array(body["messages"].as_array().unwrap()[..3].to_vec());
        strip_cache_control(&mut messages);
        serde_json::to_string(&messages).unwrap()
    };
    assert_eq!(prefix(&turn1), prefix(&turn2));

    // The addition rides in the tool-result message at s2, not after s4.
    let messages = turn2["messages"].as_array().unwrap();
    let anchored = messages[2]["content"].as_array().unwrap();
    assert_eq!(anchored[0]["type"], json!("tool_result"));
    assert_eq!(anchored[1]["type"], json!("tool_addition"));
    assert_eq!(anchored[1]["tool"]["name"], json!("search"));
    let tail = messages.last().unwrap()["content"].as_array().unwrap();
    assert!(tail.iter().all(|b| b["type"] != "tool_addition"));
}

#[test]
fn anchored_tool_addition_follows_all_parallel_tool_results() {
    let s1 = json!({"id": "s1", "kind": "STEP_KIND_USER", "parts": [{"text": "go"}]});
    let a1 = json!({"id": "a1", "kind": "STEP_KIND_AGENT", "toolCalls": [
        {"id": "c1", "name": "tool_search", "arguments": "{}"},
        {"id": "c2", "name": "file_read", "arguments": "{}"}
    ]});
    let s2 = json!({"id": "s2", "kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "found"}]});
    let s3 = json!({"id": "s3", "kind": "STEP_KIND_TOOL", "toolCallId": "c2", "parts": [{"text": "contents"}]});
    let s4 = json!({"id": "s4", "kind": "STEP_KIND_AGENT", "parts": [{"text": "ok"}]});
    let s5 = json!({"id": "s5", "kind": "STEP_KIND_USER", "parts": [{"text": "next"}]});
    let s6 = json!({"id": "s6", "kind": "STEP_KIND_AGENT", "parts": [{"text": "sure"}]});
    let update = search_tool_update(Some("s2"));

    let turn1 = encoded_body(
        anchored_tool_updates_request(json!([s1, a1, s2, s3, s4]), update.clone()),
        BASE,
        encode,
    );
    let turn2 = encoded_body(
        anchored_tool_updates_request(json!([s1, a1, s2, s3, s4, s5, s6]), update),
        BASE,
        encode,
    );

    let wave = |body: &Value| {
        let mut message = body["messages"].as_array().unwrap()[2].clone();
        strip_cache_control(&mut message);
        message
    };
    let wave1 = wave(&turn1);
    let blocks = wave1["content"].as_array().unwrap();
    let types: Vec<&str> = blocks.iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["tool_result", "tool_result", "tool_addition"]);
    assert_eq!(blocks[0]["tool_use_id"], json!("c1"));
    assert_eq!(blocks[1]["tool_use_id"], json!("c2"));

    assert_eq!(turn1["tools"], turn2["tools"]);
    assert_eq!(turn1["system"], turn2["system"]);
    assert_eq!(wave1, wave(&turn2));
}

#[test]
fn unanchored_or_unknown_anchor_tool_addition_falls_back_to_tail() {
    let steps = json!([
        {"id": "s1", "kind": "STEP_KIND_USER", "parts": [{"text": "go"}]},
        {"id": "s2", "kind": "STEP_KIND_AGENT", "parts": [{"text": "ok"}]},
        {"id": "s3", "kind": "STEP_KIND_USER", "parts": [{"text": "next"}]}
    ]);
    for after in [None, Some("compacted-away")] {
        let body = encoded_body(
            anchored_tool_updates_request(steps.clone(), search_tool_update(after)),
            BASE,
            encode,
        );
        let messages = body["messages"].as_array().unwrap();
        // Tail user message holds the last user step followed by the addition, then the cache breakpoint.
        let tail = messages.last().unwrap();
        assert_eq!(tail["role"], json!("user"), "{after:?}");
        let blocks = tail["content"].as_array().unwrap();
        let last = blocks.last().unwrap();
        assert_eq!(last["type"], json!("tool_addition"), "{after:?}");
        assert_eq!(
            last["cache_control"],
            json!({"type": "ephemeral"}),
            "{after:?}"
        );
        assert_eq!(blocks[0]["text"], json!("next"), "{after:?}");
        // The assistant message in the middle carries no addition.
        assert!(
            messages[1]["content"]
                .as_array()
                .unwrap()
                .iter()
                .all(|b| b["type"] != "tool_addition")
        );
        assert!(body["tools"].as_array().unwrap().len() == 2);
    }
}

#[test]
fn error_tool_result_splits_images_into_trailing_user_blocks_while_ok_keeps_inline() {
    let body = encoded_body(
        json!({
            "modelRef": "anthropic/claude-sonnet-4-5",
            "steps": [
                {"kind": "STEP_KIND_USER", "parts": [{"text": "check"}]},
                {"kind": "STEP_KIND_AGENT", "toolCalls": [
                    {"id": "c_err", "name": "shot", "arguments": "{}"},
                    {"id": "c_ok", "name": "shot", "arguments": "{}"}
                ]},
                {
                    "kind": "STEP_KIND_TOOL",
                    "toolCallId": "c_err",
                    "status": "TASK_STATE_FAILED",
                    "parts": [
                        {"text": "screenshot failed"},
                        {"image": {"mediaType": "image/png", "data": "AQI="}}
                    ]
                },
                {
                    "kind": "STEP_KIND_TOOL",
                    "toolCallId": "c_ok",
                    "status": "TASK_STATE_SUCCEEDED",
                    "parts": [
                        {"text": "ok"},
                        {"image": {"mediaType": "image/png", "data": "AwQ="}}
                    ]
                }
            ]
        }),
        BASE,
        encode,
    );
    let user_blocks = body["messages"][2]["content"].as_array().unwrap();
    // Both tool_result blocks come first, then hoisted error image label + image block.
    assert_eq!(user_blocks.len(), 4, "{user_blocks:?}");
    assert_eq!(user_blocks[0]["type"], json!("tool_result"));
    assert_eq!(user_blocks[0]["tool_use_id"], json!("c_err"));
    assert_eq!(user_blocks[0]["is_error"], json!(true));
    assert_eq!(user_blocks[0]["content"], json!("screenshot failed"));

    assert_eq!(user_blocks[1]["type"], json!("tool_result"));
    assert_eq!(user_blocks[1]["tool_use_id"], json!("c_ok"));
    assert!(user_blocks[1].get("is_error").is_none());
    let ok_content = user_blocks[1]["content"].as_array().unwrap();
    assert_eq!(ok_content[1]["type"], json!("image"));
    assert_eq!(ok_content[1]["source"]["data"], json!("AwQ="));

    assert_eq!(user_blocks[2]["type"], json!("text"));
    assert_eq!(
        user_blocks[2]["text"],
        json!("[image from failed tool call c_err]")
    );
    assert_eq!(user_blocks[3]["type"], json!("image"));
    assert_eq!(user_blocks[3]["source"]["media_type"], json!("image/png"));
    assert_eq!(user_blocks[3]["source"]["data"], json!("AQI="));
}

#[test]
fn classify_summarizes_html_error_pages_and_preserves_status_classes() {
    let html_503 = concat!(
        "<!DOCTYPE html><html><head><title>503 Service Unavailable</title>",
        "<style>body{background:#fff}</style></head>",
        "<body><h1>503 Service Unavailable</h1><p>no_server_available</p></body></html>",
    );
    let ct = [types::Header {
        name: "Content-Type".into(),
        value: "text/html; charset=utf-8".into(),
    }];
    let f503 = classify(503, &ct, html_503.as_bytes());
    assert_eq!(f503.class, "retryable");
    assert_eq!(f503.kind, types::ErrorKind::ServerError);
    assert_eq!(
        f503.message,
        "HTTP 503 Service Unavailable: no_server_available"
    );

    let html_529 =
        "<html><head><title>Overloaded</title></head><body><p>Try again later</p></body></html>";
    let f529 = classify(529, &ct, html_529.as_bytes());
    assert_eq!(f529.class, "overloaded");
    assert_eq!(f529.kind, types::ErrorKind::ServerError);
    assert_eq!(f529.message, "HTTP 529 Overloaded: Try again later");

    let html_504 = "<html><head><title>504 Gateway Time-out</title></head><body><p>upstream timeout</p></body></html>";
    let f504 = classify(504, &[], html_504.as_bytes());
    assert_eq!(f504.class, "retryable");
    assert_eq!(f504.kind, types::ErrorKind::Timeout);
    assert_eq!(f504.message, "HTTP 504 Gateway Timeout: upstream timeout");

    let long_html = format!(
        "<!DOCTYPE html><html><body><p>{}</p></body></html>",
        "x".repeat(400)
    );
    let long = classify(502, &ct, long_html.as_bytes());
    assert_eq!(long.message.chars().count(), 300);
    assert!(long.message.ends_with('…'));
}

#[test]
fn native_web_search_encode_opts_in_preserves_cache_and_suppresses_duplicates() {
    let tool_read = json!({"name": "read", "description": "Read file", "inputSchema": r#"{"type":"object","properties":{}}"#});
    let tool_ws = json!({"name": "web_search", "description": "Local search", "inputSchema": r#"{"type":"object","properties":{}}"#});
    let base_req = |tools: Value, settings: Value| {
        json!({
            "modelRef": "anthropic/claude-sonnet-4",
            "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            "tools": tools,
            "settings": settings,
        })
    };

    // Disabled by default, false, and {"enabled": false} -> zero web_search_20250305 injection.
    for off in [
        json!({}),
        json!({"web_search": false}),
        json!({"web_search": {"enabled": false}}),
    ] {
        let body = body_of(&encoded_with(
            base_req(json!([tool_read]), off),
            BASE,
            encode,
        ));
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], json!("read"));
    }

    // Enabled via `true` with no function tools -> standalone server tool, no cache_control attached.
    let standalone = body_of(&encoded_with(
        base_req(json!([]), json!({"web_search": true})),
        BASE,
        encode,
    ));
    assert_eq!(
        standalone["tools"],
        json!([{"type": "web_search_20250305", "name": "web_search"}])
    );

    // Enabled alongside function tools + inline_tools deferred placeholder -> cache_control
    // stays strictly on the last non-deferred function tool (never placeholder or web_search).
    let with_tools = body_of(&encoded_with(
        base_req(
            json!([tool_read]),
            json!({
                "inline_tools": true,
                "web_search": {
                    "enabled": true,
                    "allowed_domains": ["docs.rs", "crates.io"],
                    "blocked_domains": ["ignored.invalid"],
                    "max_uses": 50
                }
            }),
        ),
        BASE,
        encode,
    ));
    let tools = with_tools["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 3);
    assert_eq!(tools[0]["name"], json!("read"));
    assert_eq!(tools[0]["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(tools[1]["defer_loading"], json!(true));
    assert!(tools[1].get("cache_control").is_none());
    assert_eq!(
        tools[2],
        json!({
            "type": "web_search_20250305",
            "name": "web_search",
            "allowed_domains": ["docs.rs", "crates.io"],
            "max_uses": 20
        })
    );
    assert!(tools[2].get("cache_control").is_none());

    // blocked_domains emitted when allowed_domains is absent.
    let blocked_only = body_of(&encoded_with(
        base_req(
            json!([]),
            json!({"web_search": {"enabled": true, "blocked_domains": ["bad.invalid"]}}),
        ),
        BASE,
        encode,
    ));
    assert_eq!(
        blocked_only["tools"],
        json!([{"type": "web_search_20250305", "name": "web_search", "blocked_domains": ["bad.invalid"]}])
    );

    // Suppressed when function tool "web_search" is already present.
    let suppressed = body_of(&encoded_with(
        base_req(json!([tool_read, tool_ws]), json!({"web_search": true})),
        BASE,
        encode,
    ));
    let tools = suppressed["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert!(tools.iter().all(|t| t.get("type").is_none()));
}

#[test]
fn native_web_search_decode_handles_server_tool_use_results_and_citations() {
    let mut dec = decoder();
    let payloads = [
        json!({"type": "message_start", "message": {"usage": {"input_tokens": 12, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Checking. "}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"query\":\"rust edition\"}"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2, "content_block": {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{"type": "web_search_result", "url": "https://doc.rust-lang.org", "title": "Rust"}]}}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": "", "citations": []}}),
        json!({"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "Rust 2024 is stable."}}),
        json!({"type": "content_block_delta", "index": 3, "delta": {"type": "citations_delta", "citation": {"type": "web_search_result_location", "url": "https://doc.rust-lang.org"}}}),
        json!({"type": "content_block_stop", "index": 3}),
        // A real client tool_use in the same turn still decodes properly.
        json!({"type": "content_block_start", "index": 4, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}}}),
        json!({"type": "content_block_delta", "index": 4, "delta": {"type": "input_json_delta", "partial_json": "{\"path\":\"Cargo.toml\"}"}}),
        json!({"type": "content_block_stop", "index": 4}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 18, "server_tool_use": {"web_search_requests": 1}}}),
        json!({"type": "message_stop"}),
    ];
    let mut events = Vec::new();
    for p in payloads {
        let resp = dec.push(&sse(p));
        assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
        events.extend(resp.events);
    }
    let fin = dec.finish();
    assert!(fin.error.as_ref().is_none(), "{:?}", fin.error);

    assert_eq!(texts(&events), "Checking. Rust 2024 is stable.");
    let tool_calls = calls(&events);
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].name, "read");
    assert_eq!(tool_calls[0].id, "toolu_1");
    assert_eq!(
        done_of(&events).map(|d| d.stop_reason),
        Some(types::StopReason::EndTurn)
    );
    assert_eq!(usage_of(&events).expect("usage").completion_tokens, 18);
}

#[test]
fn whitespace_only_assistant_text_is_never_a_block_or_a_message() {
    let messages = |agent: serde_json::Value| {
        let request = serde_json::json!({
            "modelRef": "anthropic/claude-opus-4-7",
            "steps": [
                {"kind": "STEP_KIND_USER", "parts": [{"text": "run"}]},
                agent,
                {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "ok"}]},
                {"kind": "STEP_KIND_USER", "parts": [{"text": "steer"}]}
            ]
        });
        let body = crate::test_support::encoded_body(request, "https://api.anthropic.com", encode);
        body["messages"].as_array().unwrap().clone()
    };
    let call = serde_json::json!([{"id": "c1", "name": "exec", "arguments": "{}"}]);
    let blank = messages(
        serde_json::json!({"kind": "STEP_KIND_AGENT", "parts": [{"text": "   \n"}], "toolCalls": call}),
    );
    let kinds: Vec<_> = blank[1]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["type"].clone())
        .collect();
    assert_eq!(kinds, ["tool_use"], "{blank:?}");
    // With nothing else in the step there is no assistant message at all.
    let empty =
        messages(serde_json::json!({"kind": "STEP_KIND_AGENT", "parts": [{"text": "   \n"}]}));
    assert!(
        empty.iter().all(|message| message["role"] == "user"),
        "{empty:?}"
    );
    // Text with more than whitespace keeps its exact spelling.
    let kept = messages(
        serde_json::json!({"kind": "STEP_KIND_AGENT", "parts": [{"text": " partial\n"}], "toolCalls": call}),
    );
    assert_eq!(kept[1]["content"][0]["text"], " partial\n");
}

#[test]
fn every_tool_result_precedes_the_steering_text_in_its_user_message() {
    let result = |id: &str| serde_json::json!({"kind": "STEP_KIND_TOOL", "toolCallId": id, "parts": [{"text": id}]});
    let steer = |kind: &str| serde_json::json!({"kind": kind, "parts": [{"text": "steer"}]});
    for kind in ["STEP_KIND_USER", "STEP_KIND_NOTE"] {
        for wave in [
            [result("c1"), result("c2"), steer(kind)],
            [result("c1"), steer(kind), result("c2")],
        ] {
            let mut steps = vec![serde_json::json!({"kind": "STEP_KIND_AGENT", "toolCalls": [
                {"id": "c1", "name": "exec", "arguments": "{}"}, {"id": "c2", "name": "exec", "arguments": "{}"}
            ]})];
            steps.extend(wave);
            let request =
                serde_json::json!({"modelRef": "anthropic/claude-opus-4-7", "steps": steps});
            let body =
                crate::test_support::encoded_body(request, "https://api.anthropic.com", encode);
            let content = body["messages"][1]["content"].as_array().unwrap();
            let order: Vec<_> = content
                .iter()
                .map(|b| b["tool_use_id"].as_str().or(b["text"].as_str()).unwrap())
                .collect();
            assert_eq!(order, ["c1", "c2", "steer"], "{body}");
        }
    }
}
