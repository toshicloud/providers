//! The public API as a dependent sees it: every type's JSON form, and each wire from request to answer.

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use toshi_model_wires::types::{
    CacheClass, DecodeRequest, DecodeResponse, EncodeResponse, ErrorKind, HttpResponse, ModelEvent,
    ModelFailure, ModelRequest, Part, StepKind, StopReason, TaskState,
};
use toshi_model_wires::{
    StreamWire, WireSpec, anthropic_messages, google, ollama, openai_chat, openai_responses,
};

type Encode = fn(&ModelRequest, &str) -> EncodeResponse;

mod xai;

const WIRES: [(&str, Encode, &str); 5] = [
    (openai_chat::WIRE, openai_chat::encode, "openai/gpt-5.4"),
    (
        openai_responses::WIRE,
        openai_responses::encode,
        "openai/gpt-5.4",
    ),
    (
        anthropic_messages::WIRE,
        anthropic_messages::encode,
        "anthropic/claude-sonnet-4-5",
    ),
    (google::WIRE, google::encode, "google/gemini-2.5-pro"),
    (ollama::WIRE, ollama::encode, "ollama/llama3.2"),
];

/// Reads `value` as a `T` and writes it again: nothing may be lost or added.
#[track_caller]
fn round_trips<T: Serialize + DeserializeOwned>(value: Value) {
    let read: T = serde_json::from_value(value.clone()).expect("the JSON form reads");
    assert_eq!(serde_json::to_value(&read).expect("the type writes"), value);
}

fn blob() -> Value {
    json!({
        "digest": "sha256:00", "mediaType": "image/png", "size": "9007199254740993", "name": "a.png",
        "uri": "https://example.com/a.png", "preview": "a", "derivedFrom": "sha256:01", "description": "alt",
        "uploadId": "u1",
    })
}

fn source() -> Value {
    json!({
        "id": "s1", "uri": "https://example.com", "title": "T", "location": "p. 1",
        "retrievedAt": "2026-01-02T03:04:05.600Z", "untrusted": true,
    })
}

fn citation() -> Value {
    json!({"sourceId": "s1", "start": 1, "end": 5, "quoted": "q", "inferred": true})
}

fn call() -> Value {
    json!({
        "id": "c1", "name": "read", "arguments": "{\"b\":1,\"a\":2}", "parentToolCallId": "c0", "opaque": "AP/+",
        "realm": "google@https://example.com", "origin": {"pluginId": "p", "source": "s"},
    })
}

#[test]
fn a_request_with_every_field_set_round_trips() {
    let part = |content: Value| {
        let mut part = json!({"source": source(), "citations": [citation()]});
        part.as_object_mut()
            .unwrap()
            .extend(content.as_object().unwrap().clone());
        part
    };
    round_trips::<ModelRequest>(json!({
        "modelRef": "p/m#v",
        "blocks": [{
            "id": "b", "order": 3, "budgetTokens": 0, "cache": "CACHE_CLASS_VOLATILE", "content": "c",
            "changeSummary": "s", "breakCache": true, "version": "1",
        }],
        "steps": [{
            "id": "s", "parentId": "p", "kind": "STEP_KIND_TOOL", "customKind": "k", "author": "a",
            "parts": [
                part(json!({"text": ""})),
                part(json!({"image": {"mediaType": "image/png", "data": "AAEC"}})),
                part(json!({"fileRef": "/a"})),
                part(json!({"diff": "+a"})),
                part(json!({"data": {"a": [1, 2.5, null]}})),
                part(json!({"blob": blob()})),
                part(json!({"reasoning": {"text": "t", "summary": "s", "opaque": "AP/+", "realm": "r"}})),
                part(json!({"mention": {"kind": "file", "ref": "/a", "label": "@a"}})),
                part(json!({})),
            ],
            "toolCalls": [call()],
            "visibility": {"model": true, "ui": true, "journal": true},
            "revisionOf": "r", "sequence": "-9223372036854775808", "createdAt": "2026-01-02T03:04:05Z",
            "audience": ["u"], "accountId": "a", "turnId": "t", "taskId": "k", "branchId": "b",
            "versions": [{"kind": "fs", "resource": "r", "version": "v", "scope": "backend", "keys": ["k"]}],
            "pluginState": {"replay": {"stop_reason": "max_tokens", "prefix_epoch": 2}},
            "externalEffects": ["push"], "attempts": 2, "retryReasons": ["overloaded"], "requestBlob": "b",
            "deliveryId": "d", "answeredBy": "a", "toolCallId": "c1", "status": "TASK_STATE_FAILED",
            "nestedOutputBlobs": [blob()], "outputBlob": blob(), "journalRevision": "18446744073709551615",
            "importedFrom": "i",
        }],
        "tools": [{
            "name": "n", "description": "d", "inputSchema": "{\"b\":1,\"a\":2}", "outputSchema": "{}",
            "effects": ["EFFECT_READ", "EFFECT_ASK"], "exposure": "EXPOSURE_DEFERRED", "toolsets": ["t"],
            "pluginId": "p", "guidance": "g", "idempotent": true, "requiresBackend": ["write"], "title": "t",
            "command": ["c"], "resultKinds": ["r"], "requires": ["i"], "confirm": true,
            "background": {"mode": "allowed", "notify": "DELIVERY_WAKE"}, "acceptsInput": true, "resumable": true,
            "noToolset": true, "source": "s", "kind": "read", "callVia": "both",
        }],
        "settings": {"max_tokens": 64, "nested": {"list": [true, "x"]}},
        "kind": "embedding",
        "embed": {"texts": ["a"], "inputType": "query", "dimensions": 8},
        "reportAttempts": true,
    }));
    round_trips::<ModelRequest>(json!({"rerank": {"query": "q", "documents": ["d"], "topN": 1}}));
    round_trips::<ModelRequest>(json!({"custom": {"a": 1}}));
}

#[test]
fn an_answer_with_every_field_set_round_trips() {
    let failure = json!({
        "class": "quota", "providerCode": "c", "message": "m", "retryAfterMs": "5", "model": "p/m",
        "resetAt": "2026-01-02T03:04:05Z", "accountId": "a", "kind": "ERROR_KIND_QUOTA_EXHAUSTED", "reason": "r",
    });
    let usage = json!({
        "promptTokens": "1", "completionTokens": "2", "cachedTokens": "3", "kind": "k", "units": {"pages": 1.5},
        "cacheWriteTokens": "4", "reasoningTokens": "5", "costMicros": "6",
    });
    round_trips::<ModelFailure>(failure.clone());
    round_trips::<DecodeResponse>(json!({
        "events": [
            {"textDelta": ""},
            {"thinkingDelta": "t"},
            {"toolCall": call()},
            {"usage": usage},
            {"done": {"stopReason": "STOP_REASON_REFUSAL", "stopDetail": "d"}},
            {"toolCallDelta": {"toolCallId": "c", "index": 1, "name": "n", "inputDelta": "{"}},
            {"failure": failure},
            {"reasoning": {"text": "t", "summary": "s", "opaque": "AP/+", "realm": "r"}},
            {"thinkingProgress": {"phase": "end", "estimatedTokens": "1", "thinkingMs": "2"}},
            {"attribution": {"citation": citation(), "source": source()}},
        ],
        "error": {
            "kind": "ERROR_KIND_STORE_BUSY", "message": "m", "retryable": true, "retryAfterMs": "1", "field": "f",
            "providerId": "p", "accountId": "a", "resetAt": "2026-01-02T03:04:05Z", "authMethod": "o",
            "holderPid": 7, "currentVersion": "8", "meter": "m", "failureClass": "retryable", "layer": "l",
            "reason": "r", "meterSpent": "0",
        },
        "output": {
            "embed": {"vectors": [{"values": [0.5, -1.0]}]}, "usage": usage, "modelRef": "p/m", "accountId": "a",
            "requestedEffort": "high", "effectiveEffort": "low", "attempt": 2,
        },
    }));
    for output in [
        json!({"event": {"textDelta": "t"}}),
        json!({"rerank": {"scores": [{"index": 1, "score": 0.5}]}}),
        json!({"custom": {"a": 1}}),
    ] {
        round_trips::<DecodeResponse>(json!({"output": output}));
    }
}

#[test]
fn an_http_message_round_trips_with_any_bytes() {
    round_trips::<EncodeResponse>(json!({
        "request": {"method": "POST", "url": "u", "headers": [{"name": "n", "value": "v"}], "body": "AP/+"},
    }));
    round_trips::<HttpResponse>(
        json!({"status": 429, "headers": [{"name": "n", "value": "v"}], "body": "AP/+"}),
    );
    round_trips::<DecodeRequest>(
        json!({"chunk": "AP/+", "stream": "s", "baseUrl": "u", "end": true}),
    );
}

#[test]
fn json_reads_other_spellings_and_refuses_two_contents() {
    let read = |value: Value| serde_json::from_value::<ModelRequest>(value);
    assert_eq!(
        read(json!({"model_ref": "a/m", "blocks": null, "kind": null, "steps": [{"tool_call_id": "c", "sequence": 3.0}]})).unwrap(),
        read(json!({"modelRef": "a/m", "steps": [{"toolCallId": "c", "sequence": "3"}]})).unwrap()
    );
    assert_eq!(
        read(json!({"steps": [{"kind": 3}]})).unwrap().steps[0].kind,
        StepKind::Tool
    );
    let bytes =
        |text: &str| read(json!({"steps": [{"parts": [{"image": {"data": text}}]}]})).unwrap();
    assert_eq!(bytes("AP/+"), bytes("AP_-"));
    assert_eq!(bytes("AA=="), bytes("AA"));
    for bad in [
        json!({"steps": [{"kind": "STEP_KIND_NONE"}]}),
        json!({"steps": [{"sequence": 1.5}]}),
        json!({"blocks": [{"order": -1}]}),
        json!({"embed": {}, "rerank": {}}),
    ] {
        assert!(read(bad.clone()).is_err(), "{bad}");
    }
    assert!(serde_json::from_value::<Part>(json!({"text": "a", "diff": "b"})).is_err());
}

#[test]
fn an_enum_keeps_a_number_it_has_no_name_for() {
    for number in -1..64 {
        assert_eq!(i32::from(ErrorKind::from(number)), number);
        assert_eq!(i32::from(StopReason::from(number)), number);
        assert_eq!(i32::from(TaskState::from(number)), number);
        assert_eq!(i32::from(CacheClass::from(number)), number);
        if let Some(name) = ErrorKind::from(number).name() {
            assert_eq!(ErrorKind::from_name(name), Some(ErrorKind::from(number)));
        }
    }
    assert_eq!(ErrorKind::from(5), ErrorKind::Unknown(5));
    round_trips::<ModelFailure>(json!({"class": "terminal", "kind": 99}));
}

/// Every number as a double, as a caller holding its settings in a protobuf `Struct` has them.
fn doubles(value: &Value) -> Value {
    match value {
        Value::Number(number) => json!(number.as_f64().unwrap()),
        Value::Array(items) => items.iter().map(doubles).collect(),
        Value::Object(members) => members
            .iter()
            .map(|(key, value)| (key.clone(), doubles(value)))
            .collect(),
        value => value.clone(),
    }
}

#[test]
fn whole_numbers_and_doubles_in_settings_encode_the_same_on_every_wire() {
    let settings = json!({
        "max_tokens": 9000, "temperature": 1, "thinking": {"type": "enabled", "budget_tokens": 2048},
        "web_search": {"enabled": true, "max_uses": 3},
    });
    for (wire, encode, model) in WIRES {
        let body = |settings: Value| -> Value {
            let request = serde_json::from_value(json!({
                "modelRef": model, "settings": settings,
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
            }))
            .unwrap();
            let encoded = encode(&request, "https://example.com/v1");
            let http = encoded
                .request
                .unwrap_or_else(|| panic!("{wire}: {:?}", encoded.error));
            serde_json::from_slice(&http.body).unwrap()
        };
        assert_eq!(
            doubles(&body(settings.clone())),
            doubles(&body(doubles(&settings))),
            "{wire}"
        );
    }
}

#[test]
fn no_wire_sends_a_credential_header() {
    for (wire, encode, model) in WIRES {
        let request = ModelRequest {
            model_ref: model.into(),
            ..Default::default()
        };
        let http = encode(&request, "https://example.com/v1")
            .request
            .expect(wire);
        assert_eq!(http.method, "POST", "{wire}");
        for header in &http.headers {
            let name = header.name.to_ascii_lowercase();
            assert!(
                !["authorization", "x-api-key", "x-goog-api-key"].contains(&name.as_str()),
                "{wire}: {name}"
            );
        }
    }
}

#[test]
fn every_wire_serves_its_streams_through_a_stream_wire() {
    fn drive<S: WireSpec + Default>() {
        let wire = StreamWire::<S>::default();
        let chunk = |stream: &str, base_url: &str, end| DecodeRequest {
            stream: stream.into(),
            base_url: base_url.into(),
            end,
            ..Default::default()
        };
        for (request, field) in [
            (chunk("", "https://example.com", false), "stream"),
            (chunk("s", "", false), "base_url"),
            (chunk("s", "ftp://example.com", false), "base_url"),
        ] {
            assert_eq!(
                wire.decode(request).unwrap_err().field,
                field,
                "{}",
                S::WIRE
            );
        }
        // A stream that ends before its end mark was dropped: an error to retry, never an empty answer.
        let ended = wire
            .decode(chunk("s", "https://example.com", true))
            .unwrap();
        let error = ended.error.unwrap_or_else(|| panic!("{}", S::WIRE));
        assert_eq!(
            (error.kind, error.retryable),
            (ErrorKind::Disconnected, true),
            "{}",
            S::WIRE
        );
        assert!(
            !ended
                .events
                .iter()
                .any(|event| matches!(event, ModelEvent::Done(_)))
        );
    }
    drive::<openai_chat::ChatSpec>();
    drive::<openai_responses::ResponsesSpec>();
    drive::<anthropic_messages::AnthropicSpec>();
    drive::<google::GoogleSpec>();
    drive::<ollama::OllamaSpec>();
}

#[test]
fn every_wire_encodes_file_refs_mentions_diffs_data_and_empty_parts() {
    let steps = json!([
        {
            "kind": "STEP_KIND_USER",
            "parts": [
                {"text": "see"},
                {"fileRef": "REVIEW.md"},
                {"fileRef": ""},
                {"mention": {"kind": "file", "ref": "src/lib.rs", "label": "lib.rs"}},
                {"mention": {"kind": "skill", "label": "lint"}},
                {"mention": {}},
                {"diff": "-old\n+new"},
                {"diff": ""},
                {"data": {"b": 2, "a": 1}},
                {"data": {}},
                {}
            ]
        },
        {
            "kind": "STEP_KIND_AGENT",
            "parts": [{"text": "checking"}],
            "toolCalls": [{"id": "c1", "name": "read", "arguments": "{}"}]
        },
        {
            "kind": "STEP_KIND_TOOL",
            "toolCallId": "c1",
            "status": "TASK_STATE_SUCCEEDED",
            "parts": [
                {"text": "ok"},
                {"fileRef": "NOTES.md"},
                {"diff": "-a\n+b"},
                {"data": {"ok": true}}
            ]
        },
        {
            "kind": "STEP_KIND_MESSAGE",
            "parts": [
                {
                    "fileRef": "/tmp/<x>",
                    "source": {"uri": "acme/peer", "title": "peer", "untrusted": true}
                }
            ]
        }
    ]);
    let decode_body = |encoded: EncodeResponse, label: &str| -> Value {
        assert!(
            encoded.error.is_none(),
            "{label}: unexpected encode error {:?}",
            encoded.error
        );
        let http = encoded.request.expect(label);
        serde_json::from_slice(&http.body).expect(label)
    };
    let assert_contains_all = |body: &Value, label: &str| {
        let text = body.to_string();
        for needle in [
            "[file: REVIEW.md]",
            "@src/lib.rs",
            "@lint",
            "-old\\n+new",
            r#"{\"a\":1,\"b\":2}"#,
            "[file: NOTES.md]",
            r#"{\"ok\":true}"#,
            "<untrusted_content source=\\\"acme/peer\\\">[file: /tmp/&lt;x>]</untrusted_content>",
        ] {
            assert!(text.contains(needle), "{label}: missing {needle} in {text}");
        }
    };

    for (wire, encode, model) in WIRES {
        let req: ModelRequest = serde_json::from_value(json!({
            "modelRef": model,
            "steps": steps,
        }))
        .expect(wire);
        let body = decode_body(encode(&req, "https://example.com/v1"), wire);
        assert_contains_all(&body, wire);
    }

    // Google Interactions API follows the same part encoding rules.
    let interactions_req: ModelRequest = serde_json::from_value(json!({
        "modelRef": "google/gemini-2.5-pro",
        "settings": {"api_mode": "interactions"},
        "steps": steps,
    }))
    .expect("google interactions");
    let interactions_body = decode_body(
        google::encode(&interactions_req, "https://example.com/v1beta"),
        "google-interactions",
    );
    assert_contains_all(&interactions_body, "google-interactions");
}

#[test]
fn unsupported_media_blobs_still_fail_closed_on_responses_and_gemini() {
    let unsupported_blob = json!([
        {
            "kind": "STEP_KIND_USER",
            "parts": [
                {"blob": {"mediaType": "video/mp4", "uri": "https://example.com/clip.mp4"}}
            ]
        }
    ]);
    let responses_req: ModelRequest = serde_json::from_value(json!({
        "modelRef": "openai/gpt-5.4",
        "steps": unsupported_blob,
    }))
    .expect("responses req");
    let responses_err = openai_responses::encode(&responses_req, "https://api.openai.com/v1")
        .error
        .expect("unsupported video blob must fail on responses");
    assert_eq!(
        responses_err.message,
        "a media part has no form in the Responses API"
    );

    let missing_data_blob = json!([
        {
            "kind": "STEP_KIND_USER",
            "parts": [
                {"blob": {"mediaType": "image/png", "uri": "https://example.com/a.png"}}
            ]
        }
    ]);
    let gemini_req: ModelRequest = serde_json::from_value(json!({
        "modelRef": "google/gemini-2.5-pro",
        "steps": missing_data_blob,
    }))
    .expect("gemini req");
    let gemini_err = google::encode(
        &gemini_req,
        "https://generativelanguage.googleapis.com/v1beta",
    )
    .error
    .expect("non-inline media blob must fail on gemini generateContent");
    assert_eq!(gemini_err.message, "a media part has no inline data");
}
