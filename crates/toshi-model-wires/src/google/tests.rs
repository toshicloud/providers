use super::*;
use crate::types;
use serde_json::json;

#[test]
fn a_retry_info_duration_is_read_in_milliseconds() {
    for (input, expected) in [
        ("37s", Some(37_000)),
        ("1.5s", Some(1500)),
        ("0.250s", Some(250)),
        ("0s", Some(0)),
        ("-1s", None),
        ("soon", None),
        ("1.5", None),
    ] {
        assert_eq!(duration_ms(input), expected, "{input}");
    }
}

#[test]
fn only_a_per_day_violation_is_quota_exhaustion() {
    let quota = |id: &str| {
        json!({"error": {"status": "RESOURCE_EXHAUSTED", "details": [{
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": id}]
        }]}})
    };
    assert!(has_per_day_quota(
        &quota("GenerateRequestsPerDayPerProjectPerModel")["error"]
    ));
    assert!(!has_per_day_quota(
        &quota("GenerateRequestsPerMinutePerProject")["error"]
    ));
}

#[test]
fn a_context_message_is_an_overflow() {
    for (message, overflow) in [
        (
            "The input token count (1048576) exceeds the maximum number of tokens allowed (1048575).",
            true,
        ),
        ("The context is too long for this model", true),
        ("API key not valid. Please pass a valid API key.", false),
        ("Invalid JSON payload received", false),
        (
            "The maxOutputTokens value 100000 exceeds the maximum number of tokens allowed (65536).",
            false,
        ),
        (
            "max_output_tokens is too long for this model's context",
            false,
        ),
    ] {
        assert_eq!(is_overflow(message), overflow, "{message}");
    }
}

#[test]
fn a_413_or_402_keeps_its_class_whatever_status_name_the_body_gives() {
    let cases = [
        (
            413,
            br#"{"error":{"code":413,"message":"too big","status":"INVALID_ARGUMENT"}}"#.as_slice(),
            "terminal",
            types::ErrorKind::PayloadTooLarge,
        ),
        (
            402,
            br#"{"error":{"code":402,"message":"pay","status":"FAILED_PRECONDITION"}}"#.as_slice(),
            "quota",
            types::ErrorKind::QuotaExhausted,
        ),
        // The harmless twin: a 400 that names FAILED_PRECONDITION is the request's own error.
        (
            400,
            br#"{"error":{"code":400,"message":"no","status":"FAILED_PRECONDITION"}}"#.as_slice(),
            "terminal",
            types::ErrorKind::ClientError,
        ),
    ];
    for (status, body, class, kind) in cases {
        let failure = classify(status, &[], body);
        assert_eq!(
            (failure.class.as_str(), failure.kind),
            (class, kind),
            "{status}"
        );
    }
}

#[test]
fn an_api_key_error_info_is_authentication_only_for_its_reason() {
    let error = |reason: &str| {
        json!({"error": {"status": "INVALID_ARGUMENT", "details": [{
            "@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason
        }]}})
    };
    for (reason, class) in [
        ("API_KEY_INVALID", "auth"),
        ("SERVICE_DISABLED", "terminal"),
    ] {
        assert_eq!(
            classify_error(400, &error(reason)["error"], "").class,
            class,
            "{reason}"
        );
    }
}

#[test]
fn a_stream_id_names_each_synthesized_call_the_same_way() {
    let realm = "google@https://generativelanguage.googleapis.com";
    let mut one = Decoder::new(realm, "stream-7");
    let mut two = Decoder::new(realm, "stream-7");
    let first = one.synthesized_id();
    assert_eq!(Some(first.clone()), Some(two.synthesized_id()));
    assert!(
        first.starts_with("call_") && first.ends_with("_0"),
        "{first}"
    );
    assert_ne!(first, one.synthesized_id());
    assert_ne!(
        first,
        Decoder::new(realm, "another-stream").synthesized_id()
    );
}

#[test]
fn effort_setting_maps_to_thinking_config() {
    assert_eq!(
        thinking_config(&json!({"effort": "off"})).as_deref(),
        Some(r#"{"thinkingBudget":0}"#)
    );
    for (level, budget) in [
        ("minimal", 2048),
        ("low", 2048),
        ("medium", 8192),
        ("high", 16384),
        ("max", 32768),
        ("xhigh", 32768),
    ] {
        let expected = format!(r#"{{"thinkingBudget":{budget},"includeThoughts":true}}"#);
        assert_eq!(
            thinking_config(&json!({"effort": level})).as_deref(),
            Some(expected.as_str()),
            "{level}"
        );
    }
    // Explicit thinking settings take precedence over effort.
    for (settings, expected) in [
        (
            json!({"effort": "high", "thinking": false}),
            r#"{"thinkingBudget":0}"#,
        ),
        (
            json!({"effort": "high", "thinking_budget": 1024}),
            r#"{"thinkingBudget":1024,"includeThoughts":true}"#,
        ),
        // `include_thoughts: true` does not discard `effort`'s budget, `false` omits `includeThoughts`,
        // and `thinking: {type: "disabled"}` disables thinking even when `effort` is set.
        (
            json!({"effort": "high", "include_thoughts": true}),
            r#"{"thinkingBudget":16384,"includeThoughts":true}"#,
        ),
        (
            json!({"effort": "high", "include_thoughts": false}),
            r#"{"thinkingBudget":16384}"#,
        ),
        (
            json!({"effort": "high", "thinking": {"type": "disabled"}}),
            r#"{"thinkingBudget":0}"#,
        ),
    ] {
        assert_eq!(thinking_config(&settings).as_deref(), Some(expected));
    }
}

#[test]
fn tool_spec_joins_description_and_guidance() {
    for (tool, expected) in [
        (
            json!({ "name": "read", "description": "Read a file.", "guidance": "Prefer line ranges." }),
            "Read a file.\n\nPrefer line ranges.",
        ),
        (
            json!({ "name": "read", "guidance": "Prefer line ranges." }),
            "Prefer line ranges.",
        ),
    ] {
        let joined: Value = serde_json::from_str(&tool_spec(&tool).unwrap()).unwrap();
        assert_eq!(joined["description"], json!(expected));
    }
}

fn interactions_body(request: Value, base: &str) -> (types::HttpRequest, Value) {
    let response = crate::test_support::encoded_with(request, base, encode);
    (
        crate::test_support::http(&response).clone(),
        crate::test_support::body_of(&response),
    )
}

fn interactions_request_json(settings: Value) -> Value {
    json!({
        "modelRef": "google/gemini-3-pro",
        "kind": "chat",
        "settings": settings,
        "blocks": [{"id": "sys", "content": "Be brief.", "order": 1}],
        "steps": [{"id": "s1", "kind": "STEP_KIND_USER", "parts": [{"text": "Hi"}], "sequence": "1"}]
    })
}

#[test]
fn interactions_mode_posts_to_the_interactions_endpoint_with_typed_input() {
    let base = "https://generativelanguage.googleapis.com/v1beta";
    let (http, body) = interactions_body(
        interactions_request_json(json!({"api_mode": "interactions"})),
        base,
    );
    assert_eq!(http.method, "POST");
    assert_eq!(
        http.url,
        "https://generativelanguage.googleapis.com/v1beta/interactions"
    );
    assert_eq!(body["model"], "gemini-3-pro");
    assert_eq!(
        body["input"],
        json!([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}])
    );
    assert_eq!(body["system_instruction"], "Be brief.");
    assert_eq!(body["stream"], true);
    assert!(body.get("contents").is_none(), "{body}");

    // A base_url that already names the endpoint selects the mode and is not extended.
    let (http, _) = interactions_body(
        interactions_request_json(json!({})),
        &format!("{base}/interactions/"),
    );
    assert_eq!(http.url, format!("{base}/interactions"));
}

#[test]
fn interactions_carry_the_tool_choice_in_the_generation_config() {
    for (choice, sent) in [
        (json!("auto"), json!("auto")),
        (json!("none"), json!("none")),
        (json!("required"), json!("any")),
        (
            json!("weather"),
            json!({"allowed_tools": {"mode": "any", "tools": ["weather"]}}),
        ),
    ] {
        let mut request =
            interactions_request_json(json!({"api_mode": "interactions", "tool_choice": choice}));
        request["tools"] =
            json!([{"name": "weather", "description": "Weather.", "inputSchema": "{}"}]);
        let (_, body) =
            interactions_body(request, "https://generativelanguage.googleapis.com/v1beta");
        assert_eq!(body["generation_config"]["tool_choice"], sent, "{body}");
    }
}

#[test]
fn interactions_carry_the_previous_interaction_and_a_thinking_level() {
    let base = "https://generativelanguage.googleapis.com/v1beta";
    let settings = json!({
        "api_mode": "interactions",
        "previous_interaction_id": "v1_abc",
        "effort": "high",
        "max_tokens": 512
    });
    let (_, body) = interactions_body(interactions_request_json(settings), base);
    assert_eq!(body["previous_interaction_id"], "v1_abc");
    assert_eq!(body["generation_config"]["thinking_level"], "high");
    assert_eq!(body["generation_config"]["max_output_tokens"], 512);

    let explicit = json!({"api_mode": "interactions", "thinking_level": "low", "effort": "high"});
    let (_, body) = interactions_body(interactions_request_json(explicit), base);
    assert_eq!(body["generation_config"]["thinking_level"], "low");

    // The harmless twin: without the mode the request is still generateContent, byte for byte.
    let legacy: types::ModelRequest =
        serde_json::from_value(interactions_request_json(json!({}))).unwrap();
    let http = encode(&legacy, base).request.as_ref().unwrap().clone();
    assert!(
        http.url.ends_with(":streamGenerateContent?alt=sse"),
        "{}",
        http.url
    );
    assert!(serde_json::from_slice::<Value>(&http.body).unwrap()["contents"].is_array());
}

fn decode_all(stream: &str) -> (Vec<Value>, Value, Option<String>) {
    let mut decoder = Decoder::new(
        "google@https://generativelanguage.googleapis.com",
        "interactions",
    );
    let pushed = serde_json::to_value(decoder.push(stream.as_bytes())).unwrap();
    let id = decoder.interaction_id().map(str::to_string);
    let finished = serde_json::to_value(decoder.finish()).unwrap();
    let mut events = pushed["events"].as_array().cloned().unwrap_or_default();
    events.extend(finished["events"].as_array().cloned().unwrap_or_default());
    let error = pushed
        .get("error")
        .or_else(|| finished.get("error"))
        .cloned()
        .unwrap_or(Value::Null);
    (events, error, id)
}

#[test]
fn ga_interaction_events_decode_with_cached_usage() {
    let stream = concat!(
        "event: interaction.created\n",
        "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"id\":\"v1_one\",\"status\":\"in_progress\"}}\n\n",
        "event: step.delta\n",
        "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"thought_summary\",\"content\":{\"type\":\"text\",\"text\":\"Thinking.\"}}}\n\n",
        "event: step.delta\n",
        "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"thought_signature\",\"signature\":\"sig-1\"}}\n\n",
        "event: step.delta\n",
        "data: {\"event_type\":\"step.delta\",\"index\":1,\"delta\":{\"type\":\"text\",\"text\":\"Hello\"}}\n\n",
        "event: interaction.completed\n",
        "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"id\":\"v1_one\",\"status\":\"completed\",",
        "\"usage\":{\"total_input_tokens\":10,\"total_output_tokens\":3,\"total_cached_tokens\":6,\"total_thought_tokens\":2}}}\n\n",
    );
    let (events, error, id) = decode_all(stream);
    assert!(error.is_null(), "{error}");
    assert_eq!(id.as_deref(), Some("v1_one"));
    assert_eq!(events[0]["thinkingDelta"], "Thinking.");
    // As on generateContent, the reasoning is one event at the end, its signature as the opaque.
    assert_eq!(events[1]["textDelta"], "Hello");
    assert_eq!(events[2]["reasoning"]["text"], "Thinking.");
    assert_eq!(events[2]["reasoning"]["opaque"], "c2lnLTE=");
    assert_eq!(events[3]["usage"]["promptTokens"], "10");
    assert_eq!(events[3]["usage"]["completionTokens"], "5");
    assert_eq!(events[3]["usage"]["cachedTokens"], "6");
    assert_eq!(events[3]["usage"]["reasoningTokens"], "2");
    assert_eq!(events[4]["done"]["stopReason"], "STOP_REASON_END_TURN");
    assert_eq!(events.len(), 5, "{events:?}");
}

#[test]
fn beta_aliases_decode_like_the_ga_names() {
    let stream = concat!(
        "event: interaction.start\n",
        "data: {\"interaction\":{\"id\":\"v1_beta\"}}\n\n",
        "event: content.delta\n",
        "data: {\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"Hi\"}}\n\n",
        "event: interaction.complete\n",
        "data: {\"interaction\":{\"id\":\"v1_beta\",\"status\":\"completed\",\"usage\":{\"input_tokens\":4,\"output_tokens\":1}}}\n\n",
    );
    let (events, error, id) = decode_all(stream);
    assert!(error.is_null(), "{error}");
    assert_eq!(id.as_deref(), Some("v1_beta"));
    assert_eq!(events[0]["textDelta"], "Hi");
    assert_eq!(events[1]["usage"]["promptTokens"], "4");
    assert_eq!(events[2]["done"]["stopReason"], "STOP_REASON_END_TURN");
}

#[test]
fn streamed_function_arguments_complete_at_the_step_stop() {
    let stream = concat!(
        "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"function_call\",\"id\":\"call-1\",\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\"}}\n\n",
        "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"function_call\",\"arguments\":\"\\\"a.rs\\\"}\"}}\n\n",
        "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n",
        "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"requires_action\"}}\n\n",
    );
    let (events, error, _) = decode_all(stream);
    assert!(error.is_null(), "{error}");
    assert_eq!(events[0]["toolCallDelta"]["toolCallId"], "call-1");
    assert_eq!(events[1]["toolCallDelta"]["inputDelta"], "\"a.rs\"}");
    assert_eq!(events[2]["toolCall"]["id"], "call-1");
    assert_eq!(events[2]["toolCall"]["name"], "read");
    assert_eq!(events[2]["toolCall"]["arguments"], r#"{"path":"a.rs"}"#);
    assert_eq!(events[3]["done"]["stopReason"], "STOP_REASON_END_TURN");
}

/// `null` arguments are not a call with no arguments: they must never run, or replay, as `{}`.
#[test]
fn null_function_arguments_are_refused_not_run_as_an_empty_object() {
    let stream = concat!(
        "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"function_call\",\"id\":\"call-1\",\"name\":\"read\",\"arguments\":\"null\"}}\n\n",
        "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n",
        "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"requires_action\"}}\n\n",
    );
    let (events, error, _) = decode_all(stream);
    assert_eq!(error["kind"], "ERROR_KIND_MALFORMED_RESPONSE", "{error}");
    assert!(
        events.iter().all(|event| event.get("toolCall").is_none()),
        "{events:?}"
    );
    assert!(parts::replayed_arguments(&json!({"arguments": "null"})).is_err());
}

#[test]
fn an_interaction_error_or_failure_is_classified() {
    for (stream, class) in [
        (
            "event: error\ndata: {\"error\":{\"code\":429,\"message\":\"slow down\",\"status\":\"RESOURCE_EXHAUSTED\"}}\n\n",
            "rate_limited",
        ),
        (
            "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"failed\",\"error\":{\"code\":500,\"message\":\"boom\"}}}\n\n",
            "retryable",
        ),
    ] {
        let (_, error, _) = decode_all(stream);
        assert_eq!(error["failureClass"], class, "{error}");
    }

    // The harmless twin: a plain generateContent frame still decodes as before.
    let legacy = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}]}\n\n";
    let (events, error, id) = decode_all(legacy);
    assert!(error.is_null(), "{error}");
    assert_eq!(id, None);
    assert_eq!(events[0]["textDelta"], "ok");
    assert_eq!(
        events.last().unwrap()["done"]["stopReason"],
        "STOP_REASON_END_TURN"
    );
}

fn two_pass_request(settings: Value, steps: Value) -> Value {
    json!({
        "modelRef": "google/gemini-4-pro",
        "kind": "chat",
        "settings": settings,
        // Out of order on purpose: the stable blocks are joined by their order, and the
        // volatile note never joins the system instruction.
        "blocks": [
            {"id": "b", "content": "Prefer tools.", "order": 2},
            {"id": "note", "content": "Clock: 12:00", "order": 3, "cache": "CACHE_CLASS_VOLATILE"},
            {"id": "a", "content": "Be brief.", "order": 1}
        ],
        "tools": [
            {"name": "read", "description": "Read a file.", "inputSchema": "{\"type\":\"object\",\"required\":[\"path\"],\"properties\":{\"path\":{\"type\":\"string\"}}}"},
            {"name": "weather", "description": "Weather.", "inputSchema": "{}"}
        ],
        "steps": steps
    })
}

fn raw_member<'a>(text: &'a str, key: &str, next: &str) -> &'a str {
    let start = text
        .find(&format!(r#","{key}":"#))
        .unwrap_or_else(|| panic!("{key} in {text}"));
    let end = text[start + 1..]
        .find(&format!(r#","{next}":"#))
        .map_or(text.len(), |end| start + 1 + end);
    &text[start..end]
}

#[test]
fn a_pass_with_a_previous_interaction_resends_the_same_tools_instruction_and_config() {
    let base = "https://generativelanguage.googleapis.com/v1beta";
    let config = json!({
        "api_mode": "interactions",
        "tool_choice": "auto",
        "temperature": 0.4,
        "max_tokens": 2048,
        "thinking_level": "High"
    });
    let first_steps =
        json!([{"id": "s1", "kind": "STEP_KIND_USER", "parts": [{"text": "Hi"}], "sequence": "1"}]);
    let second_steps = json!([
        {"id": "s1", "kind": "STEP_KIND_USER", "parts": [{"text": "Hi"}], "sequence": "1"},
        {"id": "s2", "kind": "STEP_KIND_AGENT", "parts": [{"text": "Hello."}], "sequence": "2"},
        {"id": "s3", "kind": "STEP_KIND_USER", "parts": [{"text": "And now?"}], "sequence": "3"}
    ]);
    let mut chained = config.clone();
    chained["previous_interaction_id"] = json!("v1_pass_one");

    let (first_http, first) = interactions_body(two_pass_request(config, first_steps), base);
    let (second_http, second) = interactions_body(two_pass_request(chained, second_steps), base);
    assert!(first.get("previous_interaction_id").is_none(), "{first}");
    assert_eq!(second["previous_interaction_id"], "v1_pass_one");

    assert_eq!(first["system_instruction"], "Be brief.\n\nPrefer tools.");
    assert_eq!(second["system_instruction"], first["system_instruction"]);
    assert_eq!(second["tools"], first["tools"]);
    assert_eq!(second["generation_config"], first["generation_config"]);
    assert_eq!(second["generation_config"]["thinking_level"], "high");
    assert_eq!(first["generation_config"]["tool_choice"], "auto");
    assert_eq!(first["generation_config"]["max_output_tokens"], 2048);

    // Byte for byte, not only as JSON values: the cached prefix is the request's text, so the
    // tool order and each schema's own key order must not drift between passes.
    let first_text = String::from_utf8(first_http.body.clone()).unwrap();
    let second_text = String::from_utf8(second_http.body.clone()).unwrap();
    // The first pass has no chain id, so its tools run up to the generation config.
    for (key, first_next, second_next) in [
        ("system_instruction", "tools", "tools"),
        ("tools", "generation_config", "previous_interaction_id"),
        ("generation_config", "stream", "stream"),
    ] {
        assert_eq!(
            raw_member(&first_text, key, first_next),
            raw_member(&second_text, key, second_next),
            "{key}"
        );
    }
    assert!(
        first_text.contains(r#""parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}"#),
        "{first_text}"
    );
    let names: Vec<&str> = second["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["read", "weather"]);
}

#[test]
fn an_effort_derived_thinking_level_is_resent_on_the_chained_pass() {
    let base = "https://generativelanguage.googleapis.com/v1beta";
    let steps =
        json!([{"id": "s1", "kind": "STEP_KIND_USER", "parts": [{"text": "Hi"}], "sequence": "1"}]);
    let first_settings = json!({"api_mode": "interactions", "effort": "high"});
    let mut second_settings = first_settings.clone();
    second_settings["previous_interaction_id"] = json!("v1_pass_one");
    let (first_http, first) =
        interactions_body(two_pass_request(first_settings, steps.clone()), base);
    let (second_http, second) = interactions_body(two_pass_request(second_settings, steps), base);
    assert_eq!(
        first["generation_config"],
        json!({"thinking_level": "high"})
    );
    assert_eq!(second["generation_config"], first["generation_config"]);
    // The same steps with the chain id: the body differs only by that member.
    let first_text = String::from_utf8(first_http.body.clone()).unwrap();
    let second_text = String::from_utf8(second_http.body.clone()).unwrap();
    assert_eq!(
        second_text.replace(r#","previous_interaction_id":"v1_pass_one""#, ""),
        first_text
    );
}

#[test]
fn invalid_utf8_in_a_function_call_fails_closed_on_push_and_eof() {
    let framed = |terminated: bool| {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(
            b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":",
        );
        bytes.extend_from_slice(b"{\"name\":\"read\",\"args\":{\"path\":\"x");
        bytes.push(0xff);
        bytes.extend_from_slice(b"y\"}}}]},\"finishReason\":\"STOP\"}]}");
        if terminated {
            bytes.extend_from_slice(b"\n\n");
        }
        bytes
    };
    let mut pushed = Decoder::new("google@https://generativelanguage.googleapis.com", "s");
    let pushed = serde_json::to_value(pushed.push(&framed(true))).unwrap();
    assert_eq!(
        pushed["error"]["message"], "an SSE line isn't UTF-8",
        "{pushed}"
    );
    assert_eq!(pushed["error"]["failureClass"], "retryable", "{pushed}");
    assert_eq!(
        pushed["error"]["kind"], "ERROR_KIND_MALFORMED_RESPONSE",
        "{pushed}"
    );
    assert!(
        pushed["events"].as_array().is_none_or(Vec::is_empty),
        "{pushed}"
    );
    let mut flushed = Decoder::new("google@https://generativelanguage.googleapis.com", "s");
    assert!(flushed.push(&framed(false)).error.as_ref().is_none());
    let flushed = serde_json::to_value(flushed.finish()).unwrap();
    assert_eq!(
        flushed["error"]["message"], "an SSE line isn't UTF-8",
        "{flushed}"
    );
    assert_eq!(flushed["error"]["failureClass"], "retryable", "{flushed}");
    assert_eq!(
        flushed["error"]["kind"], "ERROR_KIND_MALFORMED_RESPONSE",
        "{flushed}"
    );
    assert!(
        flushed["events"].as_array().is_none_or(Vec::is_empty),
        "{flushed}"
    );
}

fn generate_body(request: Value) -> Value {
    let base = "https://generativelanguage.googleapis.com/v1beta";
    let response = crate::test_support::encoded_with(request, base, encode);
    let _http = crate::test_support::http(&response);
    crate::test_support::body_of(&response)
}

fn generate_request(model: &str, settings: Value) -> Value {
    json!({
        "modelRef": model,
        "settings": settings,
        "steps": [{"kind": "STEP_KIND_USER", "parts": [{"kind": "TEXT", "text": "Hi"}]}]
    })
}

#[test]
fn gemini_25_keeps_thinking_budget() {
    for (settings, budget) in [
        (json!({"effort": "minimal"}), 2048),
        (json!({"effort": "low"}), 2048),
        (json!({"effort": "medium"}), 8192),
        (json!({"effort": "high"}), 16384),
        (json!({"effort": "max"}), 32768),
        (json!({"effort": "xhigh"}), 32768),
    ] {
        let body = generate_body(generate_request("google/gemini-2.5-pro", settings));
        let config = &body["generationConfig"]["thinkingConfig"];
        assert_eq!(config["thinkingBudget"], budget, "{body}");
        assert!(config.get("thinkingLevel").is_none(), "{body}");
    }
    refused("google/gemini-2.5-pro", json!({"thinking": false}));
}

/// The request isn't encoded: the model can't take what `settings` ask of its thinking.
fn refused(model: &str, settings: Value) {
    let request = serde_json::from_value(generate_request(model, settings.clone())).unwrap();
    let encoded = encode(&request, "https://generativelanguage.googleapis.com/v1beta");
    assert!(encoded.request.as_ref().is_none(), "{model} {settings}");
    assert!(encoded.error.as_ref().is_some(), "{model} {settings}");
}

#[test]
fn gemini_3_flash_allows_minimal_thinking_level() {
    let body = generate_body(generate_request(
        "google/gemini-3-flash",
        json!({"effort": "minimal"}),
    ));
    let config = &body["generationConfig"]["thinkingConfig"];
    assert_eq!(config["thinkingLevel"], "MINIMAL", "{body}");
    assert_eq!(config["includeThoughts"], true, "{body}");
    assert!(config.get("thinkingBudget").is_none(), "{body}");
    // Off / disabled is a zero budget, with no level beside it, on a Gemini 3 that can stop thinking.
    for settings in [
        json!({"effort": "off"}),
        json!({"thinking": false}),
        json!({"thinking": {"type": "disabled"}}),
    ] {
        let body = generate_body(generate_request("google/gemini-3-flash", settings));
        assert_eq!(
            body["generationConfig"]["thinkingConfig"],
            json!({"thinkingBudget": 0}),
            "{body}"
        );
    }
}

#[test]
fn gemini_3_pro_uses_thinking_level_never_minimal_or_budget() {
    for settings in [
        json!({"effort": "minimal"}),
        json!({"effort": "max"}),
        json!({"effort": "xhigh"}),
    ] {
        refused("google/gemini-3-pro", settings);
    }
    for (settings, level) in [
        (json!({"effort": "low"}), "LOW"),
        (json!({"effort": "medium"}), "MEDIUM"),
        (json!({"effort": "high"}), "HIGH"),
        (json!({"thinking_level": "HIGH", "effort": "low"}), "HIGH"),
    ] {
        let body = generate_body(generate_request("google/gemini-3-pro", settings));
        let config = &body["generationConfig"]["thinkingConfig"];
        assert_eq!(config["thinkingLevel"], level, "{body}");
        assert!(config.get("thinkingBudget").is_none(), "{body}");
    }
    let body = generate_body(generate_request(
        "google/gemini-3-pro",
        json!({"effort": "high", "include_thoughts": false}),
    ));
    let config = &body["generationConfig"]["thinkingConfig"];
    assert_eq!(config["thinkingLevel"], "HIGH", "{body}");
    assert!(config.get("includeThoughts").is_none(), "{body}");
}

#[test]
fn gemini_4_uses_thinking_level_never_minimal_or_budget() {
    for model in ["google/gemini-4-pro", "google/gemini-4-flash"] {
        for settings in [
            json!({"effort": "minimal"}),
            json!({"thinking_level": "minimal"}),
        ] {
            refused(model, settings);
        }
        let body = generate_body(generate_request(model, json!({"effort": "high"})));
        let config = &body["generationConfig"]["thinkingConfig"];
        assert_eq!(config["thinkingLevel"], "HIGH", "{body}");
        assert!(config.get("thinkingBudget").is_none(), "{body}");
    }
    refused("google/gemini-4-pro", json!({"effort": "off"}));
    let body = generate_body(generate_request(
        "google/gemini-4-flash",
        json!({"effort": "off"}),
    ));
    assert_eq!(
        body["generationConfig"]["thinkingConfig"],
        json!({"thinkingBudget": 0}),
        "{body}"
    );
}

#[test]
fn zdr_store_false_in_both_modes_and_omitted_otherwise() {
    let body = generate_body(generate_request(
        "google/gemini-3-pro",
        json!({"store": false}),
    ));
    assert_eq!(body["store"], false, "{body}");
    for settings in [json!({}), json!({"store": true})] {
        let body = generate_body(generate_request("google/gemini-3-pro", settings));
        assert!(body.get("store").is_none(), "{body}");
    }
    let base = "https://generativelanguage.googleapis.com/v1beta";
    let (_, body) = interactions_body(
        interactions_request_json(json!({"api_mode": "interactions", "store": false})),
        base,
    );
    assert_eq!(body["store"], false, "{body}");
    let (_, body) = interactions_body(
        interactions_request_json(json!({"api_mode": "interactions", "store": true})),
        base,
    );
    assert!(body.get("store").is_none(), "{body}");
}

#[test]
fn foreign_function_call_gets_skip_thought_signature_on_gemini_3_and_4() {
    let steps = json!([
        {"kind": "STEP_KIND_USER", "parts": [{"kind": "TEXT", "text": "weather?"}]},
        {"kind": "STEP_KIND_AGENT", "parts": [], "toolCalls": [
            {"id": "call_a", "name": "weather", "arguments": "{}"},
            {"id": "call_b", "name": "weather", "arguments": "{}"}
        ]}
    ]);
    for model in [
        "google/gemini-3-pro",
        "google/gemini-4-pro",
        "gemini-3-flash",
    ] {
        let mut request = generate_request(model, json!({}));
        request["steps"] = steps.clone();
        let body = generate_body(request);
        let parts = body["contents"][1]["parts"].as_array().unwrap();
        assert_eq!(
            parts[0]["thoughtSignature"], "skip_thought_signature_validator",
            "{body}"
        );
        assert!(parts[1].get("thoughtSignature").is_none(), "{body}");
    }
    // Gemini 2.5 keeps its prior behaviour for an empty realm.
    let mut request = generate_request("google/gemini-2.5-pro", json!({}));
    request["steps"] = steps;
    let body = generate_body(request);
    let parts = body["contents"][1]["parts"].as_array().unwrap();
    assert!(parts[0].get("thoughtSignature").is_none(), "{body}");
}

#[test]
fn interactions_gemini_4_refuses_minimal_and_foreign_signature() {
    let base = "https://generativelanguage.googleapis.com/v1beta";
    let mut request =
        interactions_request_json(json!({"api_mode": "interactions", "effort": "minimal"}));
    request["modelRef"] = json!("google/gemini-4-pro");
    let refused = encode(&serde_json::from_value(request).unwrap(), base);
    assert!(refused.request.as_ref().is_none() && refused.error.as_ref().is_some());
    let mut request =
        interactions_request_json(json!({"api_mode": "interactions", "store": false}));
    request["modelRef"] = json!("google/gemini-3-pro");
    request["steps"] = json!([
        {"kind": "STEP_KIND_USER", "parts": [{"kind": "TEXT", "text": "weather?"}]},
        {"kind": "STEP_KIND_AGENT", "parts": [], "toolCalls": [
            {"id": "call_a", "name": "weather", "arguments": "{}"}
        ]}
    ]);
    let (_, body) = interactions_body(request, base);
    assert_eq!(
        body["input"][1]["content"][0]["signature"], "skip_thought_signature_validator",
        "{body}"
    );
}

#[test]
fn classify_summarizes_html_error_pages_and_preserves_classes() {
    let html_503 = concat!(
        "<!DOCTYPE html><html><head><title>503 Service Unavailable</title>",
        "<style>body{margin:0}</style></head>",
        "<body><h1>503 Service Unavailable</h1><p>no_server_available</p></body></html>",
    );
    let ct = [types::Header {
        name: "content-type".into(),
        value: "text/html; charset=utf-8".into(),
    }];
    let f503 = classify(503, &ct, html_503.as_bytes());
    assert_eq!(f503.class, "overloaded");
    assert_eq!(f503.kind, types::ErrorKind::ServerError);
    assert_eq!(f503.provider_code, "503");
    assert_eq!(
        f503.message,
        "HTTP 503 Service Unavailable: no_server_available"
    );

    let html_504 = "<!DOCTYPE html><html><head><title>504 Gateway Time-out</title></head><body><p>upstream timeout</p></body></html>";
    let f504 = classify(504, &[], html_504.as_bytes());
    assert_eq!(f504.class, "retryable");
    assert_eq!(f504.kind, types::ErrorKind::Timeout);
    assert_eq!(f504.message, "HTTP 504 Gateway Timeout: upstream timeout");
}

#[test]
fn native_web_search_encode_opts_in_on_generate_content_and_guards_interactions() {
    let base = "https://generativelanguage.googleapis.com";
    let tool_read = json!({"name": "read", "description": "Read", "inputSchema": r#"{"type":"object","properties":{}}"#});
    let tool_ws = json!({"name": "web_search", "description": "Local", "inputSchema": r#"{"type":"object","properties":{}}"#});
    let body_for = |tools: Value, settings: Value| {
        crate::test_support::encoded_body(
            json!({
                "modelRef": "google/gemini-2.5-pro",
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
                "tools": tools,
                "settings": settings,
            }),
            base,
            encode,
        )
    };

    // Disabled by default, false, and {"enabled": false}.
    for off in [
        json!({}),
        json!({"web_search": false}),
        json!({"web_search": {"enabled": false}}),
    ] {
        let plain = body_for(json!([]), off.clone());
        assert!(plain.get("tools").is_none(), "{plain}");
        let with_read = body_for(json!([tool_read]), off);
        assert_eq!(with_read["tools"].as_array().unwrap().len(), 1);
        assert!(with_read["tools"][0].get("googleSearch").is_none());
    }

    // Enabled standalone (`true`) and via object config alongside functionDeclarations.
    let standalone = body_for(json!([]), json!({"web_search": true}));
    assert_eq!(standalone["tools"], json!([{"googleSearch": {}}]));
    assert!(standalone.get("toolConfig").is_none(), "{standalone}");

    let combined = body_for(
        json!([tool_read]),
        json!({"web_search": {"enabled": true, "allowed_domains": ["docs.rs"]}}),
    );
    assert_eq!(
        combined["tools"],
        json!([
            {"functionDeclarations": [{"name": "read", "description": "Read", "parametersJsonSchema": {"type": "object", "properties": {}}}]},
            {"googleSearch": {}}
        ])
    );
    assert_eq!(
        combined["toolConfig"],
        json!({"includeServerSideToolInvocations": true})
    );

    let combined_with_choice = body_for(
        json!([tool_read]),
        json!({"web_search": true, "tool_choice": "auto"}),
    );
    assert_eq!(
        combined_with_choice["toolConfig"],
        json!({"functionCallingConfig": {"mode": "VALIDATED"}, "includeServerSideToolInvocations": true})
    );

    // Suppressed when function tool "web_search" is already present.
    let suppressed = body_for(json!([tool_read, tool_ws]), json!({"web_search": true}));
    assert_eq!(suppressed["tools"].as_array().unwrap().len(), 1);
    assert!(suppressed["tools"][0].get("functionDeclarations").is_some());

    // Interactions uses a different tool schema and cannot enforce domain filters.
    let interactions = |search| {
        body_for(
            json!([]),
            json!({"api_mode": "interactions", "web_search": search}),
        )
    };
    assert_eq!(
        interactions(json!(true))["tools"],
        json!([{"type": "google_search"}])
    );
    let filtered = interactions(json!({"enabled": true, "allowed_domains": ["docs.rs"]}));
    assert!(filtered.get("tools").is_none(), "{filtered}");
}

#[test]
fn native_web_search_decode_ignores_grounding_metadata_cleanly() {
    let mut dec = Decoder::new(
        "google@https://generativelanguage.googleapis.com",
        "stream-grounding",
    );
    let payloads = [
        json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "Rust 2024 is available."}]},
                "groundingMetadata": {
                    "webSearchQueries": ["rust 2024 edition"],
                    "searchEntryPoint": {"renderedContent": "<div>Search</div>"},
                    "groundingChunks": [{"web": {"uri": "https://blog.rust-lang.org", "title": "Rust Blog"}}],
                    "groundingSupports": [{"segment": {"startIndex": 0, "endIndex": 24}, "groundingChunkIndices": [0]}]
                }
            }]
        }),
        // Grounding-only chunk with no content.parts and serverCall/serverResponse parts are ignored.
        json!({
            "candidates": [{
                "groundingMetadata": {"webSearchQueries": ["followup"]}
            }]
        }),
        json!({
            "candidates": [{
                "content": {"role": "model", "parts": [
                    {"serverCall": {"name": "google_search", "args": {"query": "rust 2024"}}},
                    {"serverResponse": {"name": "google_search", "response": {"results": []}}}
                ]},
                "groundingMetadata": {"webSearchQueries": ["followup"]}
            }]
        }),
        json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"functionCall": {"name": "read", "args": {"path": "Cargo.toml"}}}]},
                "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://docs.rs", "title": "docs.rs"}}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 9}
        }),
    ];

    let mut events = Vec::new();
    for payload in payloads {
        let resp = dec.push(&crate::test_support::sse(payload));
        assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
        events.extend(resp.events);
    }
    let fin = dec.finish();
    assert!(fin.error.as_ref().is_none(), "{:?}", fin.error);
    events.extend(fin.events);

    assert_eq!(
        crate::test_support::texts(&events),
        "Rust 2024 is available."
    );
    let tool_calls = crate::test_support::calls(&events);
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].name, "read");
    assert_eq!(tool_calls[0].arguments, "{\"path\":\"Cargo.toml\"}");
    assert_eq!(
        crate::test_support::done_of(&events).map(|d| d.stop_reason),
        Some(types::StopReason::EndTurn)
    );
    assert_eq!(
        crate::test_support::usage_of(&events)
            .expect("usage")
            .completion_tokens,
        9
    );
}

#[test]
fn vertex_gets_function_responses_in_a_content_of_their_own_and_the_developer_api_does_not() {
    let contents = |base: &str| {
        let body = crate::test_support::encoded_body(
            json!({
                "modelRef": "google/gemini-2.5-pro",
                "steps": [
                    {"kind": "STEP_KIND_AGENT", "toolCalls": [
                        {"id": "c1", "name": "a", "arguments": "{}"}, {"id": "c2", "name": "b", "arguments": "{}"}
                    ]},
                    {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "one"}]},
                    {"kind": "STEP_KIND_TOOL", "toolCallId": "c2", "parts": [{"text": "two"}]},
                    {"kind": "STEP_KIND_USER", "parts": [{"text": "steer"}]}
                ]
            }),
            base,
            encode,
        );
        body["contents"].as_array().unwrap().clone()
    };
    for host in [
        "aiplatform.googleapis.com",
        "us-central1-aiplatform.googleapis.com",
        "aiplatform.eu.rep.googleapis.com",
    ] {
        let sent = contents(&format!(
            "https://{host}/v1/projects/p/locations/global/publishers/google"
        ));
        assert_eq!(sent.len(), 3, "{host}: {sent:?}");
        assert!(
            sent[1..].iter().all(|content| content["role"] == "user"),
            "{sent:?}"
        );
        let responses = sent[1]["parts"].as_array().unwrap();
        assert_eq!(responses.len(), 2);
        assert!(
            responses
                .iter()
                .all(|part| part["functionResponse"].is_object()),
            "{sent:?}"
        );
        assert_eq!(sent[2]["parts"], json!([{"text": "steer"}]));
    }
    for base in [
        "https://generativelanguage.googleapis.com/v1beta",
        "https://aiplatform.googleapis.com.evil.test/v1",
    ] {
        let sent = contents(base);
        assert_eq!(sent.len(), 2, "{base}: {sent:?}");
        assert_eq!(sent[1]["parts"].as_array().unwrap().len(), 3);
        assert_eq!(sent[1]["parts"][2]["text"], "steer");
    }
}
