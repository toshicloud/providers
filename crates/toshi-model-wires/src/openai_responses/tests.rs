#[path = "siwc_tests.rs"]
mod siwc_hardening_tests;

mod custom_tool_tests {
    use serde_json::{Value, json};

    use super::super::*;
    use crate::test_support::{calls, done_of, encoded_body, sse};

    const API: &str = "https://api.openai.com/v1";

    fn body(base: &str, model: &str, settings: Value, steps: Value) -> Value {
        encoded_body(
            json!({
                "modelRef": format!("openai/{model}"), "settings": settings, "steps": steps,
                "tools": [
                    {"name":"run_code","description":"Execute JS","inputSchema":r#"{"type":"object"}"#},
                    {"name":"read"}
                ],
            }),
            base,
            encode,
        )
    }

    #[test]
    fn only_supported_families_on_trusted_or_opted_in_endpoints_get_freeform_tools() {
        let proxy = "https://openrouter.ai/api/v1";
        for (base, model, opt_in, active) in [
            (API, "gpt-5.4", None, true),
            ("wss://api.openai.com/v1", "gpt-6.3-astra-fast", None, true),
            ("https://API.OPENAI.COM:443/v1", "GPT-5.4", None, true),
            (
                "https://chatgpt.com/backend-api/codex",
                "gpt-5-mini",
                None,
                true,
            ),
            (API, "gpt-4o", None, false),
            (API, "o3", None, false),
            (API, "gpt-oss-120b", None, false),
            (API, "gpt-50", None, false),
            (API, "gpt-5", Some(false), false),
            ("http://api.openai.com/v1", "gpt-5", None, false),
            ("https://api.openai.com.evil.com/v1", "gpt-6", None, false),
            (proxy, "gpt-5.4", None, false),
            (proxy, "gpt-5.4", Some(true), true),
            (proxy, "gpt-4o", Some(true), false),
        ] {
            let mut settings = json!({"parallel_tool_calls":true,"tool_choice":"run_code"});
            if let Some(enabled) = opt_in {
                settings["custom_freeform_tools"] = json!(enabled);
            }
            let request = body(base, model, settings, json!([]));
            let tool = &request["tools"][0];
            let kind = if active { "custom" } else { "function" };
            assert_eq!(tool["type"], kind, "{base} {model} {opt_in:?}: {request}");
            assert_eq!(
                request["tool_choice"],
                json!({"type":kind,"name":"run_code"})
            );
            assert_eq!(request["parallel_tool_calls"], !active);
            assert_eq!(request["tools"][1]["type"], "function");
            if active {
                assert_eq!(tool["format"], json!({"type":"text"}));
                assert!(tool.get("parameters").is_none() && tool.get("strict").is_none());
                let description = string(&tool["description"]);
                assert!(description.starts_with("Execute JS\n\nInput format: send raw JavaScript"));
                assert!(description.ends_with(
                    "describing the batch (e.g. `// Search wait parity and read state.ts`)."
                ));
            } else {
                assert_eq!(tool["parameters"], json!({"type":"object"}));
            }
        }
        let choice = json!({"tool_choice":{"function":{"name":"run_code"}}});
        assert_eq!(
            body(API, "gpt-6", choice, json!([]))["tool_choice"],
            json!({"type":"custom","name":"run_code"})
        );
        let native = json!({"tool_choice":{"type":"function","name":"run_code"}});
        assert_eq!(
            body(API, "gpt-6", native.clone(), json!([]))["tool_choice"],
            json!({"type":"custom","name":"run_code"})
        );
        assert_eq!(
            body(API, "gpt-4o", native, json!([]))["tool_choice"],
            json!({"type":"function","name":"run_code"})
        );
        for path in [
            "?query", "#frag", "/..", "/.", "/%2e", "/a b", "/@a", "/a\\b", ":8443",
        ] {
            let base = format!("https://api.openai.com{path}");
            assert!(
                !custom_tools::run_code_custom_enabled(&json!({}), &base, "gpt-5"),
                "{base}"
            );
        }
        assert!(!custom_tools::is_run_code_custom_active(
            &json!({}),
            API,
            "gpt-5",
            &[json!({"name":"read"})]
        ));
    }

    #[test]
    fn replay_keeps_reasoning_and_pairs_each_result_with_its_call_kind() {
        let args = json!({"code":"print(1)","description":"  First\r\nline  "}).to_string();
        let steps = json!([
            {"kind":"STEP_KIND_AGENT","parts":[{"reasoning":{"summary":"Plan","realm":realm(API).unwrap(),"opaque":"AQI="}}],"toolCalls":[
                {"id":"lost","name":"read","arguments":"{}"},
                {"id":"a","name":"run_code","arguments":args}
            ]},
            {"kind":"STEP_KIND_TOOL","toolCallId":"a","parts":[{"text":"one"}]},
            {"kind":"STEP_KIND_AGENT","toolCalls":[{"id":"b","name":"run_code","arguments":args}]},
            {"kind":"STEP_KIND_TOOL","toolCallId":"b","parts":[{"text":"image"},
                {"image":{"mediaType":"image/png","data":"AQ=="}}]}
        ]);
        for active in [true, false] {
            let settings = json!({"custom_freeform_tools":active,"tool_result_media":true,"preserve_reasoning":true});
            let request = body(API, "gpt-5", settings, steps.clone());
            let input = list(&request["input"]);
            assert_eq!(input.len(), 5, "{input:?}");
            assert_eq!(input[0]["type"], "reasoning");
            let kind = if active {
                "custom_tool_call"
            } else {
                "function_call"
            };
            for (at, id) in [(1, "a"), (3, "b")] {
                let call = &input[at];
                assert_eq!(call["type"], kind);
                assert_eq!(call["call_id"], id);
                if active {
                    assert_eq!(call["input"], "// @desc: First line\nprint(1)");
                    assert!(call.get("arguments").is_none());
                } else {
                    assert_eq!(call["arguments"], args);
                }
                assert_eq!(input[at + 1]["type"], format!("{kind}_output"));
                assert_eq!(input[at + 1]["call_id"], id);
            }
            assert_eq!(input[2]["output"], "one");
            assert_eq!(
                input[4]["output"],
                json!([
                    {"type":"input_text","text":"image"}, {"type":"input_image","image_url":"data:image/png;base64,AQ=="}
                ])
            );
        }
    }

    #[test]
    fn damaged_function_arguments_do_not_wedge_later_requests() {
        for raw in [r#"{"path":"truncated"#, "not json", "[]", "null", ""] {
            let steps = json!([
                {"kind":"STEP_KIND_AGENT","toolCalls":[{"id":"a","name":"read","arguments":raw}]},
                {"kind":"STEP_KIND_TOOL","toolCallId":"a","parts":[{"text":"error"}]}
            ]);
            let request = body(API, "gpt-5", json!({}), steps);
            assert_eq!(request["input"][0]["arguments"], "{}");
        }
    }

    fn added() -> Value {
        json!({"type":"response.output_item.added","output_index":0,
            "item":{"type":"custom_tool_call","call_id":"c","name":"run_code","id":"i"}})
    }

    fn delta(text: &str) -> Value {
        json!({"type":"response.custom_tool_call_input.delta","output_index":0,"item_id":"i","delta":text})
    }

    fn item_done(text: &str) -> Value {
        json!({"type":"response.output_item.done","output_index":0,
            "item":{"type":"custom_tool_call","call_id":"c","name":"run_code","id":"i","input":text}})
    }

    fn decoded(frames: &[Value]) -> Value {
        let mut decoder = Decoder::new(API);
        let mut events = Vec::new();
        for frame in frames {
            let response = decoder.push(&sse(frame.clone()));
            assert!(response.error.as_ref().is_none(), "{:?}", response.error);
            events.extend(response.events);
        }
        let calls = calls(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "c");
        assert_eq!(calls[0].name, "run_code");
        serde_json::from_str(&calls[0].arguments).unwrap()
    }

    #[test]
    fn streamed_source_is_normalized_once_without_altering_inner_literals_or_fences() {
        let js = "const s = 'x'; print(\"hi\", `hello ${s}`);";
        let multi = "```js\none()\n```\n```js\ntwo()\n```";
        let literal = "const text = `\n```js\nsnippet\n```\n`;";
        for (raw, expected) in [
            (js.to_owned(), json!({"code":js})),
            (
                format!("// @desc: Greet\n{js}"),
                json!({"code":js,"description":"Greet"}),
            ),
            (
                format!("```js\r\n// @desc: Hello\r\n{js}\r\n```"),
                json!({"code":js,"description":"Hello"}),
            ),
            (
                json!({"code":js,"description":" Wrapped "}).to_string(),
                json!({"code":js,"description":"Wrapped"}),
            ),
            (
                r#"{"code":"// @desc: Wrapped\ngo()","description":null}"#.into(),
                json!({"code":"go()","description":"Wrapped"}),
            ),
            (multi.into(), json!({"code":multi})),
            (literal.into(), json!({"code":literal})),
        ] {
            let (left, right) = raw.split_at(raw.len() / 2);
            let result = decoded(&[
                added(),
                delta(left),
                delta(right),
                json!({"type":"response.custom_tool_call_input.done","output_index":0,"input":"ignored"}),
                item_done("ignored"),
                json!({"type":"response.completed","response":{}}),
            ]);
            assert_eq!(result, expected, "{raw}");
        }
    }

    #[test]
    fn custom_input_can_arrive_without_deltas() {
        let expected = json!({"code":"go()"});
        assert_eq!(decoded(&[added(), item_done("go()")]), expected);
        let done =
            json!({"type":"response.custom_tool_call_input.done","output_index":0,"input":"go()"});
        assert_eq!(decoded(&[added(), done]), expected);
        let mut initial = added();
        initial["item"]["input"] = json!("go()");
        assert_eq!(decoded(&[initial, item_done("")]), expected);
        for raw in [
            r#"{"code":"go()","extra":1}"#,
            r#"{"code":"go()","description":42}"#,
            "```js other\ngo()\n```",
        ] {
            assert_eq!(decoded(&[added(), item_done(raw)]), json!({"code":raw}));
        }
    }

    #[test]
    fn only_token_exhaustion_can_end_a_response_with_an_unfinished_custom_call() {
        let mut decoder = Decoder::new(API);
        let mut events = Vec::new();
        for frame in [
            added(),
            delta("go("),
            json!({"type":"response.incomplete",
            "response":{"incomplete_details":{"reason":"max_output_tokens"}}}),
        ] {
            let response = decoder.push(&sse(frame));
            assert!(response.error.as_ref().is_none());
            events.extend(response.events);
        }
        assert!(calls(&events).is_empty());
        assert_eq!(
            done_of(&events).unwrap().stop_reason,
            types::StopReason::MaxTokens
        );
        assert!(decoder.finish().error.as_ref().is_none());
        for frame in [
            json!({"type":"response.completed","response":{}}),
            json!({"type":"response.function_call_arguments.delta","output_index":0,"delta":"{}"}),
            json!({"type":"response.function_call_arguments.done","output_index":0,"arguments":"{}"}),
        ] {
            let mut decoder = Decoder::new(API);
            assert!(decoder.push(&sse(added())).error.as_ref().is_none());
            assert!(decoder.push(&sse(frame)).error.as_ref().is_some());
        }
    }

    fn normalized(raw: &str) -> Value {
        serde_json::from_str(&custom_tools::normalize_run_code_input(raw)).unwrap()
    }

    #[test]
    fn natural_leading_comment_becomes_description_when_code_follows() {
        assert_eq!(
            normalized("// Check wait parity\nawait tools.read({path:'a'})"),
            json!({"code": "await tools.read({path:'a'})", "description": "Check wait parity"})
        );
        assert_eq!(
            normalized("// @desc: Greet\nprint(1)"),
            json!({"code": "print(1)", "description": "Greet"})
        );
        assert_eq!(
            normalized("// Check wait parity\r\nprint(1)"),
            json!({"code": "print(1)", "description": "Check wait parity"})
        );
        assert_eq!(
            normalized("// @desc:   \nprint(1)"),
            json!({"code": "print(1)"})
        );
    }

    #[test]
    fn directives_pragmas_urls_and_commented_out_code_are_not_descriptions() {
        for raw in [
            "// @input: content <<'EOF'\nfoo\nEOF\nawait tools.write({})",
            "// @ts-ignore\nprint(1)",
            "// @vite-ignore\nprint(1)",
            "// eslint-disable-next-line\nprint(1)",
            "// ESLINT-DISABLE-NEXT-LINE\nprint(1)",
            "// prettier-ignore\nprint(1)",
            "// deno-lint-ignore\nprint(1)",
            "// biome-ignore lint rule\nprint(1)",
            "// region setup\nprint(1)",
            "// endregion\nprint(1)",
            "// # sourceURL=x.js\nprint(1)",
            "// https://example.com\nprint(1)",
            "// const x = 1;\nprint(1)",
            "// await tools.read(...)\nprint(1)",
            "// tools.shell(...)\nprint(1)",
            "// if (ok) {\nprint(1)",
            "///* doc */\nprint(1)",
            "//! inner doc\nprint(1)",
            "// #!shebang\nprint(1)",
        ] {
            assert_eq!(normalized(raw), json!({"code": raw}), "{raw}");
        }
    }

    #[test]
    fn line_terminators_after_a_leading_comment_never_drop_executable_code() {
        for raw in [
            "// Calculate total\u{2028}const total = 42;\nreturn total",
            "// Calculate total\u{2029}const total = 42;\nreturn total",
            "// Calculate total\rconst total = 42;\nreturn total",
        ] {
            let parsed: Value =
                serde_json::from_str(&custom_tools::normalize_custom_call_input("run_code", raw))
                    .unwrap();
            assert_eq!(parsed, json!({"code": raw}), "{raw}");
        }
    }

    #[test]
    fn comment_only_scripts_are_never_stripped() {
        for raw in ["// Just a comment", "// Just a comment\n  \n"] {
            assert_eq!(normalized(raw), json!({"code": raw}), "{raw}");
        }
    }

    #[test]
    fn descriptions_clamp_to_120_unicode_scalar_values() {
        let long = "é".repeat(130);
        let raw = format!("// {long}\nprint(1)");
        assert_eq!(
            normalized(&raw),
            json!({"code": "print(1)", "description": "é".repeat(120)})
        );
        let directive = format!("// @desc: {long}\nprint(1)");
        assert_eq!(
            normalized(&directive),
            json!({"code": "print(1)", "description": "é".repeat(120)})
        );
        let spaced = format!("// {long}   tail\nprint(1)");
        assert_eq!(
            normalized(&spaced),
            json!({"code": "print(1)", "description": "é".repeat(120)})
        );
    }

    #[test]
    fn custom_deltas_share_the_streams_held_byte_limit() {
        let mut decoder = Decoder::with_max(API, 1024);
        let chunk = sse(delta(&"a".repeat(520)));
        assert!(decoder.push(&sse(added())).error.as_ref().is_none());
        assert!(decoder.push(&chunk).error.as_ref().is_none());
        assert!(decoder.push(&chunk).error.as_ref().is_some());
    }
}

mod effort_tests {
    use serde_json::{Value, json};

    use super::super::*;

    fn body_for(settings: Value) -> Value {
        crate::test_support::encoded_body(
            json!({"modelRef": "openai/o3", "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}], "settings": settings}),
            "https://api.openai.com/v1",
            encode,
        )
    }

    #[test]
    fn effort_setting_maps_to_reasoning_effort_and_summary() {
        let off = body_for(json!({"effort": "off"}));
        assert!(off.get("reasoning").is_none(), "off omits reasoning: {off}");

        for (level, expected) in [
            ("minimal", "minimal"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
        ] {
            let body = body_for(json!({"effort": level}));
            assert_eq!(
                body["reasoning"],
                json!({"effort": expected, "summary": "auto"}),
                "{level}"
            );
        }

        let max = json!({"modelRef": "openai/o3", "settings": {"effort": "max"}});
        let max = crate::test_support::encoded_with(max, "https://api.openai.com/v1", encode);
        assert!(
            max.error.as_ref().is_some(),
            "max is never sent as another level"
        );

        // Explicit reasoning_effort takes precedence over generic effort.
        let explicit = body_for(json!({"effort": "high", "reasoning_effort": "low"}));
        assert_eq!(explicit["reasoning"], json!({"effort": "low"}));

        // Explicit summary is preserved alongside mapped effort, and explicit `false` suppresses auto summary.
        let custom_summary = body_for(json!({"effort": "high", "reasoning_summary": "concise"}));
        assert_eq!(
            custom_summary["reasoning"],
            json!({"effort": "high", "summary": "concise"})
        );

        let no_summary = body_for(json!({"effort": "high", "reasoning_summary": false}));
        assert_eq!(no_summary["reasoning"], json!({"effort": "high"}));

        // Blank explicit `reasoning_effort` falls back to generic `effort`.
        let blank_explicit = body_for(json!({"effort": "medium", "reasoning_effort": "  "}));
        assert_eq!(
            blank_explicit["reasoning"],
            json!({"effort": "medium", "summary": "auto"})
        );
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
            let joined: Value =
                serde_json::from_str(&tool_spec(&tool, &json!({})).unwrap()).unwrap();
            assert_eq!(joined["description"], json!(expected));
        }
    }
}

mod websocket_tests {
    use serde_json::{Value, json};

    use super::super::*;

    fn encoded(settings: Value, base: &str) -> types::EncodeResponse {
        crate::test_support::encoded_with(
            json!({"modelRef": "openai/gpt-5", "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}], "settings": settings}),
            base,
            encode,
        )
    }

    fn decoded(decoder: &mut Decoder, bytes: &[u8]) -> Vec<Value> {
        let response = decoder.push(bytes);
        assert!(response.error.as_ref().is_none(), "{:?}", response.error);
        crate::test_support::events_json(&response.events)
    }

    #[test]
    fn ws_endpoint_converts_schemes_and_keeps_the_responses_suffix() {
        for (base, expected) in [
            (
                "https://api.openai.com/v1",
                "wss://api.openai.com/v1/responses",
            ),
            (
                "http://localhost:8080/v1",
                "ws://localhost:8080/v1/responses",
            ),
            (
                "wss://api.openai.com/v1/responses",
                "wss://api.openai.com/v1/responses",
            ),
            ("ws://localhost/v1", "ws://localhost/v1/responses"),
        ] {
            assert_eq!(ws_endpoint(base), expected, "{base}");
        }
        // A ws address shares its http form's realm.
        assert_eq!(
            realm("wss://api.openai.com/v1"),
            realm("https://api.openai.com/v1")
        );
        assert_eq!(realm("ws://localhost:8080"), realm("http://localhost:8080"));
    }

    #[test]
    fn websocket_transport_sends_a_flat_response_create_event() {
        let encoded = encoded(
            json!({"transport": "websocket", "previous_response_id": "resp_1", "stream_id": "ws-1"}),
            "https://api.openai.com/v1/",
        );
        let http = crate::test_support::http(&encoded);
        assert_eq!(http.url, "wss://api.openai.com/v1/responses");
        // The stream id travels in the event, never as a header.
        assert_eq!(
            crate::test_support::header_pairs(&encoded),
            [
                ("content-type".to_string(), "application/json".to_string()),
                ("accept".to_string(), "application/json".to_string())
            ]
        );
        let frame: Value = serde_json::from_slice(&http.body).unwrap();
        assert_eq!(frame["type"], "response.create");
        assert_eq!(frame["stream_id"], "ws-1");
        assert_eq!(frame["model"], "gpt-5");
        assert_eq!(frame["previous_response_id"], "resp_1");
        assert_eq!(frame["input"][0]["content"][0]["text"], "hi");
        assert!(frame.get("stream").is_none(), "{frame}");
        assert!(frame.get("response").is_none(), "{frame}");
    }

    #[test]
    fn a_wss_base_url_alone_selects_websocket_mode_without_a_stream_id() {
        let encoded = encoded(json!({"stream_id": ""}), "wss://api.openai.com/v1");
        let http = crate::test_support::http(&encoded);
        assert_eq!(http.url, "wss://api.openai.com/v1/responses");
        assert_eq!(
            crate::test_support::header_pairs(&encoded),
            [
                ("content-type".to_string(), "application/json".to_string()),
                ("accept".to_string(), "application/json".to_string())
            ]
        );
        let frame: Value = serde_json::from_slice(&http.body).unwrap();
        assert_eq!(frame["type"], "response.create");
        assert_eq!(frame["model"], "gpt-5");
        assert!(frame.get("stream_id").is_none(), "{frame}");
        assert!(frame.get("previous_response_id").is_none(), "{frame}");
        assert!(frame.get("stream").is_none(), "{frame}");
    }

    #[test]
    fn a_websocket_frame_never_carries_stream_or_background() {
        let encoded = encoded(
            json!({"transport": "websocket", "background": true}),
            "https://api.openai.com/v1",
        );
        let frame = crate::test_support::body_of(&encoded);
        assert_eq!(frame["type"], "response.create");
        assert!(frame.get("stream").is_none(), "{frame}");
        assert!(frame.get("background").is_none(), "{frame}");
    }

    #[test]
    fn http_sse_mode_is_unchanged() {
        let encoded = encoded(
            json!({"previous_response_id": "resp_1", "stream_id": "ws-1"}),
            "https://api.openai.com/v1",
        );
        let http = crate::test_support::http(&encoded);
        assert_eq!(http.url, "https://api.openai.com/v1/responses");
        assert_eq!(
            crate::test_support::header_pairs(&encoded),
            [
                ("content-type".to_string(), "application/json".to_string()),
                ("accept".to_string(), "text/event-stream".to_string())
            ]
        );
        let body: Value = serde_json::from_slice(&http.body).unwrap();
        assert!(body.get("type").is_none(), "{body}");
        assert!(body.get("stream_id").is_none(), "{body}");
        assert_eq!(body["stream"], true);
        assert_eq!(body["model"], "gpt-5");
        assert_eq!(body["previous_response_id"], "resp_1");
    }

    #[test]
    fn raw_websocket_frames_decode_and_capture_the_response_id() {
        let realm = realm("wss://api.openai.com/v1").unwrap();
        let mut decoder = Decoder::new(&realm);
        let frames = [
            json!({"type": "response.created", "response": {"id": "resp_ws_1", "status": "in_progress"}}),
            json!({"type": "response.output_text.delta", "output_index": 0, "delta": "Hel"}),
            json!({"type": "response.output_text.delta", "output_index": 0, "delta": "lo"}),
            json!({"type": "response.completed", "response": {"id": "resp_ws_1", "status": "completed",
                "usage": {"input_tokens": 5, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 3}}}}),
        ];
        let mut events = Vec::new();
        let mut stream = String::new();
        for frame in &frames {
            stream.push_str(&frame.to_string());
            stream.push('\n');
        }
        // Split mid-frame to prove a frame held across pushes decodes the same.
        let (head, tail) = stream.as_bytes().split_at(stream.len() / 2);
        events.extend(decoded(&mut decoder, head));
        assert_eq!(decoder.response_id(), Some("resp_ws_1"));
        events.extend(decoded(&mut decoder, tail));
        assert_eq!(events[0]["textDelta"], "Hel");
        assert_eq!(events[1]["textDelta"], "lo");
        assert_eq!(events[2]["usage"]["promptTokens"], "5");
        assert_eq!(events[2]["usage"]["cachedTokens"], "3");
        assert_eq!(events[3]["done"]["stopReason"], "STOP_REASON_END_TURN");
        assert_eq!(events.len(), 4, "{events:?}");
        assert_eq!(decoder.response_id(), Some("resp_ws_1"));
        assert!(decoder.finish().error.as_ref().is_none());
    }

    #[test]
    fn a_last_websocket_frame_without_its_newline_still_completes() {
        let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
        let frame = json!({"type": "response.completed", "response": {"id": "resp_2"}}).to_string();
        assert!(decoded(&mut decoder, frame.as_bytes()).is_empty());
        let finished = decoder.finish();
        assert!(finished.error.as_ref().is_none(), "{:?}", finished.error);
        let done = serde_json::to_value(&finished.events[0]).unwrap();
        assert_eq!(done["done"]["stopReason"], "STOP_REASON_END_TURN");
        assert_eq!(decoder.response_id(), Some("resp_2"));
    }

    #[test]
    fn sse_frames_still_decode_on_the_same_decoder() {
        let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
        let mut bytes = String::new();
        bytes.push_str("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_sse\"}}\n\n");
        bytes.push_str("data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n");
        bytes.push_str(
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_sse\"}}\n\n",
        );
        let events = decoded(&mut decoder, bytes.as_bytes());
        assert_eq!(events[0]["textDelta"], "ok");
        assert_eq!(events[1]["done"]["stopReason"], "STOP_REASON_END_TURN");
        assert_eq!(decoder.response_id(), Some("resp_sse"));
    }

    #[test]
    fn unreplayable_continuations_are_distinct_from_other_client_errors() {
        for message in [
            "Persisted response contains hosted-tool, compaction, or unverifiable hidden reasoning state that Rustponses cannot replay. \
             Start a new response or use the Python Responses service for this continuation.",
            "Cannot replay persisted response",
            "Unable to replay persisted response",
            "Persisted response unavailable. Start a new response.",
            "Cannot replay previous_response_id",
            "Unable to replay previous_response_id",
            "PREVIOUS_RESPONSE_ID is unsupported",
        ] {
            assert!(
                is_previous_response_not_found_error(None, message),
                "{message}"
            );
        }
        for message in [
            "invalid model",
            "context_length_exceeded",
            "unsupported model",
            "cannot replay tool output",
            "start a new response",
            "persisted response is too large",
            "invalid_encrypted_content",
        ] {
            assert!(
                !is_previous_response_not_found_error(Some("invalid_request_error"), message),
                "{message}"
            );
        }
    }

    #[test]
    fn a_websocket_error_frame_is_classified() {
        let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
        let frame = json!({"type": "error", "error": {"type": "invalid_request_error", "code": "previous_response_not_found",
            "message": "Previous response not found"}});
        let response = decoder.push(format!("{frame}\n").as_bytes());
        let error = serde_json::to_value(response.error.as_ref().expect("an error")).unwrap();
        assert_eq!(error["failureClass"], "terminal", "{error}");
    }
}

mod continuation_tests {
    use serde_json::{Value, json};

    use super::super::*;

    /// The body of a second turn: `developer`, `<project_rules>`, the first turn's user and assistant
    /// messages, then the new user message.
    fn second_turn(settings: Value) -> Value {
        crate::test_support::encoded_body(
            json!({
                "modelRef": "openai/gpt-6",
                "blocks": [
                    {"id": "base", "order": 0, "content": "stable system"},
                    {"id": "toshi.rules", "order": 1, "content": "Use tabs."}
                ],
                "steps": [
                    {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
                    {"kind": "STEP_KIND_AGENT", "parts": [{"text": "hello"}]},
                    {"kind": "STEP_KIND_USER", "parts": [{"text": "next"}]},
                ],
                "settings": settings,
            }),
            "https://api.openai.com/v1",
            encode,
        )
    }

    #[test]
    fn a_valid_offset_sends_only_the_delta_with_the_previous_response_id() {
        let full = second_turn(json!({}))["input"].clone();
        assert_eq!(full.as_array().unwrap().len(), 5, "{full}");
        for transport in ["sse", "websocket"] {
            let body = second_turn(json!({
                "transport": transport, "previous_response_id": "resp_1", "previous_response_input_offset": 4
            }));
            assert_eq!(body["previous_response_id"], "resp_1", "{body}");
            assert_eq!(body["input"], json!([full[4]]), "{body}");
            assert_eq!(body["input"][0]["content"][0]["text"], "next", "{body}");
            assert_eq!(
                body.get("type").is_some(),
                transport == "websocket",
                "{body}"
            );
            assert_eq!(
                body.get("stream").is_none(),
                transport == "websocket",
                "{body}"
            );
        }
        let smallest = second_turn(
            json!({"previous_response_id": "resp_1", "previous_response_input_offset": 1}),
        );
        assert_eq!(
            smallest["input"].as_array().unwrap()[..],
            full.as_array().unwrap()[1..]
        );
    }

    #[test]
    fn an_invalid_or_stale_offset_fails_closed_to_the_full_input() {
        let full = second_turn(json!({}))["input"].clone();
        for offset in [
            json!(0),
            json!(5),
            json!(6),
            json!(-1),
            json!("2"),
            json!(1.5),
            json!(true),
            Value::Null,
        ] {
            let body = second_turn(
                json!({"previous_response_id": "resp_1", "previous_response_input_offset": offset}),
            );
            assert!(
                body.get("previous_response_id").is_none(),
                "{offset}: {body}"
            );
            assert_eq!(body["input"], full, "{offset}");
        }
    }

    #[test]
    fn an_offset_without_a_previous_response_id_is_ignored() {
        let full = second_turn(json!({}))["input"].clone();
        for settings in [
            json!({"previous_response_input_offset": 4}),
            json!({"previous_response_id": "", "previous_response_input_offset": 4}),
        ] {
            let body = second_turn(settings);
            assert!(body.get("previous_response_id").is_none(), "{body}");
            assert_eq!(body["input"], full);
        }
    }
}

mod prompt_cache_tests {
    use serde_json::{Value, json};

    use super::super::*;

    fn encoded(settings: Value) -> (Value, Vec<(String, String)>) {
        crate::test_support::encoded_body_and_headers(
            json!({
                "modelRef": "openai/gpt-6",
                "blocks": [
                    {"order": 1, "content": "stable system"},
                    {"order": 8, "content": "volatile notes", "cache": "CACHE_CLASS_VOLATILE"}
                ],
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
                "settings": settings,
            }),
            "https://api.openai.com/v1",
            encode,
        )
    }

    #[test]
    fn prompt_cache_options_sit_beside_the_legacy_retention() {
        let (body, _) = encoded(json!({"prompt_cache_ttl": " 30m ", "prompt_cache_prewarm": true}));
        assert_eq!(
            body["prompt_cache_options"],
            json!({"ttl": "30m", "prewarm": true})
        );
        assert!(body.get("prompt_cache_retention").is_none(), "{body}");

        let (ttl_only, _) =
            encoded(json!({"prompt_cache_ttl": "12h", "prompt_cache_prewarm": false}));
        assert_eq!(ttl_only["prompt_cache_options"], json!({"ttl": "12h"}));

        let (legacy, _) =
            encoded(json!({"prompt_cache_retention": "in_memory", "prompt_cache_ttl": "  "}));
        assert_eq!(legacy["prompt_cache_retention"], "in_memory");
        assert!(legacy.get("prompt_cache_options").is_none(), "{legacy}");

        let (extended, _) = encoded(json!({"extended_prompt_cache_retention": true}));
        assert_eq!(extended["prompt_cache_retention"], "24h");

        let (disabled, _) = encoded(
            json!({"prompt_cache_ttl": "30m", "prompt_cache_prewarm": true, "cache_retention": "off"}),
        );
        assert!(disabled.get("prompt_cache_options").is_none(), "{disabled}");
    }

    #[test]
    fn a_breakpoint_marks_the_stable_prefix_but_never_the_volatile_notes() {
        for setting in [json!(8), json!({"before_block": 8})] {
            let (body, _) = encoded(json!({"prompt_cache_breakpoint_before_block": setting}));
            let input = body["input"].as_array().unwrap();
            assert_eq!(input.len(), 3, "{body}");
            assert_eq!(input[1]["content"][0]["text"], "hi");
            assert_eq!(
                input[1]["content"][0]["prompt_cache_breakpoint"],
                json!({"mode": "explicit"}),
                "{body}"
            );
            assert_eq!(input[2]["content"][0]["text"], "volatile notes");
            assert!(
                input[2]["content"][0]
                    .get("prompt_cache_breakpoint")
                    .is_none(),
                "{body}"
            );
            assert!(
                input[0]["content"][0]
                    .get("prompt_cache_breakpoint")
                    .is_none(),
                "{body}"
            );
        }
        let (unset, _) = encoded(json!({}));
        assert!(
            !unset.to_string().contains("prompt_cache_breakpoint"),
            "{unset}"
        );
        let (disabled, _) = encoded(
            json!({"prompt_cache_breakpoint_before_block": 8, "disable_prompt_cache_writes": true}),
        );
        assert!(
            !disabled.to_string().contains("prompt_cache_breakpoint"),
            "{disabled}"
        );
    }

    /// The per-repo project rules (`toshi.rules`) ride in a durable user message right after the `developer`
    /// message, so the developer message stays byte-identical across repositories and the rules stay in the
    /// cached prefix, ahead of the breakpoint and the volatile notes.
    #[test]
    fn project_rules_block_rides_as_durable_user_prefix_after_developer() {
        let input_of = |rules: &[(&str, &str)]| -> Vec<Value> {
            let mut blocks = vec![
                json!({"id": "base", "order": 0, "content": "base"}),
                json!({"id": "sysinfo", "order": 2, "content": "sysinfo"}),
                json!({"id": "notes", "order": 8, "content": "volatile notes", "cache": "CACHE_CLASS_VOLATILE"}),
            ];
            for (id, content) in rules {
                blocks.push(json!({"id": id, "order": 1, "content": content}));
            }
            let resp = crate::test_support::encoded_with(
                json!({
                    "modelRef": "openai/gpt-6",
                    "blocks": blocks,
                    "steps": [
                        {"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]},
                        {"kind": "STEP_KIND_AGENT", "parts": [{"text": "hello"}]},
                        {"kind": "STEP_KIND_USER", "parts": [{"text": "next"}]},
                    ],
                    "settings": {"prompt_cache_breakpoint_before_block": 8},
                }),
                "https://api.openai.com/v1",
                encode,
            );
            assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
            crate::test_support::body_of(&resp)["input"]
                .as_array()
                .expect("input")
                .clone()
        };
        let without = input_of(&[]);
        let first = input_of(&[("toshi.rules", "Use tabs.")]);
        let second = input_of(&[
            ("toshi.rules", "Use spaces."),
            ("toshi.rules#nested", "Run the checks."),
        ]);
        let blank = input_of(&[("toshi.rules", "  \n\t ")]);

        for input in [&without, &first, &second, &blank] {
            assert_eq!(input[0]["role"], "developer", "{input:?}");
            assert_eq!(
                input[0]["content"],
                json!([{"type": "input_text", "text": "base\n\nsysinfo"}]),
                "{input:?}"
            );
            let last = input.last().expect("a last item");
            assert_eq!(last["role"], "user");
            assert_eq!(
                last["content"],
                json!([{"type": "input_text", "text": "volatile notes"}]),
                "notes trail"
            );
            let marked = &input[input.len() - 2];
            assert_eq!(marked["content"][0]["text"], "next");
            assert_eq!(
                marked["content"][0]["prompt_cache_breakpoint"],
                json!({"mode": "explicit"}),
                "{input:?}"
            );
        }
        assert_eq!(first[0], without[0]);
        assert_eq!(second[0], without[0]);
        assert_eq!(first[1]["role"], "user");
        assert_eq!(
            first[1]["content"],
            json!([{"type": "input_text", "text": "<project_rules>\nUse tabs.\n</project_rules>"}])
        );
        assert!(
            first[1]["content"][0]
                .get("prompt_cache_breakpoint")
                .is_none(),
            "{first:?}"
        );
        assert_eq!(
            second[1]["content"],
            json!([{"type": "input_text", "text": "<project_rules>\nUse spaces.\n\nRun the checks.\n</project_rules>"}])
        );
        assert_eq!(
            first[2..],
            without[1..],
            "the conversation follows the rules unchanged"
        );
        assert_eq!(second[2..], without[1..]);
        assert_eq!(first[2]["content"][0]["text"], "hi");
        assert_eq!(
            blank, without,
            "whitespace-only rules emit no <project_rules> message"
        );
        assert!(
            !without
                .iter()
                .any(|item| item.to_string().contains("<project_rules>"))
        );
    }
    #[test]
    fn a_breakpoint_skips_output_text_and_non_content_items() {
        // Standalone non-content item (`function_call_output`) must never receive a breakpoint.
        let mut only_tool_output =
            vec![json!({"type": "function_call_output", "call_id": "c", "output": "x"})];
        mark_prompt_cache_breakpoint(&mut only_tool_output);
        assert!(
            only_tool_output[0].get("prompt_cache_breakpoint").is_none(),
            "{only_tool_output:?}"
        );

        // Tool-result continuation after assistant `output_text` + `function_call` + `function_call_output`
        // must mark the prior eligible `input_text` block, never `output_text` or `function_call_output`.
        let mut continuation = vec![
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "inspect main.rs"}]}),
            json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "reading file"}]}),
            json!({"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "c1", "output": "fn main() {}"}),
        ];
        mark_prompt_cache_breakpoint(&mut continuation);
        assert_eq!(
            continuation[0]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode": "explicit"})
        );
        assert!(
            continuation[1]["content"][0]
                .get("prompt_cache_breakpoint")
                .is_none()
        );
        assert!(continuation[2].get("prompt_cache_breakpoint").is_none());
        assert!(continuation[3].get("prompt_cache_breakpoint").is_none());
    }

    #[test]
    fn tool_continuation_encode_marks_prior_input_text_and_never_output_text_or_tool_output() {
        let resp = crate::test_support::encoded_with(
            json!({
                "modelRef": "openai/gpt-5",
                "blocks": [
                    {"id": "toshi.context.base", "order": 100, "cache": "CACHE_CLASS_STABLE", "content": "base"},
                    {"id": "toshi.context.notes", "order": 800, "cache": "CACHE_CLASS_VOLATILE", "content": "volatile"}
                ],
                "steps": [
                    {"kind": "STEP_KIND_USER", "parts": [{"text": "check repo"}]},
                    {
                        "kind": "STEP_KIND_AGENT",
                        "parts": [{"text": "running read"}],
                        "toolCalls": [{"id": "call_1", "name": "read", "input": {"path": "main.rs"}}]
                    },
                    {"kind": "STEP_KIND_TOOL", "toolCallId": "call_1", "parts": [{"text": "fn main() {}"}]}
                ],
                "settings": {"prompt_cache_breakpoint_before_block": 8}
            }),
            "https://api.openai.com/v1",
            encode,
        );
        assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
        let body = crate::test_support::body_of(&resp);
        let input = body["input"].as_array().expect("input");
        let mut marked_types = Vec::new();
        for item in input {
            assert!(
                item.get("prompt_cache_breakpoint").is_none(),
                "non-content item must never carry breakpoint: {item}"
            );
            if let Some(content) = item.get("content").and_then(Value::as_array) {
                for part in content {
                    if let Some(bp) = part.get("prompt_cache_breakpoint") {
                        assert_eq!(bp, &json!({"mode": "explicit"}));
                        marked_types.push((
                            item["role"].as_str().unwrap_or_default().to_owned(),
                            part["type"].as_str().unwrap_or_default().to_owned(),
                            part["text"].as_str().unwrap_or_default().to_owned(),
                        ));
                    }
                }
            }
        }
        assert_eq!(
            marked_types,
            vec![(
                "user".to_owned(),
                "input_text".to_owned(),
                "check repo".to_owned()
            )],
            "only the prior user input_text block before assistant output_text/function_call_output is marked: {body}"
        );
    }

    #[test]
    fn assembled_openai_responses_request_encodes_explicit_object_breakpoint_before_volatile_notes()
    {
        let resp = crate::test_support::encoded_with(
            json!({
                "modelRef": "openai/gpt-5",
                "blocks": [
                    {"id": "toshi.context.base", "order": 100, "cache": "CACHE_CLASS_STABLE", "content": "base prompt"},
                    {"id": "toshi.context.notes", "order": 800, "cache": "CACHE_CLASS_VOLATILE", "content": "turn note"}
                ],
                "steps": [
                    {"kind": "STEP_KIND_USER", "parts": [{"text": "inspect main.rs"}]}
                ],
                "settings": {"prompt_cache_breakpoint_before_block": 8}
            }),
            "https://api.openai.com/v1",
            encode,
        );
        assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
        let body = crate::test_support::body_of(&resp);
        let input = body["input"].as_array().expect("input");
        assert_eq!(input.len(), 3, "{body}");
        assert_eq!(input[0]["role"], "developer");
        assert!(
            input[0]["content"][0]
                .get("prompt_cache_breakpoint")
                .is_none(),
            "{body}"
        );
        assert_eq!(input[1]["role"], "user");
        assert_eq!(input[1]["content"][0]["text"], "inspect main.rs");
        assert_eq!(
            input[1]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode": "explicit"}),
            "OpenAI Responses requires object {{\"mode\": \"explicit\"}}, never boolean true: {body}"
        );
        assert_eq!(input[2]["role"], "user");
        assert_eq!(input[2]["content"][0]["text"], "turn note");
        assert!(
            input[2]["content"][0]
                .get("prompt_cache_breakpoint")
                .is_none(),
            "volatile notes never marked: {body}"
        );
    }

    #[test]
    fn comparison_response_id_is_sent_when_set() {
        let (body, _) = encoded(json!({"comparison_response_id": " resp_cmp "}));
        assert_eq!(body["comparison_response_id"], "resp_cmp");
        let (blank, _) = encoded(json!({"comparison_response_id": " "}));
        assert!(blank.get("comparison_response_id").is_none(), "{blank}");
    }

    #[test]
    fn a_session_id_header_is_added_only_when_set() {
        let defaults = crate::test_support::json_header_pairs("text/event-stream");
        assert_eq!(encoded(json!({})).1, defaults);
        assert_eq!(encoded(json!({"session_id": "  "})).1, defaults);
        assert_eq!(encoded(json!({"session_id": "a\r\nx-evil: 1"})).1, defaults);
        let mut with = defaults.clone();
        with.push(("session-id".to_string(), "sess-1".to_string()));
        assert_eq!(encoded(json!({"session_id": "sess-1"})).1, with);
        assert_eq!(
            encoded(json!({"session_affinity_header": "sess-1"})).1,
            with
        );
        // An invalid `session_id` does not hide a valid affinity header.
        assert_eq!(
            encoded(json!({"session_id": "bad\nid", "session_affinity_header": "sess-1"})).1,
            with
        );
        assert_eq!(
            encoded(json!({"session_id": "  ", "session_affinity_header": "sess-1"})).1,
            with
        );
    }

    fn session_header(headers: &[(String, String)]) -> Option<&str> {
        headers
            .iter()
            .find(|(name, _)| name == "session-id")
            .map(|(_, value)| value.as_str())
    }

    #[test]
    fn disabled_cache_writes_keep_the_key_but_drop_every_write_directive() {
        let (body, headers) = encoded(json!({
            "disable_prompt_cache_writes": true,
            "prompt_cache_key": "parent-1",
            "prompt_cache_retention": "24h",
            "prompt_cache_ttl": "30m",
            "prompt_cache_breakpoint_before_block": 8
        }));
        assert_eq!(body["prompt_cache_key"], "parent-1", "{body}");
        assert!(body.get("prompt_cache_retention").is_none(), "{body}");
        assert!(body.get("prompt_cache_options").is_none(), "{body}");
        assert!(
            !body.to_string().contains("prompt_cache_breakpoint"),
            "{body}"
        );
        assert_eq!(session_header(&headers), Some("parent-1"));

        // Caching off drops the key and the key-derived header; an explicit session_id still routes.
        let (off, off_headers) =
            encoded(json!({"cache_retention": "none", "prompt_cache_key": "sess-1"}));
        assert!(off.get("prompt_cache_key").is_none(), "{off}");
        assert_eq!(session_header(&off_headers), None);
        let (_, routed) = encoded(
            json!({"cache_retention": "none", "prompt_cache_key": "sess-1", "session_id": "sess-9"}),
        );
        assert_eq!(session_header(&routed), Some("sess-9"));

        // prompt_cache_affinity_header is read too, and a key with a line break is never a header.
        let (_, affinity) =
            encoded(json!({"prompt_cache_affinity_header": "aff-1", "prompt_cache_key": "k"}));
        assert_eq!(session_header(&affinity), Some("aff-1"));
        let (_, bad) = encoded(json!({"prompt_cache_key": "bad\nkey"}));
        assert_eq!(session_header(&bad), None);
    }

    #[test]
    fn a_server_that_opts_out_of_prompt_cache_key_still_gets_the_session_header() {
        let resp = crate::test_support::encoded_with(
            json!({
                "modelRef": "custom/model",
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
                "settings": {"compatibility": {"prompt_cache_key": false}, "prompt_cache_key": "sess-1"},
            }),
            "https://llm.example.com/v1",
            encode,
        );
        assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
        let body = crate::test_support::body_of(&resp);
        assert!(body.get("prompt_cache_key").is_none(), "{body}");
        assert_eq!(
            session_header(&crate::test_support::header_pairs(&resp)),
            Some("sess-1")
        );

        let (explicit_off, _) =
            encoded(json!({"supports_prompt_cache_key": false, "prompt_cache_key": "sess-1"}));
        assert!(
            explicit_off.get("prompt_cache_key").is_none(),
            "{explicit_off}"
        );
    }

    fn completed(response: Value) -> Vec<Value> {
        let mut decoder = Decoder::new("openai-responses@https://api.openai.com");
        let frame = json!({"type": "response.completed", "response": response});
        let reply = decoder.push(format!("data: {frame}\n\n").as_bytes());
        assert!(reply.error.as_ref().is_none(), "{:?}", reply.error);
        crate::test_support::events_json(&reply.events)
    }

    #[test]
    fn prompt_cache_diagnostics_become_usage_units() {
        let events = completed(
            json!({"id": "r", "usage": {"input_tokens": 10, "output_tokens": 2,
            "input_tokens_details": {"cached_tokens": 4}},
            "prompt_cache_diagnostics": {"cache_missed_input_tokens": 6, "cache_miss_reason": " prefix_changed "}}),
        );
        assert_eq!(events[0]["usage"]["promptTokens"], "10");
        assert_eq!(events[0]["usage"]["cachedTokens"], "4");
        assert_eq!(
            events[0]["usage"]["units"],
            json!({"cache_missed_input_tokens": 6.0, "cache_miss_reason:prefix_changed": 1.0})
        );
        assert_eq!(events[1]["done"]["stopReason"], "STOP_REASON_END_TURN");
        assert!(events[1]["done"].get("stopDetail").is_none(), "{events:?}");

        // Diagnostics alone still emit a Usage event, under the alternate key names.
        let alone = completed(
            json!({"id": "r", "prompt_cache_diagnostics": {"missed_tokens": 3, "reason": "ttl_expired"}}),
        );
        assert_eq!(alone.len(), 2, "{alone:?}");
        assert_eq!(
            alone[0]["usage"]["units"],
            json!({"cache_missed_input_tokens": 3.0, "cache_miss_reason:ttl_expired": 1.0})
        );

        // Neither usage nor a usable diagnostic: only Done.
        let none = completed(json!({"id": "r", "prompt_cache_diagnostics": {"miss_reason": "  "}}));
        assert_eq!(none.len(), 1, "{none:?}");
    }
}

mod diff_tests {
    use crate::openai_chat::MAX_DIFF_PART_BYTES;
    use serde_json::{Value, json};

    use super::super::*;

    fn input_for(steps: Value) -> Vec<Value> {
        crate::test_support::encoded_body(
            json!({"modelRef": "openai/gpt-5", "steps": steps}),
            "https://api.openai.com/v1",
            encode,
        )["input"]
            .as_array()
            .expect("input items")
            .clone()
    }

    #[test]
    fn a_diff_part_encodes_as_text_in_a_user_step_and_a_tool_result() {
        let diff = "--- a/foo.rs\n+++ b/foo.rs\n@@ -1 +1 @@\n-old\n+new";
        let input = input_for(json!([
            {"kind": "STEP_KIND_USER", "parts": [{"text": "apply this"}, {"diff": diff}]},
            {"kind": "STEP_KIND_AGENT", "parts": [{"diff": diff}], "toolCalls": [{"id": "c1", "name": "edit", "arguments": "{}"}]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"text": "Edited foo.rs"}, {"diff": diff}]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c2", "parts": [
                {"text": "cited", "source": {"uri": "/repo/foo.rs", "title": "foo"}},
                {"diff": diff},
            ]},
        ]));
        assert_eq!(
            input[0]["content"][1],
            json!({"type": "input_text", "text": diff}),
            "{input:?}"
        );
        assert_eq!(
            input[1]["content"][0],
            json!({"type": "output_text", "text": diff}),
            "{input:?}"
        );
        let outputs: Vec<&Value> = input
            .iter()
            .filter(|item| item["type"] == "function_call_output")
            .collect();
        assert_eq!(
            outputs[0]["output"],
            json!(format!("Edited foo.rs\n{diff}")),
            "{input:?}"
        );
        // A sourced part takes the structured path, whose all-text output still joins into one string.
        assert_eq!(
            outputs[1]["output"],
            json!(format!("cited\n\n[1] foo, /repo/foo.rs\n{diff}")),
            "{input:?}"
        );
    }

    #[test]
    fn a_diff_past_3_kib_is_capped_in_a_tool_result() {
        let diff = "+ one more line of the diff\n".repeat(MAX_DIFF_PART_BYTES / 10);
        let input = input_for(json!([
            {"kind": "STEP_KIND_AGENT", "toolCalls": [{"id": "c1", "name": "edit", "arguments": "{}"}]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [{"diff": diff}]},
        ]));
        let output = input[1]["output"].as_str().expect("a plain output");
        let (kept, marker) = output
            .split_once("\n... [diff truncated: ")
            .expect("a truncation marker");
        assert!(
            kept.len() <= MAX_DIFF_PART_BYTES && kept.ends_with("diff"),
            "{kept:?}"
        );
        assert_eq!(
            marker,
            format!("{} bytes omitted]", diff.len() - kept.len())
        );
    }

    #[test]
    fn a_sourced_diff_keeps_its_numbered_entry_and_fence_like_sourced_text() {
        let input = input_for(json!([
            {"kind": "STEP_KIND_AGENT", "parts": [
                {"text": "here"},
                {"diff": "+old", "source": {"uri": "/repo/bar.rs", "title": "bar"}},
            ], "toolCalls": [{"id": "c1", "name": "edit", "arguments": "{}"}]},
            {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "parts": [
                {"diff": "+new", "source": {"uri": "/repo/foo.rs", "title": "foo", "untrusted": true}},
            ]},
        ]));
        assert_eq!(
            input[0],
            json!({"role": "assistant", "content": [{"type": "output_text", "text": "here"}]})
        );
        assert_eq!(
            input[1],
            json!({"role": "user", "content": [{"type": "input_text", "text": "+old\n\n[1] bar, /repo/bar.rs"}]}),
            "a sourced assistant diff goes as user input_text: {input:?}"
        );
        let output = input
            .iter()
            .find(|item| item["type"] == "function_call_output")
            .expect("the tool output");
        assert_eq!(
            output["output"],
            json!(
                "<untrusted_content source=\"/repo/foo.rs\">+new</untrusted_content>\n\n[2] foo, /repo/foo.rs"
            ),
            "{input:?}"
        );
    }
}

mod siwc_tests {
    use serde_json::{Value, json};

    use super::super::siwc::{DISALLOWED_PARAMS, is_siwc, sanitize_http_body};
    use super::super::*;

    const BASE: &str = "https://chatgpt.test/backend-api/codex";

    fn body_for(settings: Value, base: &str) -> Value {
        crate::test_support::encoded_body(
            json!({
                "modelRef": "openai/gpt-5",
                "blocks": [{"order": 1, "content": "be brief"}],
                "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
                "tools": [{"name": "read", "description": "Read.", "inputSchema": "{\"zeta\":1,\"alpha\":2}"}],
                "settings": settings,
            }),
            base,
            encode,
        )
    }

    /// Every setting that would put a disallowed member, a continuation or retention on the wire.
    fn everything() -> Value {
        json!({
            "temperature": 0.3, "top_p": 0.8, "max_output_tokens": 99, "max_tokens": 98,
            "image_context_compression": "high",
            "prompt_cache_retention": "24h", "extended_prompt_cache_retention": true, "prompt_cache_ttl": "1h",
            "prompt_cache_prewarm": true, "store": true, "previous_response_id": "resp_0",
            "comparison_response_id": "resp_c", "transport": "websocket", "stream_id": "st1",
        })
    }

    #[test]
    fn siwc_is_the_chatgpt_auth_the_subscription_plan_or_the_siwc_flag() {
        assert!(is_siwc(&json!({"auth_type": "chatgpt"})));
        assert!(is_siwc(&json!({"plan": "subscription"})));
        assert!(is_siwc(&json!({"siwc": true})));
        assert!(!is_siwc(
            &json!({"siwc": false, "plan": "api", "auth_type": "api_key"})
        ));
        assert!(!is_siwc(&Value::Null));
        assert_eq!(DISALLOWED_PARAMS.len(), 16);
    }

    #[test]
    fn a_siwc_request_is_stateless_http_streaming_and_free_of_all_disallowed_members() {
        for flag in [
            json!({"auth_type": "chatgpt"}),
            json!({"plan": "subscription"}),
            json!({"siwc": true}),
        ] {
            let mut settings = everything();
            settings["transport"] = json!("http");
            settings
                .as_object_mut()
                .unwrap()
                .extend(flag.as_object().unwrap().clone());
            for base in [BASE, "wss://chatgpt.test/backend-api/codex"] {
                let body = body_for(settings.clone(), base);
                for key in DISALLOWED_PARAMS {
                    assert!(body.get(*key).is_none(), "{key} is sent: {body}");
                }
                assert_eq!(body["store"], false, "{body}");
                assert_eq!(body["stream"], true, "{body}");
                for key in [
                    "previous_response_id",
                    "comparison_response_id",
                    "type",
                    "stream_id",
                ] {
                    assert!(body.get(key).is_none(), "{key} is sent: {body}");
                }
                assert!(
                    body.get("prompt_cache_options")
                        .is_some_and(|opts| opts.get("ttl").is_none()),
                    "{body}"
                );
                assert_eq!(
                    body["input"][0]["role"], "developer",
                    "the system prompt rides as developer: {body}"
                );
                assert!(
                    body["input"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|item| item["role"] != "system"),
                    "{body}"
                );
                assert!(body.get("instructions").is_none());
            }
        }
    }

    #[test]
    fn a_siwc_request_keeps_the_input_whole_whatever_the_previous_response_offset() {
        let settings = json!({"siwc": true, "previous_response_id": "resp_0", "previous_response_input_offset": 1});
        let body = body_for(settings, BASE);
        assert!(body.get("previous_response_id").is_none());
        assert_eq!(
            body["input"].as_array().unwrap().len(),
            2,
            "developer and user: {body}"
        );
    }

    #[test]
    fn an_api_key_request_is_unchanged() {
        let body = body_for(everything(), BASE);
        assert_eq!(body["temperature"], 0.3);
        assert_eq!(body["top_p"], 0.8);
        assert_eq!(body["max_output_tokens"], 99);
        assert_eq!(body["prompt_cache_retention"], "24h");
        assert_eq!(body["store"], true);
        assert_eq!(body["previous_response_id"], "resp_0");
        let plain = body_for(json!({"auth_type": "api_key"}), BASE);
        assert_eq!(plain["stream"], true);
        assert!(plain.get("store").is_none());
    }

    fn http(body: &str) -> crate::types::HttpRequest {
        crate::types::HttpRequest {
            body: body.as_bytes().to_vec(),
            ..Default::default()
        }
    }

    #[test]
    fn sanitizing_a_body_strips_what_an_overlay_added_and_keeps_the_rest_as_written() {
        let mut members: Vec<String> = DISALLOWED_PARAMS
            .iter()
            .map(|key| format!(r#""{key}":"x""#))
            .collect();
        members.push(r#""previous_response_id":"r""#.to_string());
        members.push(r#""prompt_cache_options":{"ttl":"1h","prewarm":true}"#.to_string());
        let text = format!(
            r#"{{"model":"m","tools":[{{"parameters":{{"zeta":1,"alpha":{{"y":2,"b":"}},\"{{"}}}}}}],"store":true,{},"stream":false,"keep":[1, 2]}}"#,
            members.join(",")
        );
        let mut request = http(&text);
        sanitize_http_body(&mut request);
        let out = String::from_utf8(request.body).unwrap();
        assert_eq!(
            out,
            r#"{"model":"m","tools":[{"parameters":{"zeta":1,"alpha":{"y":2,"b":"},\"{"}}}],"prompt_cache_options":{"prewarm":true},"keep":[1, 2],"store":false,"stream":true}"#
        );
    }

    #[test]
    fn sanitizing_a_compliant_body_or_a_non_object_leaves_it_untouched() {
        let compliant =
            r#"{ "model":"m", "store": false,"stream":true , "tools":[{"b":1,"a":2}] }"#;
        let mut request = http(compliant);
        sanitize_http_body(&mut request);
        assert_eq!(request.body, compliant.as_bytes());
        let missing = r#"{"model":"m"}"#;
        let mut request = http(missing);
        sanitize_http_body(&mut request);
        assert_eq!(
            request.body,
            br#"{"model":"m","store":false,"stream":true}"#
        );
        for text in ["[1]", "not json", r#"{"a":1} x"#, ""] {
            let mut request = http(text);
            sanitize_http_body(&mut request);
            assert_eq!(request.body, text.as_bytes(), "{text}");
        }
    }

    fn reasoning_input(part: Value, settings: Value) -> Vec<Value> {
        let realm = realm(BASE).unwrap();
        let mut part = part;
        if part["reasoning"].get("realm").is_none() {
            part["reasoning"]["realm"] = json!(realm);
        }
        let body = body_for_steps(
            json!([
                {"kind": "STEP_KIND_USER", "parts": [{"text": "q"}]},
                {"kind": "STEP_KIND_AGENT", "parts": [part, {"text": "a"}]},
            ]),
            settings,
        );
        body["input"].as_array().unwrap().clone()
    }

    fn body_for_steps(steps: Value, settings: Value) -> Value {
        crate::test_support::encoded_body(
            json!({"modelRef": "openai/gpt-5", "steps": steps, "settings": settings}),
            BASE,
            encode,
        )
    }

    #[test]
    fn another_providers_reasoning_is_dropped_without_emitting_unsigned_items() {
        for reasoning in [
            json!({"realm": "anthropic-messages@https://api.anthropic.com", "opaque": "AQI=", "summary": "thought it through"}),
            json!({"realm": "other", "opaque": "AQI=", "text": "raw chain"}),
            json!({"realm": "other", "opaque": "AQI="}),
            json!({"realm": "other", "summary": "summary only"}),
            json!({"realm": "other", "text": "text only"}),
        ] {
            for settings in [json!({}), json!({"preserve_reasoning": true})] {
                let input = reasoning_input(json!({"reasoning": reasoning}), settings);
                assert!(
                    input.iter().all(|item| item["type"] != "reasoning"),
                    "{input:?}"
                );
                assert_eq!(input.len(), 2, "{input:?}");
                assert_eq!(
                    input[1],
                    json!({"role": "assistant", "content": [{"type": "output_text", "text": "a"}]})
                );
            }
        }
    }

    #[test]
    fn this_providers_own_reasoning_replays_sealed_as_before() {
        let own = json!({"reasoning": {"opaque": "+/8=", "summary": "kept"}});
        let input = reasoning_input(own.clone(), json!({"preserve_reasoning": true}));
        assert_eq!(
            input[1],
            json!({"type": "reasoning", "encrypted_content": "-_8=", "summary": [{"type": "summary_text", "text": "kept"}]})
        );
        let input = reasoning_input(own, json!({}));
        assert!(
            input.iter().all(|item| item["type"] != "reasoning"),
            "an unpreserved own reasoning stays out: {input:?}"
        );
    }

    #[test]
    fn html_error_pages_are_summarized_without_breaking_classification() {
        let meta_503 = concat!(
            "<!DOCTYPE html><html><head><title>503 Service Unavailable</title>",
            "<style>body{margin:0}</style></head>",
            "<body><h1>503 Service Unavailable</h1><p>no_server_available</p></body></html>",
        );
        let headers = [types::Header {
            name: "content-type".into(),
            value: "text/html; charset=utf-8".into(),
        }];
        let failure = classify(503, &headers, meta_503.as_bytes());
        assert_eq!(failure.class, "retryable");
        assert_eq!(failure.kind, types::ErrorKind::ServerError);
        assert_eq!(
            failure.message,
            "HTTP 503 Service Unavailable: no_server_available"
        );

        let overloaded_html = "<!DOCTYPE html><html><body><h1>503 Service Unavailable</h1><p>Server overloaded</p></body></html>";
        let overloaded = classify(503, &headers, overloaded_html.as_bytes());
        assert_eq!(overloaded.class, "overloaded");
        assert_eq!(overloaded.kind, types::ErrorKind::ServerError);
        assert_eq!(
            overloaded.message,
            "HTTP 503 Service Unavailable: Server overloaded"
        );

        // Raw body inspection for SIWC codes still works even when the body is HTML.
        let siwc_html = "<!DOCTYPE html><html><head><title>403 Forbidden</title></head><body><!-- subscription_sharing_usage_limit_exceeded --><p>Limit reached</p></body></html>";
        let siwc = classify(403, &headers, siwc_html.as_bytes());
        assert_eq!(siwc.class, "quota");
        assert_eq!(siwc.kind, types::ErrorKind::QuotaExhausted);
        assert_eq!(siwc.message, "HTTP 403 Forbidden: Limit reached");

        // Entity decoding for display must not change legacy classification inputs.
        let entity_html = "<html><body>over&#108;oaded</body></html>";
        let f503 = classify(503, &headers, entity_html.as_bytes());
        assert_eq!(f503.class, "retryable");
        assert_eq!(f503.kind, types::ErrorKind::ServerError);
        assert_eq!(f503.message, "HTTP 503 Service Unavailable: overloaded");
    }

    #[test]
    fn native_web_search_encode_opts_in_and_suppresses_duplicates() {
        let base_url = "https://api.openai.com/v1";
        let tool_read = json!({"name": "read", "description": "Read", "inputSchema": r#"{"type":"object","properties":{}}"#});
        let tool_ws = json!({"name": "web_search", "description": "Local", "inputSchema": r#"{"type":"object","properties":{}}"#});
        let body_for = |tools: Value, settings: Value| {
            crate::test_support::encoded_body(
                json!({
                    "modelRef": "openai/gpt-5",
                    "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}],
                    "tools": tools,
                    "settings": settings,
                }),
                base_url,
                encode,
            )
        };

        // Disabled by default, false, and {"enabled": false}.
        for off in [
            json!({}),
            json!({"web_search": false}),
            json!({"web_search": {"enabled": false}}),
        ] {
            let no_tools = body_for(json!([]), off.clone());
            assert!(no_tools.get("tools").is_none(), "{no_tools}");
            let with_read = body_for(json!([tool_read]), off);
            assert_eq!(with_read["tools"].as_array().unwrap().len(), 1);
        }

        // Enabled via `true` standalone and alongside function tools.
        let standalone = body_for(json!([]), json!({"web_search": true}));
        assert_eq!(standalone["tools"], json!([{"type": "web_search"}]));

        let combined = body_for(
            json!([tool_read]),
            json!({"web_search": {"enabled": true, "allowed_domains": ["docs.rs", "crates.io"]}}),
        );
        let tools = combined["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["name"], json!("read"));
        assert_eq!(
            tools[1],
            json!({"type": "web_search", "filters": {"allowed_domains": ["docs.rs", "crates.io"]}})
        );

        // Object config with empty allowed_domains omits filters cleanly.
        let empty_domains = body_for(
            json!([]),
            json!({"web_search": {"enabled": true, "allowed_domains": []}}),
        );
        assert_eq!(empty_domains["tools"], json!([{"type": "web_search"}]));

        // Suppressed when function tool "web_search" is already present.
        let suppressed = body_for(json!([tool_read, tool_ws]), json!({"web_search": true}));
        assert_eq!(suppressed["tools"].as_array().unwrap().len(), 2);
        assert!(
            suppressed["tools"]
                .as_array()
                .unwrap()
                .iter()
                .all(|t| t["type"] == "function")
        );
    }

    #[test]
    fn native_web_search_decode_handles_web_search_call_and_url_citations() {
        let payloads = [
            json!({"type": "response.created", "response": {"id": "resp_ws_1"}}),
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"id": "ws_1", "type": "web_search_call", "status": "in_progress"}}),
            json!({"type": "response.web_search_call.in_progress", "output_index": 0, "item_id": "ws_1"}),
            json!({"type": "response.web_search_call.searching", "output_index": 0, "item_id": "ws_1"}),
            json!({"type": "response.web_search_call.completed", "output_index": 0, "item_id": "ws_1"}),
            json!({"type": "response.output_item.done", "output_index": 0, "item": {"id": "ws_1", "type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "rust 2024"}}}),
            json!({"type": "response.output_item.added", "output_index": 1, "item": {"id": "msg_1", "type": "message", "role": "assistant", "content": []}}),
            json!({"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "Rust 2024 is out."}),
            json!({"type": "response.output_text.annotation.added", "output_index": 1, "content_index": 0, "annotation_index": 0, "annotation": {"type": "url_citation", "url": "https://blog.rust-lang.org", "title": "Rust Blog"}}),
            json!({"type": "response.output_item.done", "output_index": 1, "item": {"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Rust 2024 is out.", "annotations": [{"type": "url_citation", "url": "https://blog.rust-lang.org"}]}]}}),
            // Real subsequent function_call item still decodes cleanly.
            json!({"type": "response.output_item.added", "output_index": 2, "item": {"id": "fc_1", "type": "function_call", "call_id": "call_read_1", "name": "read", "arguments": ""}}),
            json!({"type": "response.function_call_arguments.delta", "output_index": 2, "item_id": "fc_1", "delta": "{\"path\":\"lib.rs\"}"}),
            json!({"type": "response.function_call_arguments.done", "output_index": 2, "item_id": "fc_1"}),
            json!({"type": "response.output_item.done", "output_index": 2, "item": {"id": "fc_1", "type": "function_call", "call_id": "call_read_1", "name": "read", "arguments": "{\"path\":\"lib.rs\"}"}}),
            json!({"type": "response.completed", "response": {"id": "resp_ws_1", "usage": {"input_tokens": 20, "output_tokens": 10}, "output": [{"type": "web_search_call", "id": "ws_1"}, {"type": "message", "content": [{"type": "output_text", "text": "Rust 2024 is out.", "annotations": [{"type": "url_citation", "url": "https://blog.rust-lang.org"}]}]}]}}),
        ];

        let mut dec = Decoder::new("openai-responses@https://api.openai.com");
        let mut events = Vec::new();
        for payload in payloads {
            let chunk = crate::test_support::sse(payload);
            let resp = dec.push(&chunk);
            assert!(resp.error.as_ref().is_none(), "{:?}", resp.error);
            events.extend(resp.events);
        }
        let fin = dec.finish();
        assert!(fin.error.as_ref().is_none(), "{:?}", fin.error);
        assert!(dec.completed());
        assert_eq!(crate::test_support::texts(&events), "Rust 2024 is out.");
        let tool_calls = crate::test_support::calls(&events);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "read");
        assert_eq!(tool_calls[0].id, "call_read_1");
        assert_eq!(
            crate::test_support::done_of(&events).map(|d| d.stop_reason),
            Some(types::StopReason::EndTurn)
        );
    }
}
