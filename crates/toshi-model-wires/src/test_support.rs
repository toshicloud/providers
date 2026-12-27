//! Shared test helpers for the wires' unit tests: the request, encoded-body and failure readers every
//! wire's tests rebuilt in a copy, and the SSE bytes builders stream tests push. Test-only, crate-visible.

use serde_json::Value;

use crate::types;

/// A model request from its JSON, as a recorded request or a test's literal writes it.
pub fn request(value: Value) -> types::ModelRequest {
    serde_json::from_value(value).expect("a ModelRequest")
}

/// The HTTP request an encode produced, or the test fails naming what an encode must produce.
pub fn http(encoded: &types::EncodeResponse) -> &types::HttpRequest {
    encoded.request.as_ref().expect("the encoded request")
}

/// The encoded request's body as text.
pub fn body_text(encoded: &types::EncodeResponse) -> String {
    String::from_utf8(http(encoded).body.clone()).expect("a UTF-8 body")
}

/// The encoded request's body as JSON.
/// Encode a request built from JSON and hand back its body.
pub fn encoded_body(
    value: Value,
    base_url: &str,
    encode: impl FnOnce(&types::ModelRequest, &str) -> types::EncodeResponse,
) -> Value {
    body_of(&encoded_with(value, base_url, encode))
}

/// Encode a request built from JSON and hand back its body and headers.
pub fn encoded_body_and_headers(
    value: Value,
    base_url: &str,
    encode: impl FnOnce(&types::ModelRequest, &str) -> types::EncodeResponse,
) -> (Value, Vec<(String, String)>) {
    let encoded = encoded_with(value, base_url, encode);
    (body_of(&encoded), header_pairs(&encoded))
}

/// The header pairs of an encode that sends JSON, for the given Accept.
pub fn json_header_pairs(accept: &str) -> Vec<(String, String)> {
    vec![
        ("content-type".to_string(), "application/json".to_string()),
        ("accept".to_string(), accept.to_string()),
    ]
}

/// An event as JSON, the way the wire callers see it.
pub fn event_json(event: &types::ModelEvent) -> Value {
    serde_json::to_value(event).expect("an event serializes")
}

/// Every event as JSON.
pub fn events_json(events: &[types::ModelEvent]) -> Vec<Value> {
    events.iter().map(event_json).collect()
}

/// The name of the one kind an event carries, from its JSON shape.
pub fn event_name(event: &types::ModelEvent) -> String {
    serde_json::to_value(event)
        .ok()
        .and_then(|value| {
            value
                .as_object()
                .and_then(|object| object.keys().next().cloned())
        })
        .unwrap_or_default()
}

/// The text a stream of events carries, delta by delta.
pub fn texts(events: &[types::ModelEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match &event {
            types::ModelEvent::TextDelta(text) => Some(text.clone()),
            _ => None,
        })
        .collect()
}

/// The thinking a stream of events carries, delta by delta.
pub fn thinking_text(events: &[types::ModelEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match &event {
            types::ModelEvent::ThinkingDelta(text) => Some(text.clone()),
            _ => None,
        })
        .collect()
}

/// The reasoning parts a stream of events carries.
pub fn reasonings(events: &[types::ModelEvent]) -> Vec<&types::Reasoning> {
    events
        .iter()
        .filter_map(|event| match &event {
            types::ModelEvent::Reasoning(reasoning) => Some(reasoning.as_ref()),
            _ => None,
        })
        .collect()
}

/// The tool calls a stream of events completes.
pub fn calls(events: &[types::ModelEvent]) -> Vec<&types::ToolCall> {
    events
        .iter()
        .filter_map(|event| match &event {
            types::ModelEvent::ToolCall(call) => Some(call.as_ref()),
            _ => None,
        })
        .collect()
}

/// The usage an event stream reports, when it reports one.
pub fn usage_of(events: &[types::ModelEvent]) -> Option<&types::Usage> {
    events.iter().find_map(|event| match &event {
        types::ModelEvent::Usage(usage) => Some(usage.as_ref()),
        _ => None,
    })
}

/// The done an event stream ends with, when it ends.
pub fn done_of(events: &[types::ModelEvent]) -> Option<&types::Done> {
    events.iter().find_map(|event| match &event {
        types::ModelEvent::Done(done) => Some(done.as_ref()),
        _ => None,
    })
}

/// The done a stream ends with, as JSON.
pub fn done_json(events: &[types::ModelEvent]) -> Value {
    events
        .iter()
        .find(|event| matches!(event, types::ModelEvent::Done(_)))
        .and_then(|event| serde_json::to_value(event).ok())
        .expect("a done event")
}

/// The kind of an error detail, as JSON.
pub fn kind_json(detail: &types::ErrorDetail) -> Value {
    serde_json::to_value(detail).expect("an error detail")["kind"].clone()
}

pub fn body_of(encoded: &types::EncodeResponse) -> Value {
    serde_json::from_slice(&http(encoded).body).expect("a JSON body")
}

/// The encoded request's first header named name, case-insensitively, as the headers themselves fold.
pub fn header<'a>(encoded: &'a types::EncodeResponse, name: &str) -> Option<&'a str> {
    http(encoded)
        .headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case(name))
        .map(|header| header.value.as_str())
}

/// The encoded request's headers as name/value pairs, in the order the encode wrote them.
pub fn header_pairs(encoded: &types::EncodeResponse) -> Vec<(String, String)> {
    http(encoded)
        .headers
        .iter()
        .map(|h| (h.name.clone(), h.value.clone()))
        .collect()
}

/// The error detail a decode answered with.
pub fn failure(response: &types::DecodeResponse) -> &types::ErrorDetail {
    response.error.as_ref().expect("a decode error")
}

/// One SSE frame carrying payload as its data: line.
pub fn sse(payload: Value) -> Vec<u8> {
    format!("data: {payload}\n\n").into_bytes()
}

/// Encode the request value names for base by encode, the one line every wire test opens with.
pub fn encoded_with(
    value: Value,
    base: &str,
    encode: impl FnOnce(&types::ModelRequest, &str) -> types::EncodeResponse,
) -> types::EncodeResponse {
    let request = request(value);
    encode(&request, base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn encoded() -> types::EncodeResponse {
        encoded_with(
            json!({"modelRef": "fake/model", "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hi"}]}]}),
            "https://example.com/v1",
            |request, base| {
                assert_eq!(request.model_ref, "fake/model");
                types::EncodeResponse {
                    request: types::HttpRequest {
                        method: "POST".into(),
                        url: format!("{base}/chat"),
                        headers: vec![types::Header {
                            name: "content-type".into(),
                            value: "application/json".into(),
                        }],
                        body: br#"{"model":"fake/model"}"#.to_vec(),
                    }
                    .into(),
                    ..Default::default()
                }
            },
        )
    }

    #[test]
    fn helpers_read_an_encoded_request_the_way_the_wire_tests_do() {
        let encoded = encoded();
        assert_eq!(http(&encoded).method, "POST");
        assert_eq!(http(&encoded).url, "https://example.com/v1/chat");
        assert_eq!(body_text(&encoded), "{\"model\":\"fake/model\"}");
        assert_eq!(body_of(&encoded)["model"], "fake/model");
        assert_eq!(header(&encoded, "Content-Type"), Some("application/json"));
        assert_eq!(header(&encoded, "accept"), None);
        assert_eq!(
            header_pairs(&encoded),
            [("content-type".into(), "application/json".into())]
        );
        assert_eq!(sse(json!({"a": 1})), b"data: {\"a\":1}\n\n");
        let failed = types::DecodeResponse {
            error: types::ErrorDetail {
                message: "broken".into(),
                ..Default::default()
            }
            .into(),
            ..Default::default()
        };
        assert_eq!(failure(&failed).message, "broken");
        assert_eq!(
            json_header_pairs("text/event-stream"),
            [
                ("content-type".into(), "application/json".into()),
                ("accept".into(), "text/event-stream".into())
            ]
        );
        let events = vec![types::ModelEvent::TextDelta("hi".into())];
        assert_eq!(texts(&events), "hi");
        assert_eq!(event_name(&events[0]), "textDelta");
        assert_eq!(events_json(&events)[0]["textDelta"], json!("hi"));
        assert_eq!(event_json(&events[0])["textDelta"], json!("hi"));
    }
}
