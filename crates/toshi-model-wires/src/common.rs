//! The core the wires share: [`WireSpec`] and [`StreamWire`], and the JSON, error, classify and cache helpers.

use serde_json::Value;

use crate::Decoder;
use crate::openai_chat::realm_as;
use crate::stream_table::{InvalidRequest, StreamTable};
use crate::types;

pub(crate) use crate::html_error::fallback_error_message;

/// One wire's pure core: its encode and classify, and the decoder its streams open with. [`StreamWire`] serves it.
pub trait WireSpec: Send + Sync + 'static {
    /// The wire id, as provider entries name it: the realm prefix its reasoning is tagged with.
    const WIRE: &'static str;
    /// The decoder one open stream of this wire runs.
    type Decoder: Decoder + 'static;
    /// Encode a model request as this wire's HTTP request. A failure is the response's `error`.
    fn encode(&self, request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse;
    /// Classify a failed HTTP response into the failure the call answers.
    fn classify(&self, response: &types::HttpResponse) -> types::ModelFailure;
    /// Open the decoder for one stream, its reasoning tagged with `realm`.
    fn new_decoder(&self, realm: &str, stream: &str) -> Self::Decoder;
    /// The realm a stream's reasoning is tagged with, from its request's `base_url`.
    ///
    /// # Errors
    /// [`InvalidRequest`] when the `base_url` is empty or names no `http` or `https` host.
    fn realm(&self, request: &types::DecodeRequest) -> Result<String, InvalidRequest> {
        realm_of(Self::WIRE, request)
    }
}

/// A wire that holds its own open streams: encode and classify over a [`WireSpec`], and decode over a
/// [`StreamTable`] that keeps one decoder a stream. A caller that owns its streams can drive the wire's `Decoder`
/// directly instead.
///
/// ```
/// use toshi_model_wires::openai_chat::ChatSpec;
/// use toshi_model_wires::types::{DecodeRequest, ModelEvent};
/// use toshi_model_wires::StreamWire;
///
/// let wire = StreamWire::new(ChatSpec);
/// let decoded = wire.decode(DecodeRequest {
///     stream: "pass-1".into(),
///     base_url: "https://api.openai.com/v1".into(),
///     chunk: b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n".to_vec(),
///     end: false,
/// })?;
/// assert_eq!(decoded.events, [ModelEvent::TextDelta("hi".into())]);
/// # Ok::<(), toshi_model_wires::InvalidRequest>(())
/// ```
pub struct StreamWire<S: WireSpec> {
    spec: S,
    table: StreamTable<S::Decoder>,
}

impl<S: WireSpec> StreamWire<S> {
    /// A wire serving `spec`, its streams held in a fresh table under the spec's wire id.
    pub fn new(spec: S) -> Self {
        Self {
            spec,
            table: StreamTable::new(S::WIRE),
        }
    }

    /// The spec this wire serves.
    pub fn spec(&self) -> &S {
        &self.spec
    }
}

impl<S: WireSpec + Default> Default for StreamWire<S> {
    fn default() -> Self {
        Self::new(S::default())
    }
}

impl<S: WireSpec> StreamWire<S> {
    /// Encode a model request as the wire's HTTP request.
    pub fn encode(&self, request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
        self.spec.encode(request, base_url)
    }

    /// Classify a failed HTTP response.
    pub fn classify(&self, response: &types::HttpResponse) -> types::ModelFailure {
        self.spec.classify(response)
    }

    /// Decode one chunk of a stream, or its end. The first chunk opens the stream's decoder and the end drops it,
    /// so every stream needs its end, an abandoned one too.
    ///
    /// # Errors
    /// [`InvalidRequest`] for a request with no stream id, an end that carries a chunk, or a `base_url` that names
    /// no realm. A stream's own failure is the response's `error`.
    pub fn decode(
        &self,
        request: types::DecodeRequest,
    ) -> Result<types::DecodeResponse, InvalidRequest> {
        self.table.decode(
            request,
            |r| self.spec.realm(r),
            |realm, stream| self.spec.new_decoder(realm, stream),
        )
    }
}

/// The realm a stream's reasoning is tagged with: wire and the origin of the base_url Encode got, which a
/// stream must carry again - empty or no http(s) address names no realm, so the stream is refused.
pub(crate) fn realm_of(
    wire: &'static str,
    request: &types::DecodeRequest,
) -> Result<String, InvalidRequest> {
    if request.base_url.trim().is_empty() {
        return Err(InvalidRequest::new(
            "base_url",
            "a stream opens with the base_url Encode got",
        ));
    }
    realm_as(wire, &request.base_url).ok_or_else(|| {
        InvalidRequest::new(
            "base_url",
            "an http or https address with a host, as Encode takes",
        )
    })
}

/// A JSON value's array, or none's slice when it isn't one.
pub(crate) fn list(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

/// A JSON value's text, or none's empty string when it isn't one.
pub(crate) fn string(value: &Value) -> &str {
    value.as_str().unwrap_or_default()
}

/// The largest integer magnitude a double holds exactly together with all its neighbours: 2^53 - 1. At 2^53 a double
/// stands for both 2^53 and 2^53 + 1, so the integer it would give may not be the one meant.
const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0;

/// A JSON number as an `i64`: a native integer, or a whole double no larger than [`MAX_SAFE_INT`]. `None` for an
/// integer past the `i64` range, any other double, and a value that is no number.
pub(crate) fn json_as_i64(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    if !number.is_f64() {
        return number.as_i64();
    }
    let double = number.as_f64()?;
    (double.fract() == 0.0 && double.abs() <= MAX_SAFE_INT).then_some(double as i64)
}

/// A settings number as an integer: a JSON number cut to a whole count, or a trimmed numeric string. A caller may
/// hold every number as a double, so 64.0 reads as 64.
pub(crate) fn setting_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|number| number as i64)),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

/// A failure as a decode answers it: its kind, class and retry wait in the error detail, retryable exactly
/// when its class says retryable.
pub(crate) fn decode_error(failure: &types::ModelFailure) -> types::DecodeResponse {
    let detail = types::ErrorDetail {
        kind: failure.kind,
        message: failure.message.clone(),
        failure_class: failure.class.clone(),
        retry_after_ms: failure.retry_after_ms,
        retryable: failure.class == "retryable",
        ..Default::default()
    };
    types::DecodeResponse {
        error: Some(detail),
        ..Default::default()
    }
}

/// The malformed-response failure a stream that isn't its wire's shape fails with: class retryable.
pub(crate) fn malformed(message: impl Into<String>) -> types::ModelFailure {
    types::ModelFailure {
        class: "retryable".to_string(),
        message: message.into(),
        kind: types::ErrorKind::MalformedResponse,
        ..Default::default()
    }
}

/// A stream failure boxed for the decoder slot a wire's finish fills.
pub(crate) fn bad_stream(message: impl Into<String>) -> Box<types::ModelFailure> {
    Box::new(malformed(message))
}

/// A complete reasoning event: the thinking text and the signature bytes it was signed with, tagged with realm.
pub(crate) fn reasoning(text: String, realm: &str, opaque: Vec<u8>) -> types::ModelEvent {
    types::ModelEvent::Reasoning(Box::new(types::Reasoning {
        text,
        realm: realm.to_string(),
        opaque,
        ..Default::default()
    }))
}

/// A failure the request itself earns and no retry cures: class terminal, a client error.
pub(crate) fn terminal(message: impl Into<String>) -> types::ModelFailure {
    types::ModelFailure {
        class: "terminal".to_string(),
        message: message.into(),
        kind: types::ErrorKind::ClientError,
        ..Default::default()
    }
}

/// The class and kind an HTTP status names by itself, the same on every wire (404, 504 and 529 among them). A wire reads
/// its provider's own codes and messages first, and leaves the rest to this.
pub(crate) fn status_class(status: u32) -> (&'static str, types::ErrorKind) {
    use types::ErrorKind as Kind;
    match status {
        401 | 403 => ("auth", Kind::Unauthenticated),
        402 => ("quota", Kind::QuotaExhausted),
        404 => ("unavailable", Kind::ClientError),
        413 => ("terminal", Kind::PayloadTooLarge),
        429 => ("rate_limited", Kind::RateLimited),
        504 => ("retryable", Kind::Timeout),
        529 => ("overloaded", Kind::ServerError),
        400..=499 => ("terminal", Kind::ClientError),
        _ => ("retryable", Kind::ServerError),
    }
}

/// What a failed response says: the text its class is read from, and the message the failure carries. Both are the
/// provider's own message when it `given` one; else the first `max` characters of the body, an HTML page summarized in
/// the message only.
pub(crate) fn error_text(
    given: Option<&str>,
    status: u32,
    headers: &[types::Header],
    body: &str,
    max: usize,
) -> (String, String) {
    match given {
        Some(message) => (message.to_string(), message.to_string()),
        None => (
            body.chars().take(max).collect(),
            fallback_error_message(status, headers, body, max),
        ),
    }
}

/// Classify response by f over its status, headers and body: the one shape every wire's classify wraps.
pub(crate) fn classify_response_with(
    response: &types::HttpResponse,
    f: impl FnOnce(u32, &[types::Header], &[u8]) -> types::ModelFailure,
) -> types::ModelFailure {
    f(response.status, &response.headers, &response.body)
}

/// IMF-fixdate is the form sent in HTTP headers. Count Gregorian days from the Unix epoch; the seconds it
/// names, or None when the text isn't that form.
pub(crate) fn http_date(text: &str) -> Option<i64> {
    let text = text.split_once(", ")?.1;
    let fields: Vec<_> = text.split_ascii_whitespace().collect();
    let [day, name, year, time, "GMT"] = fields.as_slice() else {
        return None;
    };
    let day: i64 = day.parse().ok()?;
    let year: i64 = year.parse().ok()?;
    let months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let month = months.iter().position(|month| month == name)?;
    let leap = |year: i64| year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let month_days = [
        31,
        28 + i64::from(leap(year)),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1..=month_days[month]).contains(&day) || !(1..=9999).contains(&year) {
        return None;
    }
    let mut time = time.split(':').map(str::parse::<i64>);
    let (hour, minute, second) = (time.next()?.ok()?, time.next()?.ok()?, time.next()?.ok()?);
    if time.next().is_some()
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0..60).contains(&second)
    {
        return None;
    }
    let days_before = |year: i64| {
        let y = year - 1;
        y * 365 + y / 4 - y / 100 + y / 400
    };
    let days =
        days_before(year) - days_before(1970) + month_days[..month].iter().sum::<i64>() + day - 1;
    Some(days * 86_400 + hour * 3600 + minute * 60 + second)
}

/// The provider's wait in ms, from retry-after-ms or Retry-After in seconds; 0 when it sent none, or sent
/// what can't be a wait: an empty, unparsable (an HTTP date), non-finite or negative value.
pub(crate) fn retry_after(headers: &[types::Header]) -> i64 {
    for header in headers {
        if header.name.eq_ignore_ascii_case("retry-after-ms")
            && let Ok(ms) = header.value.trim().parse::<i64>()
        {
            return ms.max(0);
        }
    }
    for header in headers {
        if header.name.eq_ignore_ascii_case("retry-after")
            && let Ok(seconds) = header.value.trim().parse::<f64>()
        {
            return if seconds.is_finite() && seconds > 0.0 {
                (seconds * 1000.0) as i64
            } else {
                0
            };
        }
    }
    0
}

/// The provider's wait in ms at now_secs (epoch seconds): retry_after's definite wait when there is one,
/// else an explicit zero, else the Retry-After HTTP date's distance from now_secs, clamped at 0. None
/// when the provider sent no wait at all, which is how a caller tells no wait asked from wait 0.
pub(crate) fn retry_after_ms(headers: &[types::Header], now_secs: i64) -> Option<i64> {
    let wait = retry_after(headers);
    if wait > 0 {
        return Some(wait);
    }
    headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case("retry-after"))
        .and_then(|header| {
            let value = header.value.trim();
            if value.parse::<f64>() == Ok(0.0) {
                return Some(0);
            }
            http_date(value).map(|date| date.saturating_sub(now_secs).max(0).saturating_mul(1000))
        })
}

/// Current wall-clock time in whole seconds since the Unix epoch.
pub(crate) fn now_epoch_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// Whether cache_retention / cacheRetention turns prompt caching off (none, off, disabled).
pub(crate) fn cache_retention_off(settings: &Value) -> bool {
    settings
        .get("cache_retention")
        .or_else(|| settings.get("cacheRetention"))
        .and_then(Value::as_str)
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "none" | "off" | "disabled"
            )
        })
}

/// The explicit supports_prompt_cache_key / compatibility.prompt_cache_key setting, when one is set: some
/// targets take OpenAI's prompt_cache_key, others refuse it, and only an explicit setting decides here.
pub(crate) fn explicit_prompt_cache_key_override(settings: &Value) -> Option<bool> {
    settings
        .get("supports_prompt_cache_key")
        .and_then(Value::as_bool)
        .or_else(|| {
            settings
                .pointer("/compatibility/prompt_cache_key")
                .and_then(Value::as_bool)
        })
}

/// Whether block is the project rules (`toshi.rules`): it rides in a durable
/// user-role message after the system prompt rather than inside it, so the system prefix stays byte-identical.
pub(crate) fn is_rules_block(block: &Value) -> bool {
    block
        .get("id")
        .and_then(Value::as_str)
        .is_some_and(|id| id == "toshi.rules" || id.starts_with("toshi.rules#"))
}

/// Whether `block` holds the durable per-session initial notes (`toshi.context.session_notes`),
/// which ride in a `user` message right after `<project_rules>` and before the conversation
/// steps so the `developer` prompt stays cross-session static and Pass 1 -> Pass 2 keeps prefix alignment.
pub(crate) fn is_session_notes_block(block: &Value) -> bool {
    block
        .get("id")
        .and_then(Value::as_str)
        .is_some_and(|id| id == "toshi.context.session_notes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn header(name: &str, value: &str) -> types::Header {
        types::Header {
            name: name.into(),
            value: value.into(),
        }
    }

    #[test]
    fn json_helpers_read_the_shapes_settings_take() {
        assert_eq!(list(&json!([1, 2])).len(), 2);
        assert_eq!(list(&json!(null)).len(), 0);
        assert_eq!(string(&json!("text")), "text");
        assert_eq!(string(&json!(1)), "");
        assert_eq!(setting_int(&json!(64.0)), Some(64));
        assert_eq!(setting_int(&json!(-3.9)), Some(-3));
        assert_eq!(setting_int(&json!(" 42 ")), Some(42));
        assert_eq!(setting_int(&json!("nope")), None);
        assert_eq!(setting_int(&json!(true)), None);
    }

    #[test]
    fn a_json_integer_is_native_or_a_whole_double_in_the_safe_range() {
        for (value, want) in [
            (json!(i64::MAX), Some(i64::MAX)),
            (json!(i64::MIN), Some(i64::MIN)),
            (json!(u64::MAX), None),
            (json!(64.0), Some(64)),
            (json!(-0.0), Some(0)),
            (json!(-64.0), Some(-64)),
            (json!(MAX_SAFE_INT), Some(9_007_199_254_740_991)),
            (json!(MAX_SAFE_INT + 1.0), None),
            (json!(1.5), None),
            (json!("1"), None),
            (json!(null), None),
        ] {
            assert_eq!(json_as_i64(&value), want, "{value}");
        }
    }

    #[test]
    fn failures_carry_the_classes_the_wires_answer_with() {
        let bad = bad_stream("broken");
        assert_eq!(bad.class, "retryable");
        assert_eq!(bad.kind, types::ErrorKind::MalformedResponse);
        assert_eq!(bad.message, "broken");
        let term = terminal("nope");
        assert_eq!(term.class, "terminal");
        assert_eq!(term.kind, types::ErrorKind::ClientError);
        let answered = decode_error(&malformed("again"));
        let detail = answered.error.as_ref().expect("the decode error");
        assert!(detail.retryable);
        assert_eq!(detail.failure_class, "retryable");
        let answered = decode_error(&term);
        assert!(!answered.error.as_ref().expect("the decode error").retryable);
        let seen = reasoning("thinking".into(), "fake@https://example.com", vec![1, 2]);
        let types::ModelEvent::Reasoning(boxed) = seen else {
            panic!("a reasoning event");
        };
        assert_eq!(boxed.text, "thinking");
        assert_eq!(boxed.realm, "fake@https://example.com");
        assert_eq!(boxed.opaque, [1, 2]);
    }

    #[test]
    fn retry_waits_read_headers_and_http_dates() {
        assert_eq!(retry_after(&[header("Retry-After-Ms", "250")]), 250);
        assert_eq!(retry_after(&[header("Retry-After-Ms", "-1")]), 0);
        assert_eq!(retry_after(&[header("retry-after", "1.5")]), 1500);
        assert_eq!(retry_after(&[header("retry-after", "soon")]), 0);
        assert_eq!(retry_after(&[]), 0);
        let date = "Sun, 06 Nov 1994 08:49:37 GMT";
        assert_eq!(http_date(date), Some(784_111_777));
        assert_eq!(http_date("06 Nov 1994"), None);
        assert_eq!(
            retry_after_ms(&[header("retry-after", "2")], 784_111_777),
            Some(2000)
        );
        assert_eq!(
            retry_after_ms(&[header("retry-after", "0")], 784_111_777),
            Some(0)
        );
        assert_eq!(
            retry_after_ms(&[header("retry-after", date)], 784_111_772),
            Some(5000)
        );
        assert_eq!(
            retry_after_ms(&[header("retry-after", date)], 784_111_777),
            Some(0)
        );
        assert_eq!(retry_after_ms(&[], 0), None);
    }

    #[test]
    fn classify_and_cache_helpers_keep_the_existing_semantics() {
        let response = types::HttpResponse {
            status: 429,
            headers: vec![header("retry-after", "3")],
            body: b"slow".to_vec(),
        };
        let seen = classify_response_with(&response, |status, headers, body| {
            assert_eq!(status, 429);
            assert_eq!(body, b"slow");
            types::ModelFailure {
                retry_after_ms: retry_after(headers),
                ..Default::default()
            }
        });
        assert_eq!(seen.retry_after_ms, 3000);
        assert!(cache_retention_off(&json!({"cache_retention": " None "})));
        assert!(cache_retention_off(&json!({"cacheRetention": "OFF"})));
        assert!(!cache_retention_off(&json!({"cache_retention": "default"})));
        assert!(!cache_retention_off(&json!({})));
        assert_eq!(
            explicit_prompt_cache_key_override(&json!({"supports_prompt_cache_key": false})),
            Some(false)
        );
        assert_eq!(
            explicit_prompt_cache_key_override(
                &json!({"compatibility": {"prompt_cache_key": true}})
            ),
            Some(true)
        );
        assert_eq!(explicit_prompt_cache_key_override(&json!({})), None);
        assert!(is_rules_block(&json!({"id": "toshi.rules"})));
        assert!(is_rules_block(&json!({"id": "toshi.rules#repo"})));
        assert!(!is_rules_block(&json!({"id": "toshi.rulesx"})));
        assert!(!is_rules_block(&json!({})));
        assert!(is_session_notes_block(
            &json!({"id": "toshi.context.session_notes"})
        ));
        assert!(!is_session_notes_block(
            &json!({"id": "toshi.context.session_notes#x"})
        ));
        assert!(!is_session_notes_block(&json!({"id": "toshi.rules"})));
        assert!(!is_session_notes_block(&json!({})));
    }

    struct FakeDecoder {
        realm: String,
        stream: String,
    }

    impl Decoder for FakeDecoder {
        fn push(&mut self, _chunk: &[u8]) -> types::DecodeResponse {
            types::DecodeResponse {
                events: vec![reasoning("t".into(), &self.realm, vec![])],
                ..Default::default()
            }
        }
        fn finish(&mut self) -> types::DecodeResponse {
            assert_eq!(self.stream, "s1");
            types::DecodeResponse::default()
        }
    }

    struct Fake;

    impl WireSpec for Fake {
        const WIRE: &'static str = "fake";

        type Decoder = FakeDecoder;

        fn encode(&self, _request: &types::ModelRequest, base_url: &str) -> types::EncodeResponse {
            types::EncodeResponse {
                request: types::HttpRequest {
                    url: base_url.into(),
                    ..Default::default()
                }
                .into(),
                ..Default::default()
            }
        }

        fn classify(&self, response: &types::HttpResponse) -> types::ModelFailure {
            terminal(format!("status {}", response.status))
        }

        fn new_decoder(&self, realm: &str, stream: &str) -> FakeDecoder {
            FakeDecoder {
                realm: realm.into(),
                stream: stream.into(),
            }
        }
    }

    #[test]
    fn stream_wire_serves_its_spec_and_opens_decoders_by_realm() {
        let wire = StreamWire::new(Fake);
        assert_eq!(
            wire.spec()
                .encode(&types::ModelRequest::default(), "https://example.com")
                .request
                .as_ref()
                .map(|r| r.url.as_str()),
            Some("https://example.com")
        );
        let encoded = wire.encode(&types::ModelRequest::default(), "https://example.com");
        assert_eq!(
            encoded.request.as_ref().expect("encoded").url,
            "https://example.com"
        );
        let classified = wire.classify(&types::HttpResponse {
            status: 418,
            ..Default::default()
        });
        assert_eq!(classified.message, "status 418");
        assert_eq!(
            realm_of("fake", &types::DecodeRequest::default()).map_err(|e| e.message),
            Err("a stream opens with the base_url Encode got")
        );
        assert_eq!(
            realm_of(
                "fake",
                &types::DecodeRequest {
                    base_url: "ftp://x".into(),
                    ..Default::default()
                }
            )
            .map_err(|e| e.message),
            Err("an http or https address with a host, as Encode takes")
        );
        assert_eq!(
            realm_of(
                "fake",
                &types::DecodeRequest {
                    base_url: "https://Example.com:443/v1".into(),
                    ..Default::default()
                }
            )
            .expect("the realm"),
            "fake@https://example.com"
        );
        let decoded = wire
            .decode(types::DecodeRequest {
                stream: "s1".into(),
                base_url: "https://example.com/v1".into(),
                chunk: b"x".to_vec(),
                ..Default::default()
            })
            .expect("decode");
        let events = decoded.events;
        assert_eq!(events.len(), 1);
        let types::ModelEvent::Reasoning(boxed) = &events[0] else {
            panic!("a reasoning event");
        };
        assert_eq!(boxed.realm, "fake@https://example.com");
    }

    #[test]
    fn fallback_error_message_summarizes_meta_503_html_with_and_without_header() {
        let html = concat!(
            "<!DOCTYPE html><html lang=\"en\"><head>",
            "<title>503 Service Unavailable</title>",
            "<style>body { font-family: sans-serif; color: #333; }</style>",
            "</head><body>",
            "<h1>503 Service Unavailable</h1>",
            "<p>no_server_available</p>",
            "</body></html>",
        );
        let ct = [header("Content-Type", "text/html; charset=utf-8")];
        assert_eq!(
            fallback_error_message(503, &ct, html, 200),
            "HTTP 503 Service Unavailable: no_server_available"
        );
        assert_eq!(
            fallback_error_message(503, &[], html, 200),
            "HTTP 503 Service Unavailable: no_server_available"
        );
        let with_bom = format!("\u{feff}  {html}");
        assert_eq!(
            fallback_error_message(503, &[], &with_bom, 200),
            "HTTP 503 Service Unavailable: no_server_available"
        );
        let xhtml_ct = [header("content-type", "application/xhtml+xml")];
        assert_eq!(
            fallback_error_message(503, &xhtml_ct, "<p>no_server_available</p>", 200),
            "HTTP 503 Service Unavailable: no_server_available"
        );
        let with_comment = format!("<!-- edge proxy -->\n{html}");
        assert_eq!(
            fallback_error_message(503, &[], &with_comment, 200),
            "HTTP 503 Service Unavailable: no_server_available"
        );
        // Headerless HTML behind a >4 KiB leading padding comment is still detected within the 64 KiB budget.
        let padded_comment = format!(
            "<!-- {} -->\n<html><body>Bad Gateway</body></html>",
            "x".repeat(5 * 1024)
        );
        assert_eq!(
            fallback_error_message(502, &[], &padded_comment, 200),
            "HTTP 502 Bad Gateway"
        );
        // Trailing slash in an unquoted attribute value must not mark <style>/<svg> as self-closing.
        let attr_slash = "<body><style data-origin=https://proxy.example/>body{color:red}</style><svg data-url=https://proxy.example/><title>icon</title></svg>Bad Gateway</body>";
        assert_eq!(
            fallback_error_message(502, &[], attr_slash, 200),
            "HTTP 502 Bad Gateway"
        );
    }

    #[test]
    fn fallback_error_message_handles_cloudflare_nginx_entities_and_control_chars() {
        let nginx_504 = concat!(
            "<html><head><title>504 Gateway Time-out</title></head>",
            "<body><center><h1>504 Gateway Time-out</h1></center>",
            "<hr><center>nginx/1.24.0</center></body></html>",
        );
        assert_eq!(
            fallback_error_message(504, &[], nginx_504, 200),
            "HTTP 504 Gateway Timeout: nginx/1.24.0"
        );

        let cf_502 = concat!(
            "<!DOCTYPE html><html><head>",
            "<title>api.example.com | 502: Bad gateway</title>",
            "<script>window.__cf = '<p>ignored</p>';</script>",
            "<noscript>Enable JS</noscript>",
            "</head><body>",
            "<h1><span>Bad</span> gateway</h1>",
            "<p>Can&#39;t reach &lt;origin&gt; &amp; &quot;upstream&quot;&apos;s host&#x2014;retry&nbsp;&nbsp;soon\r\n\t\x1b[31m&#27;&#0;</p>",
            "</body></html>",
        );
        let summary = fallback_error_message(502, &[], cf_502, 300);
        assert_eq!(
            summary,
            "HTTP 502 Bad Gateway: api.example.com | 502: Bad gateway — Can't reach <origin> & \"upstream\"'s host—retry soon [31m"
        );
        assert!(!summary.chars().any(|c| c.is_control()), "{summary:?}");
        assert!(
            !summary.contains("Enable JS") && !summary.contains("window.__cf"),
            "{summary}"
        );
    }

    #[test]
    fn fallback_error_message_handles_unclosed_blocks_empty_html_and_utf8_truncation() {
        let unclosed_style = "<!DOCTYPE html><html><head><style>body { color: red; }";
        assert_eq!(
            fallback_error_message(503, &[], unclosed_style, 200),
            "HTTP 503 Service Unavailable (upstream returned an HTML error page)"
        );
        let unclosed_script = "<html><head><script>var x = 1; /* truncated";
        assert_eq!(
            fallback_error_message(0, &[], unclosed_script, 200),
            "Upstream returned an HTML error page"
        );
        let css_only = "<html><head><style>.err{display:none}</style></head><body><!-- empty --></body></html>";
        assert_eq!(
            fallback_error_message(502, &[], css_only, 200),
            "HTTP 502 Bad Gateway (upstream returned an HTML error page)"
        );
        assert_eq!(
            fallback_error_message(529, &[], css_only, 200),
            "HTTP 529 Overloaded (upstream returned an HTML error page)"
        );

        let multibyte = "<!DOCTYPE html><html><body><p>upstream café résumé 日本語エラー詳細メッセージ</p></body></html>";
        let truncated = fallback_error_message(503, &[], multibyte, 42);
        assert!(truncated.ends_with('…'), "{truncated}");
        assert!(truncated.chars().count() <= 42, "{truncated}");
        assert!(
            truncated.starts_with("HTTP 503 Service Unavailable: upstream"),
            "{truncated}"
        );
        assert_eq!(fallback_error_message(503, &[], multibyte, 0), "");
        assert_eq!(fallback_error_message(503, &[], multibyte, 1), "…");
    }

    #[test]
    fn fallback_error_message_leaves_non_html_bodies_unchanged() {
        let plain = "upstream connect error or disconnect/reset before headers";
        assert_eq!(fallback_error_message(503, &[], plain, 200), plain);
        assert_eq!(
            fallback_error_message(503, &[], plain, 16),
            "upstream connect"
        );

        let json_body = r#"{"status":"fail","detail":"something went wrong"}"#;
        let json_ct = [header("Content-Type", "application/json")];
        assert_eq!(
            fallback_error_message(500, &json_ct, json_body, 200),
            json_body
        );

        let comment_only = "<!-- not html, just a comment -->";
        assert_eq!(
            fallback_error_message(500, &[], comment_only, 200),
            comment_only
        );

        assert_eq!(fallback_error_message(503, &[], "", 200), "");
    }
}
