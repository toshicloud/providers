//! Failure classification: a status and error body to a ModelFailure, and the stream-side failure helpers.

use super::{list, string};

use serde_json::Value;

use crate::common::{
    classify_response_with, error_text, now_epoch_secs, retry_after_ms, status_class,
};
use crate::openai_chat::int;
use crate::types;

pub(super) use crate::common::{bad_stream, reasoning, terminal};

/// Whether an SSE `event:` names an Interactions API event, GA or beta.
pub(super) fn is_interaction_event(kind: &str) -> bool {
    matches!(
        kind,
        "interaction.created"
            | "interaction.start"
            | "interaction.completed"
            | "interaction.complete"
            | "interaction.status_update"
            | "step.start"
            | "step.delta"
            | "step.stop"
            | "content.start"
            | "content.delta"
            | "content.stop"
            | "error"
    )
}

/// An Interactions API usage: the GA `total_*` counts or their short names. Thought tokens count toward the
/// completion, as on generateContent.
pub(super) fn interaction_usage(usage: &Value) -> types::Usage {
    let count = |long: &str, short: &str| {
        int(&usage[long])
            .or_else(|| int(&usage[short]))
            .unwrap_or_default()
    };
    let reasoning_tokens = count("total_thought_tokens", "thought_tokens");
    types::Usage {
        prompt_tokens: count("total_input_tokens", "input_tokens"),
        completion_tokens: count("total_output_tokens", "output_tokens") + reasoning_tokens,
        cached_tokens: count("total_cached_tokens", "cached_tokens"),
        reasoning_tokens,
        ..Default::default()
    }
}

pub(super) fn usage_from(metadata: &Value) -> types::Usage {
    let count = |value: &Value| int(value).unwrap_or_default();
    let reasoning_tokens = count(&metadata["thoughtsTokenCount"]);
    types::Usage {
        prompt_tokens: count(&metadata["promptTokenCount"]),
        // Candidates leave thinking out; `Usage::completion_tokens` includes it.
        completion_tokens: count(&metadata["candidatesTokenCount"]) + reasoning_tokens,
        cached_tokens: count(&metadata["cachedContentTokenCount"]),
        reasoning_tokens,
        ..Default::default()
    }
}
/// Classify an HTTP failure without making another request.
pub fn classify_response(response: &types::HttpResponse) -> types::ModelFailure {
    classify_response_with(response, classify)
}

/// Classify a failed response by its status, headers and provider error.
pub fn classify(status: u32, headers: &[types::Header], body: &[u8]) -> types::ModelFailure {
    classify_at(status, headers, body, now_epoch_secs())
}

fn classify_at(
    status: u32,
    headers: &[types::Header],
    body: &[u8],
    now_secs: i64,
) -> types::ModelFailure {
    let text = String::from_utf8_lossy(body);
    let parsed = serde_json::from_str::<Value>(&text).unwrap_or_default();
    let mut failure = classify_error_with_headers(
        i64::from(status),
        headers,
        parsed.get("error").unwrap_or(&parsed),
        &text,
    );
    // The provider's header is a definite wait; its RetryInfo is the fallback classify_error read.
    if let Some(wait) = retry_after_ms(headers, now_secs) {
        failure.retry_after_ms = wait;
    }
    failure
}

/// The status name a plain HTTP status stands for, when the body didn't name one and the class takes more than the
/// status to tell: the rest are [`status_class`]'s.
fn name_of(status: i64) -> &'static str {
    match status {
        400 => "INVALID_ARGUMENT",
        429 => "RESOURCE_EXHAUSTED",
        503 => "UNAVAILABLE",
        _ => "",
    }
}

pub(super) fn classify_error(status: i64, error: &Value, fallback: &str) -> types::ModelFailure {
    classify_error_with_headers(status, &[], error, fallback)
}

fn classify_error_with_headers(
    status: i64,
    headers: &[types::Header],
    error: &Value,
    fallback: &str,
) -> types::ModelFailure {
    use types::ErrorKind as Kind;
    let given = string(&error["status"]);
    let name = if given.is_empty() {
        name_of(status)
    } else {
        given
    };
    let json_message = error["message"].as_str().or_else(|| error.as_str());
    let http_status = u32::try_from(status).unwrap_or(0);
    let (classify_message, message) = error_text(json_message, http_status, headers, fallback, 200);
    let is = |expected: &str| name == expected;
    // The HTTP status decides first where it has a class of its own, whatever status name the body gives.
    let (class, kind) = if matches!(status, 402 | 413) {
        status_class(http_status)
    } else if is("FAILED_PRECONDITION") {
        ("terminal", Kind::ClientError)
    } else if is("INVALID_ARGUMENT") {
        if is_overflow(&classify_message) {
            ("overflow", Kind::ContextTooLong)
        } else if has_error_info(error, "API_KEY_INVALID") {
            ("auth", Kind::Unauthenticated)
        } else {
            ("terminal", Kind::ClientError)
        }
    } else if is("UNAUTHENTICATED") || is("PERMISSION_DENIED") {
        ("auth", Kind::Unauthenticated)
    } else if is("NOT_FOUND") {
        ("unavailable", Kind::ClientError)
    } else if is("RESOURCE_EXHAUSTED") {
        if has_per_day_quota(error) {
            ("quota", Kind::QuotaExhausted)
        } else {
            ("rate_limited", Kind::RateLimited)
        }
    } else if is("UNAVAILABLE") {
        ("overloaded", Kind::ServerError)
    } else if is("DEADLINE_EXCEEDED") {
        ("retryable", Kind::Timeout)
    } else {
        status_class(http_status)
    };
    types::ModelFailure {
        class: class.into(),
        kind,
        message,
        provider_code: if given.is_empty() {
            if status == 0 {
                String::new()
            } else {
                status.to_string()
            }
        } else {
            given.to_string()
        },
        retry_after_ms: retry_delay(error).unwrap_or(0),
        ..Default::default()
    }
}

pub(super) fn details(error: &Value) -> &[Value] {
    list(&error["details"])
}

fn is_detail(detail: &Value, name: &str) -> bool {
    detail["@type"]
        .as_str()
        .is_some_and(|kind| kind.ends_with(name))
}

/// A message that says the input is over the model's context. One about the output's limit, such as a
/// maxOutputTokens over the model's most, is the request's own error and stays terminal.
pub(super) fn is_overflow(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    if message.contains("output") {
        return false;
    }
    message.contains("input token count")
        || message.contains("prompt is too long")
        || message.contains("too many tokens")
        || (message.contains("context")
            && (message.contains("exceed") || message.contains("too long")))
        || (message.contains("token") && message.contains("exceeds the maximum"))
}

fn has_error_info(error: &Value, reason: &str) -> bool {
    details(error).iter().any(|detail| {
        is_detail(detail, "google.rpc.ErrorInfo") && string(&detail["reason"]) == reason
    })
}

pub(super) fn has_per_day_quota(error: &Value) -> bool {
    details(error)
        .iter()
        .filter(|detail| is_detail(detail, "google.rpc.QuotaFailure"))
        .flat_map(|detail| list(&detail["violations"]))
        .any(|violation| {
            ["quotaId", "quotaMetric"]
                .iter()
                .any(|key| string(&violation[key]).contains("PerDay"))
        })
}

pub(super) fn retry_delay(error: &Value) -> Option<i64> {
    details(error)
        .iter()
        .find(|detail| is_detail(detail, "google.rpc.RetryInfo"))
        .and_then(|detail| detail["retryDelay"].as_str())
        .and_then(duration_ms)
}

/// A duration such as 37s, 1.5s or 0.250s, in milliseconds.
pub(super) fn duration_ms(text: &str) -> Option<i64> {
    let seconds = text.trim().strip_suffix('s')?;
    let seconds: f64 = seconds.parse().ok()?;
    (seconds.is_finite() && seconds >= 0.0).then(|| (seconds * 1000.0).ceil() as i64)
}
