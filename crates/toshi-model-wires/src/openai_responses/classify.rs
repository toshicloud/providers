use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::common::{
    classify_response_with, error_text, http_date, retry_after, retry_after_ms, status_class,
};
use crate::types;

use super::*;

/// Classify an HTTP failure without making another request.
pub fn classify_response(response: &types::HttpResponse) -> types::ModelFailure {
    classify_response_with(response, classify)
}

/// Classify a failed response by its status, headers and provider error.
pub fn classify(status: u32, headers: &[types::Header], body: &[u8]) -> types::ModelFailure {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| {
            i64::try_from(time.as_millis()).unwrap_or(i64::MAX)
        });
    classify_at(status, headers, body, now)
}

fn classify_at(
    status: u32,
    headers: &[types::Header],
    body: &[u8],
    now: i64,
) -> types::ModelFailure {
    let text = String::from_utf8_lossy(body);
    let parsed = serde_json::from_str::<Value>(&text).unwrap_or_default();
    let mut failure = classify_error_with_headers(
        status,
        headers,
        parsed.get("error").unwrap_or(&parsed),
        &text,
    );
    failure.retry_after_ms = retry_after(headers);
    if failure.class == "rate_limited" && failure.retry_after_ms == 0 {
        failure.retry_after_ms = match headers
            .iter()
            .find(|header| header.name.eq_ignore_ascii_case("retry-after"))
        {
            Some(_) => retry_after_ms(headers, now.div_euclid(1000)).unwrap_or(0),
            None => reset_wait(headers, now).unwrap_or(0),
        };
        if failure.retry_after_ms == 0
            && headers
                .iter()
                .find(|header| header.name.eq_ignore_ascii_case("retry-after"))
                .is_some_and(|header| {
                    let value = header.value.trim();
                    value.parse::<i64>().is_err() && http_date(value).is_none()
                })
        {
            failure.retry_after_ms = reset_wait(headers, now).unwrap_or(0);
        }
    }
    if failure.class == "quota" {
        let reset = headers
            .iter()
            .filter(|header| {
                ["x-quota-reset-at", "x-quota-reset", "x-ratelimit-reset-at"]
                    .iter()
                    .any(|name| header.name.eq_ignore_ascii_case(name))
            })
            .filter_map(|header| {
                header
                    .value
                    .trim()
                    .parse::<i64>()
                    .ok()
                    .or_else(|| http_date(header.value.trim()))
            })
            .filter(|seconds| (0..=253_402_300_799).contains(seconds))
            .max()
            .or_else(|| {
                reset_wait(headers, now)
                    .map(|wait| now.saturating_add(wait).div_euclid(1000))
                    .filter(|seconds| (0..=253_402_300_799).contains(seconds))
            });
        if let Some(seconds) = reset {
            failure.reset_at = Some(types::Timestamp { seconds, nanos: 0 });
        }
    }
    failure
}

pub(super) fn classify_error(status: u32, error: &Value, fallback: &str) -> types::ModelFailure {
    classify_error_with_headers(status, &[], error, fallback)
}

fn classify_error_with_headers(
    status: u32,
    headers: &[types::Header],
    error: &Value,
    fallback: &str,
) -> types::ModelFailure {
    use types::ErrorKind as Kind;
    let code = string(&error["code"]);
    let kind = string(&error["type"]);
    let json_message = error["message"].as_str().or_else(|| error.as_str());
    let (classify_message, message) = error_text(json_message, status, headers, fallback, 200);
    let mentions = format!("{code} {kind} {classify_message} {fallback}").to_ascii_lowercase();
    let has = |sign: &str| code == sign || kind == sign;
    let message = if has("invalid_encrypted_content")
        && !message.to_ascii_lowercase().contains("encrypted")
    {
        format!("invalid_encrypted_content: {message}")
    } else {
        message
    };
    // ChatGPT (SIWC) token-sharing codes are terminal whatever the upstream status says: a 429, 403
    // or 5xx carrying one must not be retried or rate-limited. `mentions` spans `error.code`,
    // `error.type`, a top-level `code` and a `detail` body alike, and the codes are specific enough
    // that a mention can only be this error.
    let (class, error_kind) = if [
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_workplace_individual_usage_limit_exceeded",
    ]
    .iter()
    .any(|sign| mentions.contains(sign))
    {
        ("quota", Kind::QuotaExhausted)
    } else if [
        "chatpass_v2_scope_not_authorized",
        "chatpass_v2_invalid_authorization_context",
    ]
    .iter()
    .any(|sign| mentions.contains(sign))
    {
        ("auth", Kind::Unauthenticated)
    } else if [
        "subscription_sharing_user_not_eligible",
        "subscription_sharing_unsupported_capability",
        "subscription_sharing_route_not_supported",
        "subscription_sharing_invalid_user",
    ]
    .iter()
    .any(|sign| mentions.contains(sign))
    {
        ("terminal", Kind::ClientError)
    } else if matches!(status, 401 | 403 | 413) {
        status_class(status)
    } else if status == 402
        || ["insufficient_quota", "billing", "usage_limit_reached"]
            .iter()
            .any(|sign| mentions.contains(sign))
    {
        ("quota", Kind::QuotaExhausted)
    } else if status == 429 || (status == 200 && has("rate_limit_exceeded")) {
        ("rate_limited", Kind::RateLimited)
    } else if status == 529
        || has("overloaded_error")
        || (status == 503 && (mentions.contains("busy") || mentions.contains("overloaded")))
    {
        ("overloaded", Kind::ServerError)
    // A 404 that names no model is a wrong path, not a model this account lacks: it stays terminal below.
    } else if matches!(status, 404 | 200)
        && (has("model_not_found")
            || has("model_withdrawn")
            || (classify_message.to_ascii_lowercase().contains("model")
                && mentions.contains("withdrawn")))
    {
        ("unavailable", Kind::ClientError)
    } else if matches!(status, 200 | 400)
        && (has("context_length_exceeded") || mentions.contains("context_length_exceeded"))
    {
        ("overflow", Kind::ContextTooLong)
    } else if (status == 200 || (400..500).contains(&status))
        && (has("content_policy_violation")
            || has("content_filter")
            || has("image_content_policy_violation")
            || has("bio_policy")
            || has("misalignment_policy_violation"))
    {
        ("terminal", Kind::PolicyDenied)
    } else if status == 200 && has("refusal") {
        ("refusal", Kind::Unspecified)
    } else if (400..500).contains(&status)
        || (status == 200
            && [
                "invalid_prompt",
                "invalid_encrypted_content",
                "invalid_image",
                "invalid_image_url",
                "invalid_base64_image",
                "invalid_image_format",
                "invalid_image_mode",
                "image_too_small",
                "image_too_large",
                "image_file_too_large",
                "empty_image_file",
                "image_file_not_found",
                "image_parse_error",
                "unsupported_image_media_type",
                "failed_to_download_image",
                "data_residency_mismatch",
                "invalid_request_error",
            ]
            .into_iter()
            .any(has))
    {
        ("terminal", Kind::ClientError)
    } else {
        status_class(status)
    };
    types::ModelFailure {
        class: class.into(),
        kind: error_kind,
        message,
        provider_code: if code.is_empty() {
            kind.into()
        } else {
            code.into()
        },
        ..Default::default()
    }
}

// OpenAI sends a duration for each exhausted window; wait for the last window to reopen.
fn reset_wait(headers: &[types::Header], now: i64) -> Option<i64> {
    headers
        .iter()
        .filter(|header| {
            let name = header.name.to_ascii_lowercase();
            name == "x-ratelimit-reset" || name.starts_with("x-ratelimit-reset-")
        })
        .filter_map(|header| {
            let value = header.value.trim();
            if let Ok(seconds) = value.parse::<i64>() {
                let ms = seconds.saturating_mul(1000);
                return (seconds >= 0).then(|| {
                    if seconds >= 1_000_000_000 {
                        ms.saturating_sub(now).max(0)
                    } else {
                        ms
                    }
                });
            }
            if let Some(date) = http_date(value) {
                return Some(date.saturating_mul(1000).saturating_sub(now).max(0));
            }
            let mut rest = value;
            let mut total = 0.0;
            while !rest.is_empty() {
                let (number, unit) =
                    rest.split_at(rest.find(|c: char| c != '.' && !c.is_ascii_digit())?);
                let number: f64 = number.parse().ok()?;
                let (prefix, scale) = [
                    ("ms", 1.0),
                    ("s", 1_000.0),
                    ("m", 60_000.0),
                    ("h", 3_600_000.0),
                    ("d", 86_400_000.0),
                ]
                .into_iter()
                .find(|(prefix, _)| unit.starts_with(prefix))?;
                rest = &unit[prefix.len()..];
                total += number * scale;
            }
            (!value.is_empty() && total.is_finite()).then_some(total.ceil() as i64)
        })
        .max()
}

#[test]
fn encrypted_content_frame_retains_the_signal_without_duplicating_it() {
    for (message, expected) in [
        ("Rejected", "invalid_encrypted_content: Rejected"),
        (
            "Encrypted content is invalid",
            "Encrypted content is invalid",
        ),
    ] {
        let error = serde_json::json!({"type": "invalid_encrypted_content", "message": message});
        let failure = classify_error(200, &error, "");
        assert_eq!(failure.class, "terminal");
        assert_eq!(failure.kind, types::ErrorKind::ClientError);
        assert_eq!(failure.message, expected);
    }
}
