//! Every wire answers the same class and kind to an HTTP status that says it by itself.

use crate::types;
use crate::types::ErrorKind as Kind;

use crate::{anthropic_messages, google, ollama, openai_chat, openai_responses};

type Classify = fn(u32, &[types::Header], &[u8]) -> types::ModelFailure;

const WIRES: [(&str, Classify); 5] = [
    (openai_chat::WIRE, openai_chat::classify),
    (ollama::WIRE, ollama::classify),
    (openai_responses::WIRE, openai_responses::classify),
    (anthropic_messages::WIRE, anthropic_messages::classify),
    (google::WIRE, google::classify),
];

fn assert_class(wire: &str, failure: &types::ModelFailure, class: &str, kind: Kind) {
    assert_eq!(
        (failure.class.as_str(), failure.kind),
        (class, kind),
        "{wire}: {}",
        failure.message
    );
}

#[test]
fn a_status_that_says_its_class_reads_the_same_on_every_wire() {
    let page =
        b"<html><head><title>gateway</title></head><body><p>upstream</p></body></html>".as_slice();
    for (wire, classify) in WIRES {
        for body in [
            b"".as_slice(),
            b"upstream",
            b"{}",
            br#"{"error":{"message":"upstream"}}"#,
            page,
        ] {
            for (status, class, kind) in [
                (401, "auth", Kind::Unauthenticated),
                (402, "quota", Kind::QuotaExhausted),
                (403, "auth", Kind::Unauthenticated),
                (413, "terminal", Kind::PayloadTooLarge),
                (422, "terminal", Kind::ClientError),
                (429, "rate_limited", Kind::RateLimited),
                (500, "retryable", Kind::ServerError),
                (504, "retryable", Kind::Timeout),
                (529, "overloaded", Kind::ServerError),
            ] {
                assert_class(
                    &format!("{wire} {status}"),
                    &classify(status, &[], body),
                    class,
                    kind,
                );
            }
        }
    }
}

#[test]
fn a_model_that_is_not_served_is_unavailable_on_every_wire() {
    let body = br#"{"error":{"code":"model_not_found","message":"The model `m1` does not exist"}}"#;
    for (wire, classify) in WIRES {
        assert_class(
            wire,
            &classify(404, &[], body),
            "unavailable",
            Kind::ClientError,
        );
    }
}

/// The Responses API names a missing model by its code, so its 404 without one is a wrong path; the other wires'
/// providers don't, so any 404 of theirs is the model's.
#[test]
fn a_404_that_names_nothing_is_terminal_only_where_the_provider_names_a_missing_model() {
    for (wire, classify) in WIRES {
        let class = if wire == openai_responses::WIRE {
            "terminal"
        } else {
            "unavailable"
        };
        assert_class(
            wire,
            &classify(404, &[], b"not found"),
            class,
            Kind::ClientError,
        );
    }
}

/// A wait counts for any failure, not only a rate limit: an overloaded provider names one too.
#[test]
fn a_wait_the_provider_asks_for_is_kept_whatever_the_class() {
    let headers = [types::Header {
        name: "Retry-After".into(),
        value: "7".into(),
    }];
    for (wire, classify) in WIRES {
        for status in [429, 500, 503, 529] {
            let failure = classify(status, &headers, b"{}");
            assert_eq!(failure.retry_after_ms, 7000, "{wire} {status}");
        }
    }
}
