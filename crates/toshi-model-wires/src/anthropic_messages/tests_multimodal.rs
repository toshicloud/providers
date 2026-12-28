//! Images, PDFs and file references in user turns and tool results.

use super::*;

use serde_json::{Value, json};

use crate::test_support::encoded_body;

const BASE: &str = "https://api.anthropic.com";

fn body(steps: Value) -> Value {
    let request = json!({
        "modelRef": "anthropic/claude-sonnet-4-5",
        "settings": {"cache_retention": "none"},
        "steps": steps,
    });
    encoded_body(request, BASE, encode)
}

/// The content blocks of a request holding one step of `kind` with `parts`.
fn turn(kind: &str, parts: Value) -> Value {
    body(json!([{"kind": kind, "parts": parts}]))["messages"][0]["content"].clone()
}

fn blob(media_type: &str, uri: &str, name: &str) -> Value {
    json!({"blob": {"mediaType": media_type, "uri": uri, "name": name}})
}

fn text(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn base64(kind: &str, media_type: &str, data: &str) -> Value {
    json!({"type": kind, "source": {"type": "base64", "media_type": media_type, "data": data}})
}

fn url(kind: &str, url: &str) -> Value {
    json!({"type": kind, "source": {"type": "url", "url": url}})
}

fn titled(mut block: Value, title: &str) -> Value {
    block["title"] = json!(title);
    block
}

#[test]
fn user_media_and_file_refs_keep_the_parts_order() {
    let content = turn(
        "STEP_KIND_USER",
        json!([
            {"text": "one"},
            {"text": "two"},
            {"image": {"mediaType": "image/png", "data": "AQI="}},
            blob("image/jpeg", "https://example.com/a.jpg", "a.jpg"),
            {"text": "three"},
            blob("application/pdf", "data:application/pdf;base64,AwQ=", "spec.pdf"),
            blob("Application/PDF", "HTTPS://example.com/b.pdf", " paper "),
            {"fileRef": "/work/notes.txt"},
        ]),
    );
    assert_eq!(
        content,
        json!([
            text("one\ntwo"),
            base64("image", "image/png", "AQI="),
            url("image", "https://example.com/a.jpg"),
            text("three"),
            titled(base64("document", "application/pdf", "AwQ="), "spec.pdf"),
            titled(url("document", "HTTPS://example.com/b.pdf"), "paper"),
            text("[file: /work/notes.txt]"),
        ])
    );
}

#[test]
fn a_data_uri_names_the_media_type_a_blob_leaves_out() {
    let content = turn(
        "STEP_KIND_NOTE",
        json!([
            blob("", "DATA:image/webp;name=x;BASE64,AQI=", ""),
            blob("", "data:application/pdf;base64,AwQ=", ""),
        ]),
    );
    assert_eq!(
        content,
        json!([
            base64("image", "image/webp", "AQI="),
            base64("document", "application/pdf", "AwQ=")
        ])
    );
}

#[test]
fn an_untrusted_file_ref_is_fenced() {
    let content = turn(
        "STEP_KIND_MESSAGE",
        json!([{"fileRef": "/tmp/<x>", "source": {"uri": "acme/peer", "untrusted": true}}]),
    );
    assert_eq!(
        content,
        json!([text(
            "<untrusted_content source=\"acme/peer\">[file: /tmp/&lt;x>]</untrusted_content>"
        )])
    );
}

#[test]
fn unsafe_or_unsupported_media_is_left_out() {
    let parts = [
        blob("image/png", "http://example.com/a.png", ""),
        blob("image/png", "file:///etc/passwd", ""),
        blob("application/pdf", "javascript:alert(1)", ""),
        blob("image/png", "https:///no-host.png", ""),
        blob("image/png", "https://example.com/a b.png", ""),
        blob("image/png", "data:image/png;base64,not base64", ""),
        blob("image/png; charset=x", "https://example.com/a.png", ""),
        blob("text/html", "https://example.com/a.html", ""),
        blob("", "https://example.com/a.png", ""),
    ];
    for part in parts {
        let content = turn("STEP_KIND_USER", json!([{"text": "see"}, part]));
        assert_eq!(content, json!([text("see")]), "{part}");
    }
}

fn tool_round(status: &str) -> Value {
    body(json!([
        {"kind": "STEP_KIND_USER", "parts": [{"text": "read"}]},
        {"kind": "STEP_KIND_AGENT", "toolCalls": [{"id": "c1", "name": "read", "arguments": "{}"}]},
        {"kind": "STEP_KIND_TOOL", "toolCallId": "c1", "status": status, "parts": [
            blob("application/pdf", "https://example.com/b.pdf", "b.pdf"),
            blob("image/png", "https://example.com/a.png", ""),
        ]},
    ]))["messages"][2]["content"]
        .clone()
}

#[test]
fn tool_result_media_stays_inline_on_success() {
    let content = tool_round("TASK_STATE_SUCCEEDED");
    assert_eq!(
        content[0]["content"],
        json!([
            titled(url("document", "https://example.com/b.pdf"), "b.pdf"),
            url("image", "https://example.com/a.png"),
        ])
    );
}

#[test]
fn a_failed_tool_result_hoists_its_media_under_a_label_per_type() {
    let content = tool_round("TASK_STATE_FAILED");
    assert_eq!(
        content[0]["content"],
        json!("[document from failed tool call c1]")
    );
    assert_eq!(
        content.as_array().unwrap()[1..],
        [
            text("[document from failed tool call c1]"),
            titled(url("document", "https://example.com/b.pdf"), "b.pdf"),
            text("[image from failed tool call c1]"),
            url("image", "https://example.com/a.png"),
        ]
    );
}

#[test]
fn malformed_https_authority_and_base64_are_dropped() {
    let parts = [
        blob("image/png", "https://example.com:abc/image.png", ""),
        blob("image/png", "https://:443/a.png", ""),
        blob("image/png", "data:image/png;base64,====", ""),
    ];
    for part in parts {
        let content = turn("STEP_KIND_USER", json!([{"text": "see"}, part]));
        assert_eq!(content, json!([text("see")]), "{part}");
    }
}
