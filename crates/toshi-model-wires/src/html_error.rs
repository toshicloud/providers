//! Bounded, pure-Rust summarizer for raw HTML upstream error responses so model wire classifiers
//! never dump raw `<!DOCTYPE html>` / `<style>` markup into `ModelFailure.message`.

use crate::types;

/// Maximum bytes of an HTML response scanned while extracting a fallback error summary.
const MAX_HTML_SCAN_BYTES: usize = 64 * 1024;

/// Maximum bytes inspected after leading HTML comments when sniffing HTML structure.
const MAX_SNIFF_BYTES: usize = 4 * 1024;

/// Maximum raw bytes buffered for `<title>` or `<h1>` before entity decoding and truncation.
const MAX_HEADING_BUFFER_BYTES: usize = 1024;

/// Build the fallback failure message for a non-JSON upstream error body.
///
/// Non-HTML bodies preserve the exact legacy `text.chars().take(max_chars)` behavior.
/// HTML bodies (detected by `Content-Type` or body markup) are stripped of scripts, styles,
/// noscript blocks, comments and tags, entity-decoded, collapsed to one line, deduplicated against
/// the HTTP status phrase, and truncated safely at `max_chars` Unicode scalar values.
pub(crate) fn fallback_error_message(
    status: u32,
    headers: &[types::Header],
    text: &str,
    max_chars: usize,
) -> String {
    if !is_html_response(headers, text) {
        return text.chars().take(max_chars).collect();
    }
    if max_chars == 0 {
        return String::new();
    }
    let summary = summarize_html_error(status, text, max_chars);
    truncate_chars(&summary, max_chars)
}

fn is_html_response(headers: &[types::Header], text: &str) -> bool {
    has_html_content_type(headers) || looks_like_html(text)
}

fn has_html_content_type(headers: &[types::Header]) -> bool {
    headers.iter().any(|header| {
        header.name.eq_ignore_ascii_case("content-type")
            && header
                .value
                .split(';')
                .next()
                .map(str::trim)
                .is_some_and(|media| {
                    media.eq_ignore_ascii_case("text/html")
                        || media.eq_ignore_ascii_case("application/xhtml+xml")
                })
    })
}

fn looks_like_html(text: &str) -> bool {
    let trimmed = text.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
    if starts_with_doctype_html(trimmed)
        || starts_with_tag_ci(trimmed, "html")
        || starts_with_tag_ci(trimmed, "head")
        || starts_with_tag_ci(trimmed, "body")
    {
        return true;
    }
    if trimmed.starts_with("<!--") {
        return comment_followed_by_html_structure(trimmed);
    }
    false
}

fn starts_with_doctype_html(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 9 || !bytes[..9].eq_ignore_ascii_case(b"<!doctype") {
        return false;
    }
    let mut i = 9;
    let ws_start = i;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == ws_start || i + 4 > bytes.len() || !bytes[i..i + 4].eq_ignore_ascii_case(b"html") {
        return false;
    }
    let after = i + 4;
    after == bytes.len() || bytes[after] == b'>' || bytes[after].is_ascii_whitespace()
}

fn starts_with_doctype_any(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 9 || !bytes[..9].eq_ignore_ascii_case(b"<!doctype") {
        return false;
    }
    bytes.len() == 9 || bytes[9] == b'>' || bytes[9].is_ascii_whitespace()
}

fn starts_with_tag_ci(text: &str, tag: &str) -> bool {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let end = 1 + tag_bytes.len();
    if bytes.len() < end || bytes[0] != b'<' || !bytes[1..end].eq_ignore_ascii_case(tag_bytes) {
        return false;
    }
    end == bytes.len()
        || bytes[end] == b'>'
        || bytes[end] == b'/'
        || bytes[end].is_ascii_whitespace()
}

fn comment_followed_by_html_structure(trimmed: &str) -> bool {
    let scan_end = trimmed.floor_char_boundary(MAX_HTML_SCAN_BYTES.min(trimmed.len()));
    let mut rest = &trimmed[..scan_end];
    while let Some(after_open) = rest.strip_prefix("<!--") {
        let Some(end) = after_open.find("-->") else {
            return false;
        };
        rest = after_open[end + 3..].trim_start();
    }
    if rest.is_empty() {
        return false;
    }
    let sniff_end = rest.floor_char_boundary(MAX_SNIFF_BYTES.min(rest.len()));
    let rest = &rest[..sniff_end];
    let mut pos = 0;
    while pos < rest.len() {
        let Some(rel) = rest[pos..].find('<') else {
            break;
        };
        let at = pos + rel;
        let tail = &rest[at..];
        if let Some(after_open) = tail.strip_prefix("<!--") {
            let Some(end) = after_open.find("-->") else {
                return false;
            };
            pos = at + 4 + end + 3;
            continue;
        }
        if starts_with_doctype_any(tail)
            || starts_with_tag_ci(tail, "html")
            || starts_with_tag_ci(tail, "head")
            || starts_with_tag_ci(tail, "title")
            || starts_with_tag_ci(tail, "h1")
            || starts_with_tag_ci(tail, "body")
        {
            return true;
        }
        pos = at + 1;
    }
    false
}

struct HtmlParts {
    title: String,
    h1: String,
    body_other: String,
}

fn summarize_html_error(status: u32, text: &str, max_chars: usize) -> String {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let scan_end = text.floor_char_boundary(MAX_HTML_SCAN_BYTES.min(text.len()));
    let max_body_bytes = max_chars.saturating_mul(8).max(2048);
    let parts = extract_html_parts(&text[..scan_end], max_body_bytes);

    let title = decode_and_clean(&parts.title);
    let h1 = decode_and_clean(&parts.h1);
    let body = decode_and_clean(&parts.body_other);
    let has_visible_text = !title.is_empty() || !h1.is_empty() || !body.is_empty();

    let reason = http_reason_phrase(status);
    let status_prefix = match (status, reason) {
        (0, _) => None,
        (code, Some(phrase)) => Some(format!("HTTP {code} {phrase}")),
        (code, None) => Some(format!("HTTP {code}")),
    };

    if !has_visible_text {
        return match status_prefix {
            Some(prefix) => format!("{prefix} (upstream returned an HTML error page)"),
            None => "Upstream returned an HTML error page".to_string(),
        };
    }

    let mut details: Vec<String> = Vec::new();
    let redundant_with_status = |candidate: &str| {
        status_prefix
            .as_deref()
            .is_some_and(|prefix| is_redundant_with_status(candidate, prefix, status, reason))
    };

    if !title.is_empty() && !redundant_with_status(&title) {
        details.push(title);
    }
    if !h1.is_empty() && !redundant_with_status(&h1) {
        if let Some(first) = details.first_mut() {
            if is_redundant_with_piece(&h1, first) {
                // Already conveyed by <title>.
            } else if is_redundant_with_piece(first, &h1) {
                *first = h1;
            } else {
                details.push(h1);
            }
        } else {
            details.push(h1);
        }
    }
    if !body.is_empty()
        && !redundant_with_status(&body)
        && !details
            .iter()
            .any(|existing| is_redundant_with_piece(&body, existing))
    {
        details.push(body);
    }

    match (status_prefix, details.is_empty()) {
        (Some(prefix), true) => prefix,
        (Some(prefix), false) => format!("{prefix}: {}", details.join(" — ")),
        (None, true) => "Upstream returned an HTML error page".to_string(),
        (None, false) => details.join(" — "),
    }
}

fn extract_html_parts(scan: &str, max_body_bytes: usize) -> HtmlParts {
    let bytes = scan.as_bytes();
    let mut i = 0;

    let mut title = String::new();
    let mut title_done = false;
    let mut in_title = false;

    let mut h1 = String::new();
    let mut h1_done = false;
    let mut in_h1 = false;

    let mut in_head = false;
    let mut in_body = false;
    let mut saw_body = false;

    let mut body_text = String::new();
    let mut other_text = String::new();

    let push_bounded = |dst: &mut String, chunk: &str, cap: usize| {
        if dst.len() >= cap || chunk.is_empty() {
            return;
        }
        let room = cap - dst.len();
        if chunk.len() <= room {
            dst.push_str(chunk);
        } else {
            let cut = chunk.floor_char_boundary(room);
            dst.push_str(&chunk[..cut]);
        }
    };

    let push_space = |dst: &mut String, cap: usize| {
        if !dst.is_empty() && !dst.ends_with(' ') && dst.len() < cap {
            dst.push(' ');
        }
    };

    while i < bytes.len() {
        if bytes[i] != b'<' {
            let next_lt = scan[i..].find('<').map_or(bytes.len(), |rel| i + rel);
            let chunk = &scan[i..next_lt];
            if in_title && !title_done {
                push_bounded(&mut title, chunk, MAX_HEADING_BUFFER_BYTES);
            } else if in_h1 && !h1_done {
                push_bounded(&mut h1, chunk, MAX_HEADING_BUFFER_BYTES);
            } else if in_body {
                push_bounded(&mut body_text, chunk, max_body_bytes);
            } else if !in_head {
                push_bounded(&mut other_text, chunk, max_body_bytes);
            }
            i = next_lt;
            continue;
        }

        // HTML comment: <!-- ... -->
        if scan[i..].starts_with("<!--") {
            match scan[i + 4..].find("-->") {
                Some(rel) => i = i + 4 + rel + 3,
                None => i = bytes.len(),
            }
            continue;
        }

        // Declaration or processing instruction: <!DOCTYPE ...>, <?xml ...?>
        if i + 1 < bytes.len() && matches!(bytes[i + 1], b'!' | b'?') {
            match scan[i + 2..].find('>') {
                Some(rel) => i = i + 2 + rel + 1,
                None => i = bytes.len(),
            }
            continue;
        }

        // Bare '<' not starting a tag (e.g. "x < 5").
        let next_byte = bytes.get(i + 1).copied();
        let is_tag_start = next_byte.is_some_and(|b| b == b'/' || b.is_ascii_alphabetic());
        if !is_tag_start {
            if in_title && !title_done {
                push_bounded(&mut title, "<", MAX_HEADING_BUFFER_BYTES);
            } else if in_h1 && !h1_done {
                push_bounded(&mut h1, "<", MAX_HEADING_BUFFER_BYTES);
            } else if in_body {
                push_bounded(&mut body_text, "<", max_body_bytes);
            } else if !in_head {
                push_bounded(&mut other_text, "<", max_body_bytes);
            }
            i += 1;
            continue;
        }

        let closing = next_byte == Some(b'/');
        let name_start = i + 1 + usize::from(closing);
        let mut name_end = name_start;
        while name_end < bytes.len() && bytes[name_end].is_ascii_alphanumeric() {
            name_end += 1;
        }
        let Some(tag_end) = find_tag_end(scan, i) else {
            break;
        };
        let tag_name = &scan[name_start..name_end];
        let self_closing = !closing && is_self_closing_tag(bytes, name_end, tag_end);

        if !closing
            && (is_raw_text_block_tag(tag_name)
                || (!self_closing && tag_name.eq_ignore_ascii_case("svg")))
        {
            i = find_closing_tag_end(scan, tag_end, tag_name);
            continue;
        }

        if tag_name.eq_ignore_ascii_case("head") {
            if closing {
                in_head = false;
                if in_title {
                    in_title = false;
                    if !title.trim().is_empty() {
                        title_done = true;
                    }
                }
            } else if !self_closing {
                in_head = true;
            }
        } else if tag_name.eq_ignore_ascii_case("body") {
            in_head = false;
            if in_title {
                in_title = false;
                if !title.trim().is_empty() {
                    title_done = true;
                }
            }
            if closing {
                in_body = false;
                if in_h1 {
                    in_h1 = false;
                    if !h1.trim().is_empty() {
                        h1_done = true;
                    }
                }
            } else if !self_closing {
                in_body = true;
                saw_body = true;
            }
        } else if tag_name.eq_ignore_ascii_case("title") {
            if closing {
                if in_title {
                    in_title = false;
                    if !title.trim().is_empty() {
                        title_done = true;
                    }
                }
            } else if !self_closing && !title_done {
                in_title = true;
            }
        } else if tag_name.eq_ignore_ascii_case("h1") {
            in_head = false;
            if in_title {
                in_title = false;
                if !title.trim().is_empty() {
                    title_done = true;
                }
            }
            if closing {
                if in_h1 {
                    in_h1 = false;
                    if !h1.trim().is_empty() {
                        h1_done = true;
                    }
                }
                if in_body {
                    push_space(&mut body_text, max_body_bytes);
                } else {
                    push_space(&mut other_text, max_body_bytes);
                }
            } else if !self_closing && !h1_done {
                in_h1 = true;
            }
        } else {
            if !closing && is_implicit_body_tag(tag_name) {
                in_head = false;
                if in_title {
                    in_title = false;
                    if !title.trim().is_empty() {
                        title_done = true;
                    }
                }
                if in_h1 {
                    in_h1 = false;
                    if !h1.trim().is_empty() {
                        h1_done = true;
                    }
                }
            }
            if is_separator_tag(tag_name) {
                if in_title && !title_done {
                    push_space(&mut title, MAX_HEADING_BUFFER_BYTES);
                } else if in_h1 && !h1_done {
                    push_space(&mut h1, MAX_HEADING_BUFFER_BYTES);
                } else if in_body {
                    push_space(&mut body_text, max_body_bytes);
                } else if !in_head {
                    push_space(&mut other_text, max_body_bytes);
                }
            }
        }

        i = tag_end;
    }

    let body_other = if saw_body { body_text } else { other_text };

    HtmlParts {
        title,
        h1,
        body_other,
    }
}

fn find_tag_end(scan: &str, start: usize) -> Option<usize> {
    let bytes = scan.as_bytes();
    let mut pos = start + 1;
    let mut quote: Option<u8> = None;
    while pos < bytes.len() {
        let b = bytes[pos];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(pos + 1);
        }
        pos += 1;
    }
    None
}

fn find_closing_tag_end(scan: &str, start: usize, tag: &str) -> usize {
    let bytes = scan.as_bytes();
    let tag_bytes = tag.as_bytes();
    let mut pos = start;
    while pos < bytes.len() {
        let Some(rel) = scan[pos..].find("</") else {
            return bytes.len();
        };
        let after_slash = pos + rel + 2;
        if after_slash + tag_bytes.len() <= bytes.len()
            && bytes[after_slash..after_slash + tag_bytes.len()].eq_ignore_ascii_case(tag_bytes)
        {
            let mut end = after_slash + tag_bytes.len();
            while end < bytes.len() && bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            if end < bytes.len() && bytes[end] == b'>' {
                return end + 1;
            }
        }
        pos = after_slash;
    }
    bytes.len()
}

/// Whether a start tag ends with genuine self-closing syntax (`/>`), ignoring any `/` inside
/// quoted or unquoted attribute values (e.g. `data-origin=https://proxy.example/`).
fn is_self_closing_tag(bytes: &[u8], name_end: usize, tag_end: usize) -> bool {
    let mut end = tag_end - 1;
    while end > name_end && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    if end == name_end || bytes[end - 1] != b'/' {
        return false;
    }
    let slash_pos = end - 1;
    // Walk attributes from name_end to slash_pos to confirm slash_pos is not inside an attribute value.
    let mut pos = name_end;
    while pos < slash_pos {
        while pos < slash_pos && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= slash_pos {
            return true;
        }
        // Attribute name.
        while pos < slash_pos && !bytes[pos].is_ascii_whitespace() && bytes[pos] != b'=' {
            pos += 1;
        }
        while pos < slash_pos && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < slash_pos && bytes[pos] == b'=' {
            pos += 1;
            while pos < slash_pos && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= slash_pos {
                // `attr=/` -> slash is the unquoted attribute value itself.
                return false;
            }
            if matches!(bytes[pos], b'"' | b'\'') {
                let quote = bytes[pos];
                pos += 1;
                while pos < slash_pos && bytes[pos] != quote {
                    pos += 1;
                }
                if pos >= slash_pos {
                    return false;
                }
                pos += 1;
            } else {
                // Unquoted attribute value runs until whitespace or `>`.
                while pos < slash_pos && !bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos == slash_pos {
                    // No whitespace separated the unquoted attribute value from `/`.
                    return false;
                }
            }
        }
    }
    true
}

fn is_raw_text_block_tag(tag: &str) -> bool {
    tag.eq_ignore_ascii_case("script")
        || tag.eq_ignore_ascii_case("style")
        || tag.eq_ignore_ascii_case("noscript")
}

fn is_implicit_body_tag(tag: &str) -> bool {
    const TAGS: &[&str] = &[
        "p", "div", "h2", "h3", "h4", "h5", "h6", "center", "main", "section", "article", "header",
        "footer", "pre", "table", "ul", "ol", "form", "hr",
    ];
    TAGS.iter()
        .any(|candidate| tag.eq_ignore_ascii_case(candidate))
}

fn is_separator_tag(tag: &str) -> bool {
    const TAGS: &[&str] = &[
        "br",
        "hr",
        "p",
        "div",
        "li",
        "tr",
        "td",
        "th",
        "dt",
        "dd",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "footer",
        "main",
        "section",
        "article",
        "aside",
        "nav",
        "pre",
        "blockquote",
        "form",
        "table",
        "ul",
        "ol",
        "dl",
        "center",
    ];
    TAGS.iter()
        .any(|candidate| tag.eq_ignore_ascii_case(candidate))
}

fn decode_and_clean(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(512));
    let mut pending_space = false;

    let push_clean_char = |out: &mut String, pending_space: &mut bool, c: char| {
        if c == '\r' || c == '\n' || c == '\t' || c == '\u{00a0}' || c.is_whitespace() {
            if !out.is_empty() {
                *pending_space = true;
            }
        } else if c.is_control() || c == '\u{feff}' {
            // Drop C0/DEL/C1 control characters (including ANSI escapes, NUL) and BOM.
        } else {
            if *pending_space {
                out.push(' ');
                *pending_space = false;
            }
            out.push(c);
        }
    };

    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some((decoded, consumed)) = decode_entity(&raw[i..])
        {
            push_clean_char(&mut out, &mut pending_space, decoded);
            i += consumed;
            continue;
        }
        let ch = raw[i..].chars().next().expect("non-empty slice");
        push_clean_char(&mut out, &mut pending_space, ch);
        i += ch.len_utf8();
    }
    out
}

fn decode_entity(slice: &str) -> Option<(char, usize)> {
    // Cap scan length so an unterminated '&' never scans far.
    let search_end = slice.floor_char_boundary(16.min(slice.len()));
    let semi = slice[1..search_end].find(';')?;
    let body = &slice[1..1 + semi];
    let consumed = semi + 2;

    if let Some(num) = body.strip_prefix('#') {
        let code = if let Some(hex) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
            if hex.is_empty() || hex.len() > 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            u32::from_str_radix(hex, 16).ok()?
        } else {
            if num.is_empty() || num.len() > 7 || !num.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            num.parse::<u32>().ok()?
        };
        let ch = char::from_u32(code)?;
        return Some((ch, consumed));
    }

    let ch = if body.eq_ignore_ascii_case("amp") {
        '&'
    } else if body.eq_ignore_ascii_case("lt") {
        '<'
    } else if body.eq_ignore_ascii_case("gt") {
        '>'
    } else if body.eq_ignore_ascii_case("quot") {
        '"'
    } else if body.eq_ignore_ascii_case("apos") {
        '\''
    } else if body.eq_ignore_ascii_case("nbsp") {
        ' '
    } else if body.eq_ignore_ascii_case("mdash") {
        '—'
    } else if body.eq_ignore_ascii_case("ndash") {
        '–'
    } else if body.eq_ignore_ascii_case("hellip") {
        '…'
    } else {
        return None;
    };
    Some((ch, consumed))
}

fn http_reason_phrase(status: u32) -> Option<&'static str> {
    match status {
        400 => Some("Bad Request"),
        401 => Some("Unauthorized"),
        402 => Some("Payment Required"),
        403 => Some("Forbidden"),
        404 => Some("Not Found"),
        405 => Some("Method Not Allowed"),
        407 => Some("Proxy Authentication Required"),
        408 => Some("Request Timeout"),
        409 => Some("Conflict"),
        410 => Some("Gone"),
        413 => Some("Payload Too Large"),
        414 => Some("URI Too Long"),
        415 => Some("Unsupported Media Type"),
        422 => Some("Unprocessable Content"),
        429 => Some("Too Many Requests"),
        451 => Some("Unavailable For Legal Reasons"),
        500 => Some("Internal Server Error"),
        501 => Some("Not Implemented"),
        502 => Some("Bad Gateway"),
        503 => Some("Service Unavailable"),
        504 => Some("Gateway Timeout"),
        505 => Some("HTTP Version Not Supported"),
        520 => Some("Web Server Returned an Unknown Error"),
        521 => Some("Web Server Is Down"),
        522 => Some("Connection Timed Out"),
        523 => Some("Origin Is Unreachable"),
        524 => Some("A Timeout Occurred"),
        525 => Some("SSL Handshake Failed"),
        526 => Some("Invalid SSL Certificate"),
        529 => Some("Overloaded"),
        _ => None,
    }
}

fn words_of(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

fn alnum_key(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn contains_word_slice(haystack: &[String], needle: &[String]) -> bool {
    !needle.is_empty()
        && needle.len() <= haystack.len()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

fn is_redundant_with_piece(candidate: &str, existing: &str) -> bool {
    let cand_words = words_of(candidate);
    if cand_words.is_empty() {
        return true;
    }
    let existing_words = words_of(existing);
    if contains_word_slice(&existing_words, &cand_words) {
        return true;
    }
    let cand_key = alnum_key(candidate);
    !cand_key.is_empty() && cand_key == alnum_key(existing)
}

fn is_redundant_with_status(
    candidate: &str,
    status_prefix: &str,
    status: u32,
    reason: Option<&str>,
) -> bool {
    if is_redundant_with_piece(candidate, status_prefix) {
        return true;
    }
    // Also catch hyphenation differences like "504 Gateway Time-out" vs "504 Gateway Timeout".
    let cand_key = alnum_key(candidate);
    if cand_key.is_empty() {
        return true;
    }
    if let Some(phrase) = reason {
        let reason_key = alnum_key(phrase);
        let code_reason_key = format!("{status}{reason_key}");
        if cand_key == reason_key || cand_key == code_reason_key {
            return true;
        }
    }
    false
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = text.chars().take(max_chars - 1).collect();
    let trimmed_len = out.trim_end().len();
    out.truncate(trimmed_len);
    out.push('…');
    out
}
