//! The media a prompt part may name by URI or MIME type: `image/<subtype>` types, `data:<mime>;base64,...`
//! URIs and `https` URLs. Every check fails closed, and nothing here opens a file or a URL.

use std::borrow::Cow;

/// Whether `media_type` is `image/<subtype>`: `image` in any case, then a non-empty subtype of ASCII letters,
/// digits, `+`, `-` and `.`, so no parameter, delimiter or whitespace rides into a URL or a request field.
#[must_use]
pub fn is_image_media_type(media_type: &str) -> bool {
    media_type.split_once('/').is_some_and(|(kind, subtype)| {
        kind.eq_ignore_ascii_case("image")
            && !subtype.is_empty()
            && subtype
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    })
}

/// The media type and payload of a `data:<mime>;base64,<payload>` URI, both markers in any case, the type's
/// parameters dropped and the payload's line breaks removed. `None` for any other URI, and for a payload that
/// is empty or isn't shaped as standard base64.
#[must_use]
pub fn base64_data_uri(uri: &str) -> Option<(&str, Cow<'_, str>)> {
    let (header, payload) = strip_prefix_ignore_case(uri, "data:")?.split_once(',')?;
    let (mime, marker) = header.rsplit_once(';')?;
    if !marker.eq_ignore_ascii_case("base64") {
        return None;
    }
    let data = if payload.contains(['\r', '\n']) {
        Cow::Owned(payload.replace(['\r', '\n'], ""))
    } else {
        Cow::Borrowed(payload)
    };
    is_base64(&data).then(|| (mime.split(';').next().unwrap_or_default(), data))
}

/// Whether `uri` is an `https` URL that names a host and holds no whitespace or control character. The authority
/// carries no userinfo, any port is a non-zero `u16`, and an IPv6 host is a non-empty `[...]`.
#[must_use]
pub fn is_safe_https_url(uri: &str) -> bool {
    let Some(rest) = strip_prefix_ignore_case(uri, "https://") else {
        return false;
    };
    if uri.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') {
        return false;
    }
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let Some((host, after)) = bracketed.split_once(']') else {
            return false;
        };
        match after.strip_prefix(':') {
            None if !after.is_empty() => return false,
            port => (host, port),
        }
    } else {
        match authority.split_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (authority, None),
        }
    };
    !host.is_empty() && port.is_none_or(is_port)
}

/// At least one data character of the standard alphabet, then at most two `=` that fill the last group of four;
/// unpadded data may stop short of a group, though never by one character alone.
fn is_base64(data: &str) -> bool {
    let body = data.trim_end_matches('=');
    let padding = data.len() - body.len();
    let whole = if padding == 0 {
        data.len() % 4 != 1
    } else {
        padding <= 2 && data.len().is_multiple_of(4)
    };
    whole
        && !body.is_empty()
        && body
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/'))
}

fn is_port(port: &str) -> bool {
    port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok_and(|port| port > 0)
}

fn strip_prefix_ignore_case<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let (head, rest) = text.split_at_checked(prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then_some(rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_type_is_a_bare_token() {
        for good in [
            "image/png",
            "IMAGE/JPEG",
            "image/svg+xml",
            "image/vnd.ms-photo",
        ] {
            assert!(is_image_media_type(good), "{good:?}");
        }
        for bad in [
            "",
            "image",
            "image/",
            "imagepng",
            "text/plain",
            "image/png;x=1",
            "image/p ng",
            "image/png,evil",
            "image/png\n",
            "image/a/b",
            " image/png",
            "image/*",
        ] {
            assert!(!is_image_media_type(bad), "{bad:?}");
        }
    }

    #[test]
    fn a_data_uri_reads_as_its_type_and_payload() {
        assert_eq!(
            base64_data_uri("data:image/png;base64,Zm9v"),
            Some(("image/png", Cow::Borrowed("Zm9v")))
        );
        assert_eq!(
            base64_data_uri("DATA:Image/JPEG;name=a;BASE64,Zm9v\r\nZg=="),
            Some(("Image/JPEG", Cow::Borrowed("Zm9vZg==")))
        );
        assert_eq!(
            base64_data_uri("data:;base64,Zm8"),
            Some(("", Cow::Borrowed("Zm8")))
        );
        for bad in [
            "data:image/png,Zm9v",
            "data:image/png;base64",
            "data:image/png;base64,",
            "data:image/png;base64,====",
            "data:image/png;base64,Zm9vZ",
            "data:image/png;base64,Zg=",
            "data:image/png;base64,Z===",
            "data:image/png;base64,Zm=v",
            "data:image/png;base64,Zm 9v",
            "data:image/png;base64,<svg>",
            "https://example.com/a.png",
            "dat\u{e9}",
        ] {
            assert_eq!(base64_data_uri(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn only_an_https_url_with_a_plain_host_is_safe() {
        for good in [
            "https://example.com",
            "HTTPS://example.com:8443/a.png?q=a@b#c",
            "https://[::1]",
            "https://[::1]:443/a",
        ] {
            assert!(is_safe_https_url(good), "{good:?}");
        }
        for bad in [
            "",
            "http://example.com",
            "file:///etc/passwd",
            "https://",
            "https:///a.png",
            "https://?q",
            "https://:443/a",
            "https://user@[::1]/a",
            "https://example.com:/a",
            "https://example.com:0/a",
            "https://example.com:65536/a",
            "https://example.com:+1/a",
            "https://example.com:80:90/a",
            "https://[]/a",
            "https://[::1/a",
            "https://[::1]x/a",
            "https://[::1]:/a",
            "https://example.com/a b",
            "https://example.com/a\u{a0}b",
            "https://example.com/\u{7f}",
        ] {
            assert!(!is_safe_https_url(bad), "{bad:?}");
        }
    }
}
