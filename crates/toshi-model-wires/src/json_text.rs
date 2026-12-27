//! JSON text: a JSON value written with no whitespace between its tokens, its keys in the
//! order they were given, and each number and string as ECMAScript's `JSON.stringify` writes it.
//!
//! A wire writes a call's arguments in this form, once, from what the model streamed.
//! `serde_json`'s `Value` can't do it: its map sorts the keys, and it writes `50.0` as it read it.
//! So `write` reads the text itself and writes what `JSON.stringify(JSON.parse(text))` gives, with
//! one difference: a key that reads as an array index stays where it was written.

use std::collections::HashMap;
use std::ops::Range;

/// How many arrays and objects may nest: as many as `serde_json` reads, so a reader of the text can
/// parse whatever this writes, and a model's text can't use up the stack.
const MAX_DEPTH: usize = 127;

/// `text` as JSON text, or `None` when it isn't one JSON value.
pub(crate) fn write(text: &str) -> Option<String> {
    let mut reader = Reader { text, at: 0 };
    let mut out = String::with_capacity(text.len());
    reader.space();
    reader.value(&mut out, 0)?;
    reader.space();
    (reader.at == text.len()).then_some(out)
}

/// One step into a JSON text: an object member's key or an array element's index.
pub(crate) enum Path<'a> {
    Key(&'a str),
    Index(usize),
}

/// The raw text of the value at `path` inside `text`: its keys in the order written and its
/// numbers as written, or `None` when `text` isn't one JSON value or holds nothing at `path`.
pub(crate) fn raw<'a>(text: &'a str, path: &[Path<'_>]) -> Option<&'a str> {
    span(text, path).map(|span| &text[span])
}

/// Where in `text` the value [`raw`] answers stands.
pub(crate) fn span(text: &str, path: &[Path<'_>]) -> Option<Range<usize>> {
    write(text)?;
    let mut at = space(text, 0);
    for step in path {
        at = space(text, at);
        match step {
            Path::Key(key) => {
                if text.as_bytes().get(at) != Some(&b'{') {
                    return None;
                }
                at += 1;
                let mut found = None;
                loop {
                    at = space(text, at);
                    if text.as_bytes().get(at) == Some(&b'}') {
                        break;
                    }
                    let (name, after) = member_key(text, at)?;
                    at = space(text, after);
                    if text.as_bytes().get(at) != Some(&b':') {
                        return None;
                    }
                    at = space(text, at + 1);
                    let end = skip(text, at, 0)?;
                    // A key written twice takes its last value, as `write` keeps it.
                    if name == *key {
                        found = Some(at);
                    }
                    at = space(text, end);
                    match text.as_bytes().get(at) {
                        Some(b',') => at += 1,
                        Some(b'}') => break,
                        _ => return None,
                    }
                }
                at = found?;
            }
            Path::Index(index) => {
                if text.as_bytes().get(at) != Some(&b'[') {
                    return None;
                }
                at = space(text, at + 1);
                let mut found = None;
                for step in 0..=*index {
                    at = space(text, at);
                    let end = skip(text, at, 0)?;
                    if step == *index {
                        found = Some(at);
                        break;
                    }
                    at = space(text, end);
                    if text.as_bytes().get(at) != Some(&b',') {
                        return None;
                    }
                    at += 1;
                }
                at = found?;
            }
        }
    }
    let end = skip(text, at, 0)?;
    Some(at..end)
}

/// The offset of the first byte that isn't JSON whitespace.
fn space(text: &str, mut at: usize) -> usize {
    while matches!(text.as_bytes().get(at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
        at += 1;
    }
    at
}

/// The end of the string starting at `at`, and its decoded key, for an object member.
fn member_key(text: &str, at: usize) -> Option<(String, usize)> {
    let end = string_end(text, at)?;
    let key = serde_json::from_str(&text[at..end]).ok()?;
    Some((key, end))
}

/// The end of the JSON value starting at `at`, nested no deeper than `write` reads.
fn skip(text: &str, at: usize, depth: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    match bytes.get(at)? {
        b'{' => {
            if depth == MAX_DEPTH {
                return None;
            }
            let mut at = space(text, at + 1);
            if bytes.get(at) == Some(&b'}') {
                return Some(at + 1);
            }
            loop {
                let (_, after) = member_key(text, at)?;
                at = space(text, after);
                if bytes.get(at) != Some(&b':') {
                    return None;
                }
                at = space(text, at + 1);
                at = space(text, skip(text, at, depth + 1)?);
                match bytes.get(at) {
                    Some(b',') => at = space(text, at + 1),
                    Some(b'}') => return Some(at + 1),
                    _ => return None,
                }
            }
        }
        b'[' => {
            if depth == MAX_DEPTH {
                return None;
            }
            let mut at = space(text, at + 1);
            if bytes.get(at) == Some(&b']') {
                return Some(at + 1);
            }
            loop {
                at = space(text, skip(text, at, depth + 1)?);
                match bytes.get(at) {
                    Some(b',') => at = space(text, at + 1),
                    Some(b']') => return Some(at + 1),
                    _ => return None,
                }
            }
        }
        b'"' => string_end(text, at),
        b'-' | b'0'..=b'9' => {
            let mut at = at;
            while matches!(
                bytes.get(at),
                Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
            ) {
                at += 1;
            }
            Some(at)
        }
        _ => ["true", "false", "null"]
            .into_iter()
            .find(|word| text[at..].starts_with(word))
            .map(|word| at + word.len()),
    }
}

/// The end of the string starting at `at`: just past its closing quote.
fn string_end(text: &str, at: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.get(at) != Some(&b'"') {
        return None;
    }
    let mut at = at + 1;
    while let Some(byte) = bytes.get(at) {
        match byte {
            b'\\' => at += 2,
            b'"' => return Some(at + 1),
            _ => at += 1,
        }
    }
    None
}

/// `at` is a byte offset into `text`, always on a character's first byte.
struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn eat(&mut self, byte: u8) -> Option<()> {
        (self.peek()? == byte).then(|| self.at += 1)
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn value(&mut self, out: &mut String, depth: usize) -> Option<()> {
        match self.peek()? {
            b'{' => self.object(out, depth),
            b'[' => self.array(out, depth),
            b'"' => self.string(out),
            b'-' | b'0'..=b'9' => self.number(out),
            _ => {
                let rest = &self.text.as_bytes()[self.at..];
                let word = ["true", "false", "null"]
                    .into_iter()
                    .find(|word| rest.starts_with(word.as_bytes()))?;
                self.at += word.len();
                out.push_str(word);
                Some(())
            }
        }
    }

    /// A key written twice keeps its first place and its last value, as `JSON.parse` reads it, so
    /// every reader of the text finds the same value under it.
    fn object(&mut self, out: &mut String, depth: usize) -> Option<()> {
        if depth == MAX_DEPTH {
            return None;
        }
        self.at += 1;
        let mut members: Vec<(String, String)> = Vec::new();
        let mut places: HashMap<String, usize> = HashMap::new();
        self.space();
        if self.eat(b'}').is_none() {
            loop {
                let (mut key, mut value) = (String::new(), String::new());
                self.space();
                self.string(&mut key)?;
                self.space();
                self.eat(b':')?;
                self.space();
                self.value(&mut value, depth + 1)?;
                self.space();
                match places.get(&key) {
                    Some(&place) => members[place].1 = value,
                    None => {
                        places.insert(key.clone(), members.len());
                        members.push((key, value));
                    }
                }
                if self.eat(b',').is_none() {
                    self.eat(b'}')?;
                    break;
                }
            }
        }
        out.push('{');
        for (place, (key, value)) in members.iter().enumerate() {
            if place > 0 {
                out.push(',');
            }
            out.push_str(key);
            out.push(':');
            out.push_str(value);
        }
        out.push('}');
        Some(())
    }

    fn array(&mut self, out: &mut String, depth: usize) -> Option<()> {
        if depth == MAX_DEPTH {
            return None;
        }
        self.at += 1;
        out.push('[');
        self.space();
        if self.eat(b']').is_none() {
            loop {
                self.space();
                self.value(out, depth + 1)?;
                self.space();
                if self.eat(b',').is_none() {
                    self.eat(b']')?;
                    break;
                }
                out.push(',');
            }
        }
        out.push(']');
        Some(())
    }

    /// A string as `JSON.stringify` writes it: only `"`, `\` and a control character are escaped,
    /// and half a surrogate pair stays the escape it was.
    fn string(&mut self, out: &mut String) -> Option<()> {
        self.eat(b'"')?;
        out.push('"');
        loop {
            let c = self.text[self.at..].chars().next()?;
            self.at += c.len_utf8();
            match c {
                '"' => break,
                '\\' => self.escape(out)?,
                c if c < ' ' => return None,
                c => out.push(c),
            }
        }
        out.push('"');
        Some(())
    }

    fn escape(&mut self, out: &mut String) -> Option<()> {
        let c = match self.peek()? {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                self.at += 1;
                let unit = self.hex4()?;
                let start = self.at;
                let low = match (unit, self.eat(b'\\').and_then(|()| self.eat(b'u'))) {
                    (0xd800..=0xdbff, Some(())) => {
                        self.hex4().filter(|low| (0xdc00..=0xdfff).contains(low))
                    }
                    _ => None,
                };
                let code = match low {
                    Some(low) => 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00),
                    None => {
                        self.at = start;
                        unit
                    }
                };
                match char::from_u32(code) {
                    Some(c) => quote(c, out),
                    None => out.push_str(&format!("\\u{unit:04x}")),
                }
                return Some(());
            }
            _ => return None,
        };
        self.at += 1;
        quote(c, out);
        Some(())
    }

    fn hex4(&mut self) -> Option<u32> {
        let digits = self.text.as_bytes().get(self.at..self.at + 4)?;
        if !digits.iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        self.at += 4;
        u32::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
    }

    fn number(&mut self, out: &mut String) -> Option<()> {
        let start = self.at;
        let _ = self.eat(b'-');
        if self.eat(b'0').is_none() {
            self.digits()?;
        }
        if self.eat(b'.').is_some() {
            self.digits()?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            self.digits()?;
        }
        number(self.text[start..self.at].parse().ok()?, out);
        Some(())
    }

    fn digits(&mut self) -> Option<()> {
        let start = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        (self.at > start).then_some(())
    }
}

fn quote(c: char, out: &mut String) {
    match c {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\u{8}' => out.push_str("\\b"),
        '\u{c}' => out.push_str("\\f"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        c if c < ' ' => out.push_str(&format!("\\u{:04x}", u32::from(c))),
        c => out.push(c),
    }
}

/// A number as ECMAScript's `Number::toString` writes it (ECMA-262, 6.1.6.1.20), which is what
/// `JSON.stringify` writes: `50.0` and `5e1` are both `50`. One too large for a double is `null`:
/// `JSON.parse` reads it as an infinity, and `JSON.stringify` writes that as `null`.
fn number(value: f64, out: &mut String) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    if value == 0.0 {
        out.push('0');
        return;
    }
    if value < 0.0 {
        out.push('-');
    }
    // The fewest digits that read back as the same double, and the power of ten of the first one.
    let shortest = format!("{:e}", value.abs());
    let (digits, exponent) = shortest.split_once('e').unwrap_or((&shortest, "0"));
    let digits = digits.replace('.', "");
    let (count, point) = (
        digits.len() as i32,
        exponent.parse::<i32>().unwrap_or(0) + 1,
    );
    if (count..=21).contains(&point) {
        out.push_str(&digits);
        out.push_str(&"0".repeat((point - count) as usize));
    } else if (1..=21).contains(&point) {
        let (whole, fraction) = digits.split_at(point as usize);
        out.push_str(whole);
        out.push('.');
        out.push_str(fraction);
    } else if (-5..=0).contains(&point) {
        out.push_str("0.");
        out.push_str(&"0".repeat(-point as usize));
        out.push_str(&digits);
    } else {
        let (first, rest) = digits.split_at(1);
        out.push_str(first);
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        out.push('e');
        out.push(if point > 0 { '+' } else { '-' });
        out.push_str(&(point - 1).abs().to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::write;

    /// Each written text is what `JSON.stringify(JSON.parse(text))` gives under node v24.22.1,
    /// but for the last row, where a key that reads as an array index stays in its place.
    #[test]
    fn a_text_is_written_as_json_stringify_writes_its_parse() {
        let cases = [
            (
                " { \"b\" : 1 ,\n\t\"a\" : [ true , false , null , { } , [ ] ] }\r\n",
                "{\"b\":1,\"a\":[true,false,null,{},[]]}",
            ),
            (
                "[50.0, 5e1, 1e3, -0, -0.0, 0.5, 1E-7, 0.000001, 1e21, 1e20, 123456789012345680000, 9007199254740993, -1.5e-10, 1e999, 5e-324]",
                "[50,50,1000,0,0,0.5,1e-7,0.000001,1e+21,100000000000000000000,123456789012345680000,9007199254740992,-1.5e-10,null,5e-324]",
            ),
            (
                "[\"\\u00e9\\/\\u0041\\\"\\\\\\n\\b\\u0001\\u007f\\u2028\", \"\\ud83d\\ude00\\ud800\\udc00x\", \"\\ud800\", \"\\udc00\\ud800\\u0041\"]",
                "[\"é/A\\\"\\\\\\n\\b\\u0001\u{7f}\u{2028}\",\"😀\u{10000}x\",\"\\ud800\",\"\\udc00\\ud800A\"]",
            ),
            (
                "{\"a\": 1, \"b\": {\"c\": 1, \"c\": 2}, \"a\": 3}",
                "{\"a\":3,\"b\":{\"c\":2}}",
            ),
            ("\"ls\"", "\"ls\""),
            (
                "{\"b\": 1, \"10\": 2, \"9\": 3}",
                "{\"b\":1,\"10\":2,\"9\":3}",
            ),
        ];
        for (text, written) in cases {
            assert_eq!(write(text).as_deref(), Some(written), "{text}");
        }
    }

    #[test]
    fn a_text_that_is_not_one_json_value_is_refused() {
        let refused = [
            "",
            " ",
            "{",
            "{\"a\":1,}",
            "[1,]",
            "{\"a\" 1}",
            "{a:1}",
            "{'a':1}",
            "{\"a\":1} x",
            "01",
            "1.",
            ".5",
            "+1",
            "1e",
            "-",
            "nul",
            "True",
            "\"a",
            "\"\t\"",
            "\"\\x\"",
            "\"\\u12g4\"",
            "\"\\u12\"",
            "[1 2]",
            "{\"a\":1}{}",
        ];
        for text in refused {
            assert_eq!(write(text), None, "{text}");
        }
    }

    #[test]
    fn nesting_is_read_as_deep_as_serde_json_reads_it() {
        let nested = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
        let deepest = write(&nested(127)).expect("127 arrays");
        assert!(serde_json::from_str::<serde_json::Value>(&deepest).is_ok());
        assert_eq!(write(&nested(128)), None);
        assert!(serde_json::from_str::<serde_json::Value>(&nested(128)).is_err());
    }

    #[test]
    fn a_value_is_returned_as_it_was_written() {
        use super::{Path, raw};
        let text = " {\"z\": 1, \"a\": {\"b\": [10, {\"c\": 50.0}]}, \"s\": \"x\\\"y\" } ";
        assert_eq!(raw(text, &[Path::Key("z")]), Some("1"));
        assert_eq!(
            raw(
                text,
                &[
                    Path::Key("a"),
                    Path::Key("b"),
                    Path::Index(1),
                    Path::Key("c")
                ]
            ),
            Some("50.0")
        );
        assert_eq!(raw(text, &[Path::Key("s")]), Some("\"x\\\"y\""));
        assert_eq!(
            raw(text, &[Path::Key("a"), Path::Key("b"), Path::Index(0)]),
            Some("10")
        );
    }

    #[test]
    fn a_value_at_no_path_or_through_a_wrong_kind_is_refused() {
        use super::{Path, raw};
        let text = "{\"a\": [1, 2]}";
        assert_eq!(raw(text, &[Path::Key("b")]), None);
        assert_eq!(raw(text, &[Path::Key("a"), Path::Key("0")]), None);
        assert_eq!(raw(text, &[Path::Index(0)]), None);
        assert_eq!(raw(text, &[Path::Key("a"), Path::Index(2)]), None);
        assert_eq!(raw("{\"a\": ", &[Path::Key("a")]), None);
    }

    #[test]
    fn a_key_written_twice_reads_its_last_value() {
        use super::{Path, raw};
        let text = "{\"a\": 1, \"b\": 2, \"a\": 50.0}";
        assert_eq!(raw(text, &[Path::Key("a")]), Some("50.0"));
    }

    #[test]
    fn nesting_past_the_cap_is_refused_by_the_path() {
        use super::{Path, raw};
        let text = format!("{{\"a\":{}}}", "[".repeat(128) + &"]".repeat(128));
        assert_eq!(raw(&text, &[Path::Key("a")]), None);
    }
}
