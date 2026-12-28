//! Native Messages citations. Source offsets describe the document, not the
//! answer. The cited answer span is the whole text block, including deltas after the citation.

use super::Value;
use crate::types;

const MAX_CITATIONS: usize = 64;

/// A native reference and the source it identifies, before ModelEvent transport.
#[derive(Debug)]
pub struct NativeCitation {
    pub citation: types::Citation,
    pub source: types::Source,
}

fn clean(value: &Value, limit: usize) -> String {
    value
        .as_str()
        .unwrap_or_default()
        .chars()
        .take(limit)
        .filter(|ch| {
            !ch.is_control() && !matches!(ch, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        })
        .collect()
}

impl NativeCitation {
    fn parse(value: &Value, start: i32) -> Option<Self> {
        // Never truncate or repair a destination into a different URL.
        let uri = match value.get("url").or_else(|| value.get("source")) {
            Some(url) => url.as_str()?,
            None => "",
        };
        if uri.len() > 2048 || uri.chars().any(char::is_control) {
            return None;
        }
        let title = clean(value.get("title").unwrap_or(&value["document_title"]), 256);
        let id = if !uri.trim().is_empty() {
            uri.to_owned()
        } else if let Some(index) = value.get("document_index") {
            format!("Document {}", index.as_u64()?.checked_add(1)?)
        } else {
            let index = value["search_result_index"].as_u64()?;
            format!("Result {}", index.checked_add(1)?)
        };
        Some(Self {
            citation: types::Citation {
                source_id: id.clone(),
                start,
                quoted: clean(&value["cited_text"], 1024),
                ..Default::default()
            },
            source: types::Source {
                id,
                uri: uri.to_owned(),
                title,
                untrusted: true,
                ..Default::default()
            },
        })
    }

    fn held(&self) -> usize {
        size_of::<Self>()
            + self.citation.source_id.len()
            + self.citation.quoted.len()
            + self.source.id.len()
            + self.source.uri.len()
            + self.source.title.len()
    }
}

/// Messages streams one text block at a time. Count characters, never retain a second answer.
#[derive(Default)]
pub(super) struct Citations {
    active: Option<(i32, i32, usize)>,
    chars: i32,
    pub(super) items: Vec<NativeCitation>,
    pub(super) bytes: usize,
}

impl Citations {
    /// Only a matching stop or message end can release the current text block.
    pub(super) fn try_start(&mut self, index: i32, block: &Value) -> bool {
        if self.active.is_some() {
            return false;
        }
        self.active = Some((index, self.chars, self.items.len()));
        if let Some(values) = block["citations"].as_array() {
            for value in values.iter().take(MAX_CITATIONS) {
                self.add(index, value);
            }
        }
        true
    }

    /// Standalone text deltas are supported, but cannot interrupt a different block.
    pub(super) fn accepts_text(&self, index: i32) -> bool {
        self.active.is_none_or(|(active, _, _)| active == index)
    }

    pub(super) fn text(&mut self, text: &str) {
        self.chars = self.chars.saturating_add(text.chars().count() as i32);
    }

    pub(super) fn add(&mut self, index: i32, value: &Value) {
        if let Some((active, start, _)) = self.active
            && index == active
            && self.items.len() < MAX_CITATIONS
            && let Some(item) = NativeCitation::parse(value, start)
        {
            self.bytes += item.held();
            self.items.push(item);
        }
    }

    pub(super) fn stop(&mut self, index: Option<i32>) {
        if let Some((active, start, first)) = self.active
            && index.is_none_or(|i| i == active)
        {
            if start == self.chars {
                for item in self.items.drain(first..) {
                    self.bytes -= item.held();
                }
            } else {
                for item in &mut self.items[first..] {
                    item.citation.end = self.chars;
                }
            }
            self.active = None;
        }
    }
}
