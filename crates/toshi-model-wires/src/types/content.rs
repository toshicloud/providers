//! A conversation's content: the parts steps hold, reasoning, sources and citations.

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use super::{Timestamp, json};

/// What a [`Part`] holds.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum PartContent {
    /// Text.
    Text(String),
    /// An image's bytes.
    Image(Image),
    /// A file's absolute path.
    FileRef(String),
    /// A unified diff.
    Diff(String),
    /// A JSON object.
    Data(Map<String, Value>),
    /// Content held elsewhere, by its digest or its uri: an image, a document or another file.
    Blob(BlobRef),
    /// The model's reasoning, with what its provider needs to go on from it.
    Reasoning(Reasoning),
    /// What a prompt's @-mention names.
    Mention(Mention),
}

/// One piece of a step's content.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Part {
    /// What the part holds; `None` holds nothing, and no wire sends it.
    #[serde(flatten)]
    pub content: Option<PartContent>,
    /// Where the content came from. Text from a source marked [`untrusted`](Source::untrusted) reaches the model inside
    /// a fence it can't close.
    #[serde(skip_serializing_if = "json::is_default")]
    pub source: Option<Source>,
    /// The spans of the text that sources back.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub citations: Vec<Citation>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct PartJson {
    text: Option<String>,
    image: Option<Image>,
    #[serde(alias = "file_ref")]
    file_ref: Option<String>,
    diff: Option<String>,
    data: Option<Map<String, Value>>,
    blob: Option<BlobRef>,
    reasoning: Option<Reasoning>,
    mention: Option<Mention>,
    source: Option<Source>,
    #[serde(deserialize_with = "json::nullable")]
    citations: Vec<Citation>,
}

impl<'de> Deserialize<'de> for Part {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let json = PartJson::deserialize(deserializer)?;
        let content = json::one_of(
            "content",
            [
                json.text.map(PartContent::Text),
                json.image.map(PartContent::Image),
                json.file_ref.map(PartContent::FileRef),
                json.diff.map(PartContent::Diff),
                json.data.map(PartContent::Data),
                json.blob.map(PartContent::Blob),
                json.reasoning.map(PartContent::Reasoning),
                json.mention.map(PartContent::Mention),
            ],
        )?;
        Ok(Self {
            content,
            source: json.source,
            citations: json.citations,
        })
    }
}

/// An image's bytes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Image {
    /// Its media type, such as `image/png`.
    #[serde(
        alias = "media_type",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub media_type: String,
    /// Its bytes.
    #[serde(with = "json::bytes", skip_serializing_if = "json::is_default")]
    pub data: Vec<u8>,
}

/// Content held elsewhere: what it is and where to find it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct BlobRef {
    /// The content's digest, `sha256:<hex>`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub digest: String,
    /// Its media type.
    #[serde(
        alias = "media_type",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub media_type: String,
    /// Its size in bytes.
    #[serde(with = "json::int64", skip_serializing_if = "json::is_default")]
    pub size: i64,
    /// Its file name.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub name: String,
    /// Where it can be fetched: an `https` URL, or a `data:` URI that holds it.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub uri: String,
    /// The text a model reads by default in its place.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub preview: String,
    /// The digest of the original, when this is a converted copy.
    #[serde(
        alias = "derived_from",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub derived_from: String,
    /// What it shows, in words.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub description: String,
    /// A short-lived upload receipt.
    #[serde(
        alias = "upload_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub upload_id: String,
}

/// What a prompt's @-mention names.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Mention {
    /// The kind of thing named, such as `file`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: String,
    /// What it names.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub r#ref: String,
    /// What the person saw, such as `@README.md`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub label: String,
}

/// A model's reasoning. A decoder tags it with the realm it came from, and an encoder replays it only to that realm.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Reasoning {
    /// The reasoning's text, when the provider shows it.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub text: String,
    /// The provider's summary, when it gives one.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub summary: String,
    /// What the provider needs back to go on from it: a signature, redacted thinking or encrypted reasoning. Only the wire
    /// that made it reads it, and it goes back byte for byte.
    #[serde(with = "json::bytes", skip_serializing_if = "json::is_default")]
    pub opaque: Vec<u8>,
    /// The wire id and the endpoint's origin, such as `anthropic-messages@https://api.anthropic.com`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub realm: String,
}

/// Where content came from.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Source {
    /// Its id, which citations name.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub id: String,
    /// Its address: a URL, a path or a bare name.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub uri: String,
    /// Its title.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub title: String,
    /// The place within it: a page, a line range.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub location: String,
    /// When it was read.
    #[serde(alias = "retrieved_at", skip_serializing_if = "json::is_default")]
    pub retrieved_at: Option<Timestamp>,
    /// Whether its text is another party's, to be fenced off from instructions.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub untrusted: bool,
}

/// A span of text that a source backs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Citation {
    /// The [`Source::id`] it cites.
    #[serde(
        alias = "source_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub source_id: String,
    /// The first character of the span.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub start: i32,
    /// The character after the span's last.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub end: i32,
    /// The source's text it relies on, when the provider gives it.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub quoted: String,
    /// Whether it was read from markers in the text rather than given by the provider.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub inferred: bool,
}
