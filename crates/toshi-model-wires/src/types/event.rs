//! What a decoder gives: the stream's [`ModelEvent`]s, and the answer of a call that doesn't stream.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use super::{Citation, ModelFailure, Reasoning, Source, StopReason, ToolCall, json};

/// One event of a model's answer. All but the text deltas are boxed, so an event stays as small as a text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ModelEvent {
    /// More of the answer's text.
    #[serde(alias = "text_delta")]
    TextDelta(String),
    /// More of the thinking's text.
    #[serde(alias = "thinking_delta")]
    ThinkingDelta(String),
    /// A tool call, its arguments complete.
    #[serde(alias = "tool_call")]
    ToolCall(Box<ToolCall>),
    /// The tokens the request used.
    Usage(Box<Usage>),
    /// The end of the message, the stream's last event.
    Done(Box<Done>),
    /// More of a tool call's arguments; its [`ToolCall`](Self::ToolCall) follows.
    #[serde(alias = "tool_call_delta")]
    ToolCallDelta(Box<ToolCallDelta>),
    /// A limit or failure the provider reported in the stream.
    Failure(Box<ModelFailure>),
    /// A complete piece of reasoning to keep and replay, after its thinking deltas.
    Reasoning(Box<Reasoning>),
    /// How far hidden thinking has come.
    #[serde(alias = "thinking_progress")]
    ThinkingProgress(Box<ThinkingProgress>),
    /// A source the answer cites.
    Attribution(Box<Attribution>),
}

/// More of one tool call's arguments.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolCallDelta {
    /// The call's id.
    #[serde(
        alias = "tool_call_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub tool_call_id: String,
    /// The call's place in the message.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub index: i32,
    /// The tool's name, on the call's first delta.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub name: String,
    /// The fragment of the arguments' JSON text.
    #[serde(
        alias = "input_delta",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub input_delta: String,
}

/// How far hidden thinking has come.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ThinkingProgress {
    /// `start`, `update` or `end`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub phase: String,
    /// The tokens thought so far, as estimated; 0 when unknown.
    #[serde(
        alias = "estimated_tokens",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub estimated_tokens: i64,
    /// The time thought so far, in milliseconds; 0 when unknown.
    #[serde(
        alias = "thinking_ms",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub thinking_ms: i64,
}

/// A source the answer cites. The citation's span counts characters over all the text deltas so far, thinking left out.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Attribution {
    /// The span cited.
    #[serde(skip_serializing_if = "json::is_default")]
    pub citation: Option<Citation>,
    /// The source.
    #[serde(skip_serializing_if = "json::is_default")]
    pub source: Option<Source>,
}

/// The end of a message.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Done {
    /// Why it ended.
    #[serde(
        alias = "stop_reason",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub stop_reason: StopReason,
    /// The state behind the reason, when the host adds one.
    #[serde(
        alias = "stop_detail",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub stop_detail: String,
}

/// The tokens a request used.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Usage {
    /// Input tokens, cached ones and cache writes included.
    #[serde(
        alias = "prompt_tokens",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub prompt_tokens: i64,
    /// Output tokens, reasoning included.
    #[serde(
        alias = "completion_tokens",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub completion_tokens: i64,
    /// Of `prompt_tokens`, those read from the provider's cache.
    #[serde(
        alias = "cached_tokens",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub cached_tokens: i64,
    /// The model kind; empty for chat.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: String,
    /// Other counts by name, such as `cache_missed_input_tokens`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub units: BTreeMap<String, f64>,
    /// Of `prompt_tokens`, those written to the provider's cache.
    #[serde(
        alias = "cache_write_tokens",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub cache_write_tokens: i64,
    /// Of `completion_tokens`, those spent reasoning.
    #[serde(
        alias = "reasoning_tokens",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub reasoning_tokens: i64,
    /// The cost in millionths, when the host prices it.
    #[serde(
        alias = "cost_micros",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub cost_micros: i64,
}

/// The answer of a call that doesn't stream.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCallResponse {
    /// What the model gave.
    #[serde(flatten)]
    pub output: Option<ModelOutput>,
    /// The tokens it used.
    #[serde(skip_serializing_if = "json::is_default")]
    pub usage: Option<Usage>,
    /// The model that ran.
    #[serde(
        alias = "model_ref",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub model_ref: String,
    /// The account it ran on.
    #[serde(
        alias = "account_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub account_id: String,
    /// The effort asked for.
    #[serde(
        alias = "requested_effort",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub requested_effort: String,
    /// The effort sent.
    #[serde(
        alias = "effective_effort",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub effective_effort: String,
    /// Which send of the call this answers, from 1.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub attempt: u32,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct ModelCallResponseJson {
    event: Option<Box<ModelEvent>>,
    embed: Option<EmbedOutput>,
    rerank: Option<RerankOutput>,
    custom: Option<Map<String, Value>>,
    usage: Option<Usage>,
    #[serde(alias = "model_ref", deserialize_with = "json::nullable")]
    model_ref: String,
    #[serde(alias = "account_id", deserialize_with = "json::nullable")]
    account_id: String,
    #[serde(alias = "requested_effort", deserialize_with = "json::nullable")]
    requested_effort: String,
    #[serde(alias = "effective_effort", deserialize_with = "json::nullable")]
    effective_effort: String,
    #[serde(deserialize_with = "json::int")]
    attempt: u32,
}

impl<'de> Deserialize<'de> for ModelCallResponse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let json = ModelCallResponseJson::deserialize(deserializer)?;
        let output = json::one_of(
            "output",
            [
                json.event.map(ModelOutput::Event),
                json.embed.map(ModelOutput::Embed),
                json.rerank.map(ModelOutput::Rerank),
                json.custom.map(ModelOutput::Custom),
            ],
        )?;
        Ok(Self {
            output,
            usage: json.usage,
            model_ref: json.model_ref,
            account_id: json.account_id,
            requested_effort: json.requested_effort,
            effective_effort: json.effective_effort,
            attempt: json.attempt,
        })
    }
}

/// What a call that doesn't stream gives.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ModelOutput {
    /// A chat's event.
    Event(Box<ModelEvent>),
    /// Vectors.
    Embed(EmbedOutput),
    /// Scores.
    Rerank(RerankOutput),
    /// The output of a kind of the host's own.
    Custom(Map<String, Value>),
}

/// The vectors of an [`EmbedInput`](super::EmbedInput)'s texts, in their order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct EmbedOutput {
    /// One vector a text.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub vectors: Vec<Vector>,
}

/// One embedding.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Vector {
    /// Its components.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub values: Vec<f32>,
}

/// The scores of a [`RerankInput`](super::RerankInput)'s documents.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RerankOutput {
    /// The scores, best first.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub scores: Vec<RerankScore>,
}

/// One document's score.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RerankScore {
    /// The document's place in the input.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub index: i32,
    /// Its score.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub score: f64,
}
