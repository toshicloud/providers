//! What an encoder reads: the wire-neutral [`ModelRequest`] and what it holds.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use super::{
    BlobRef, CacheClass, Delivery, Effect, Exposure, Part, StepKind, TaskState, Timestamp, json,
};

/// One model request, before any provider's shape. An encoder writes it as its provider's HTTP request.
///
/// The settings are the providers' own knobs under wire-neutral names, such as `max_tokens`, `reasoning_effort` or
/// `web_search`; a wire reads the ones its provider has and ignores the rest.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelRequest {
    /// The model, as `<provider>/<model>[#variant]`.
    #[serde(
        alias = "model_ref",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub model_ref: String,
    /// The system prompt's blocks, sent in their [`order`](Block::order).
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub blocks: Vec<Block>,
    /// The conversation so far.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub steps: Vec<Step>,
    /// The tools the model may call.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub tools: Vec<ToolDef>,
    /// The request's settings.
    #[serde(skip_serializing_if = "json::is_default")]
    pub settings: Option<Map<String, Value>>,
    /// The model kind: empty for chat, else a kind whose input is in [`input`](Self::input), such as `embedding`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: String,
    /// Whether the host reports each send of the request. No wire reads it.
    #[serde(
        alias = "report_attempts",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub report_attempts: bool,
    /// The input of a kind other than chat.
    #[serde(flatten)]
    pub input: Option<ModelInput>,
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct ModelRequestJson {
    embed: Option<EmbedInput>,
    rerank: Option<RerankInput>,
    custom: Option<Map<String, Value>>,
    #[serde(alias = "model_ref", deserialize_with = "json::nullable")]
    model_ref: String,
    #[serde(deserialize_with = "json::nullable")]
    blocks: Vec<Block>,
    #[serde(deserialize_with = "json::nullable")]
    steps: Vec<Step>,
    #[serde(deserialize_with = "json::nullable")]
    tools: Vec<ToolDef>,
    settings: Option<Map<String, Value>>,
    #[serde(deserialize_with = "json::nullable")]
    kind: String,
    #[serde(alias = "report_attempts", deserialize_with = "json::nullable")]
    report_attempts: bool,
}

impl<'de> Deserialize<'de> for ModelRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let json = ModelRequestJson::deserialize(deserializer)?;
        let input = json::one_of(
            "input",
            [
                json.embed.map(ModelInput::Embed),
                json.rerank.map(ModelInput::Rerank),
                json.custom.map(ModelInput::Custom),
            ],
        )?;
        Ok(Self {
            input,
            model_ref: json.model_ref,
            blocks: json.blocks,
            steps: json.steps,
            tools: json.tools,
            settings: json.settings,
            kind: json.kind,
            report_attempts: json.report_attempts,
        })
    }
}

/// The input of a request that isn't a chat.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ModelInput {
    /// Texts to embed, for the kind `embedding`.
    Embed(EmbedInput),
    /// Documents to rank.
    Rerank(RerankInput),
    /// The input of a kind of the host's own.
    Custom(Map<String, Value>),
}

/// Texts to embed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct EmbedInput {
    /// The texts, one vector each.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub texts: Vec<String>,
    /// What the texts are: `query` or `document`.
    #[serde(
        alias = "input_type",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub input_type: String,
    /// The size of the vectors asked for; 0 for the model's own.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub dimensions: i32,
}

/// Documents to rank against a query.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RerankInput {
    /// The query.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub query: String,
    /// The documents.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub documents: Vec<String>,
    /// How many of the best to return; 0 for all.
    #[serde(
        alias = "top_n",
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub top_n: i32,
}

/// One block of the system prompt.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Block {
    /// Its id. The blocks `toshi.rules` (and `toshi.rules#…`) and `toshi.context.session_notes` go in user messages after
    /// the system prompt, which stays the same across projects and sessions.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub id: String,
    /// Its place among the blocks.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub order: u32,
    /// The most tokens it may take.
    #[serde(alias = "budget_tokens", skip_serializing_if = "json::is_default")]
    pub budget_tokens: Option<u32>,
    /// Whether it belongs to the cached prefix.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub cache: CacheClass,
    /// Its text.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub content: String,
    /// What changed in it, when its content changed mid-session.
    #[serde(
        alias = "change_summary",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub change_summary: String,
    /// Whether a change to it is worth a cache miss now.
    #[serde(
        alias = "break_cache",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub break_cache: bool,
    /// The version of its text.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub version: String,
}

/// One entry of the conversation. A wire sends the kinds a model reads and leaves the rest out.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Step {
    /// Its id.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub id: String,
    /// The step it follows.
    #[serde(
        alias = "parent_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub parent_id: String,
    /// What it is.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: StepKind,
    /// The host's own kind, for [`StepKind::Custom`].
    #[serde(
        alias = "custom_kind",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub custom_kind: String,
    /// Who wrote it.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub author: String,
    /// Its content.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub parts: Vec<Part>,
    /// The tool calls the model made, for [`StepKind::Agent`].
    #[serde(
        alias = "tool_calls",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub tool_calls: Vec<ToolCall>,
    /// Who sees it.
    #[serde(skip_serializing_if = "json::is_default")]
    pub visibility: Option<Visibility>,
    /// The step it revises.
    #[serde(
        alias = "revision_of",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub revision_of: String,
    /// Its place in the session.
    #[serde(with = "json::int64", skip_serializing_if = "json::is_default")]
    pub sequence: i64,
    /// When it was made.
    #[serde(alias = "created_at", skip_serializing_if = "json::is_default")]
    pub created_at: Option<Timestamp>,
    /// Who it is meant for.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub audience: Vec<String>,
    /// The account that generated it.
    #[serde(
        alias = "account_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub account_id: String,
    /// The turn it belongs to.
    #[serde(
        alias = "turn_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub turn_id: String,
    /// The task whose work made it.
    #[serde(
        alias = "task_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub task_id: String,
    /// The branch it is on.
    #[serde(
        alias = "branch_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub branch_id: String,
    /// The versions its writes replaced.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub versions: Vec<ResourceVersion>,
    /// State kept with it, by owner. The entry `replay` tells the encoders how to replay it: `stop_reason`, `prefix_epoch`
    /// and `compacted`.
    #[serde(
        alias = "plugin_state",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub plugin_state: BTreeMap<String, Map<String, Value>>,
    /// What it did that can't be undone.
    #[serde(
        alias = "external_effects",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub external_effects: Vec<String>,
    /// How many times its request or call ran.
    #[serde(
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub attempts: u32,
    /// Why each retry was made.
    #[serde(
        alias = "retry_reasons",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub retry_reasons: Vec<String>,
    /// The recorded request it answered.
    #[serde(
        alias = "request_blob",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub request_blob: String,
    /// The delivery it stands for.
    #[serde(
        alias = "delivery_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub delivery_id: String,
    /// What answered in place of a model.
    #[serde(
        alias = "answered_by",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub answered_by: String,
    /// The [`ToolCall::id`] it answers, for [`StepKind::Tool`].
    #[serde(
        alias = "tool_call_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub tool_call_id: String,
    /// How the call ended, for [`StepKind::Tool`].
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub status: TaskState,
    /// Outputs of nested calls held elsewhere.
    #[serde(
        alias = "nested_output_blobs",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub nested_output_blobs: Vec<BlobRef>,
    /// The call's whole output, when it is held elsewhere.
    #[serde(alias = "output_blob", skip_serializing_if = "json::is_default")]
    pub output_blob: Option<BlobRef>,
    /// The latest revision of it.
    #[serde(
        alias = "journal_revision",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub journal_revision: u64,
    /// What it was imported from.
    #[serde(
        alias = "imported_from",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub imported_from: String,
}

/// Who sees a step.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Visibility {
    /// The model.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub model: bool,
    /// The person.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub ui: bool,
    /// The journal.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub journal: bool,
}

/// A version of a resource that a write replaced.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ResourceVersion {
    /// The kind of resource.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: String,
    /// The resource.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub resource: String,
    /// The version.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub version: String,
    /// What restores it.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub scope: String,
    /// The paths or keys it covers.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub keys: Vec<String>,
}

/// A tool call the model made.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolCall {
    /// Its id, the same in the call and in its result.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub id: String,
    /// The tool's name.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub name: String,
    /// Its arguments as JSON text, the keys in the order the model wrote them. They go back to the provider as they stand.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub arguments: String,
    /// The call it was made from.
    #[serde(
        alias = "parent_tool_call_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub parent_tool_call_id: String,
    /// What the provider needs back with the call, such as Gemini's thought signature.
    #[serde(with = "json::bytes", skip_serializing_if = "json::is_default")]
    pub opaque: Vec<u8>,
    /// The realm `opaque` belongs to, as [`Reasoning::realm`](super::Reasoning::realm).
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub realm: String,
    /// Where the tool came from.
    #[serde(skip_serializing_if = "json::is_default")]
    pub origin: Option<Provenance>,
}

/// Where a tool came from.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Provenance {
    /// What contributed it.
    #[serde(
        alias = "plugin_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub plugin_id: String,
    /// The source within that, such as a server's id.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub source: String,
}

/// A tool the model may call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolDef {
    /// Its name.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub name: String,
    /// What it does, for the model to read.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub description: String,
    /// The JSON Schema of its arguments, as text. It is sent as it stands, its keys in their declared order.
    #[serde(
        alias = "input_schema",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub input_schema: String,
    /// The JSON Schema of its result, as text; empty when it declares none.
    #[serde(
        alias = "output_schema",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub output_schema: String,
    /// What it may do.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub effects: Vec<Effect>,
    /// How it reaches the model.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub exposure: Exposure,
    /// The toolsets that list it.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub toolsets: Vec<String>,
    /// What contributed it.
    #[serde(
        alias = "plugin_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub plugin_id: String,
    /// Prompt text sent after its description.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub guidance: String,
    /// Whether a failed call can be made again.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub idempotent: bool,
    /// What it needs of the machine it runs on.
    #[serde(
        alias = "requires_backend",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub requires_backend: Vec<String>,
    /// Its name for people.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub title: String,
    /// The command it runs.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub command: Vec<String>,
    /// The kinds of result it gives.
    #[serde(
        alias = "result_kinds",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub result_kinds: Vec<String>,
    /// The interfaces it needs.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub requires: Vec<String>,
    /// Whether each call is confirmed first.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub confirm: bool,
    /// Whether a call can move to the background.
    #[serde(skip_serializing_if = "json::is_default")]
    pub background: Option<ToolBackground>,
    /// Whether a running call takes input.
    #[serde(
        alias = "accepts_input",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub accepts_input: bool,
    /// Whether a call can resume after a crash.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub resumable: bool,
    /// Whether no toolset lists it.
    #[serde(
        alias = "no_toolset",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub no_toolset: bool,
    /// The source within `plugin_id`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub source: String,
    /// What a client shows a call as.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: String,
    /// How it may be called.
    #[serde(
        alias = "call_via",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub call_via: String,
}

/// Whether a tool's call can move to the background.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolBackground {
    /// `never` or `allowed`; empty is `never`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub mode: String,
    /// How its end is told.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub notify: Delivery,
}
