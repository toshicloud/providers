//! The neutral types the wires read and write: a [`ModelRequest`] in, an [`HttpRequest`] out; stream bytes in,
//! [`ModelEvent`]s out; a failed [`HttpResponse`] in, a [`ModelFailure`] out.
//!
//! Each is plain data with public fields and a default, so `..Default::default()` fills what a caller leaves out. As
//! JSON they follow the canonical proto3 mapping: camelCase names (snake_case is read too), enum values by their
//! full names, 64-bit integers as strings, bytes as base64, and defaults left out.
//!
//! ```
//! use toshi_model_wires::types::{ModelRequest, PartContent, StepKind};
//!
//! let request: ModelRequest = serde_json::from_value(serde_json::json!({
//!     "modelRef": "openai/gpt-5.4",
//!     "steps": [{"kind": "STEP_KIND_USER", "parts": [{"text": "hello"}]}],
//! }))?;
//! assert_eq!(request.steps[0].kind, StepKind::User);
//! assert_eq!(request.steps[0].parts[0].content, Some(PartContent::Text("hello".into())));
//! # Ok::<(), serde_json::Error>(())
//! ```

mod content;
mod enums;
mod event;
mod failure;
mod http;
mod json;
mod request;
mod timestamp;

pub use content::{BlobRef, Citation, Image, Mention, Part, PartContent, Reasoning, Source};
pub use enums::{
    CacheClass, Delivery, Effect, ErrorKind, Exposure, StepKind, StopReason, TaskState,
};
pub use event::{
    Attribution, Done, EmbedOutput, ModelCallResponse, ModelEvent, ModelOutput, RerankOutput,
    RerankScore, ThinkingProgress, ToolCallDelta, Usage, Vector,
};
pub use failure::{ErrorDetail, ModelFailure};
pub use http::{DecodeRequest, DecodeResponse, EncodeResponse, Header, HttpRequest, HttpResponse};
pub use request::{
    Block, EmbedInput, ModelInput, ModelRequest, Provenance, RerankInput, ResourceVersion, Step,
    ToolBackground, ToolCall, ToolDef, Visibility,
};
pub use timestamp::Timestamp;
