//! What every wire's decoder hands on: its events, its failures, and a call's arguments as canonical JSON text.

use crate::common::decode_error;
use crate::json_text;
use crate::types;

/// One tool call's delta: the id that names it, its index, its name where this delta gives it, and the arguments
/// text it adds.
pub(crate) fn tool_call_delta(
    id: &str,
    index: i32,
    name: &str,
    input_delta: &str,
) -> types::ModelEvent {
    types::ModelEvent::ToolCallDelta(Box::new(types::ToolCallDelta {
        tool_call_id: id.to_string(),
        index,
        name: name.to_string(),
        input_delta: input_delta.to_string(),
    }))
}

/// A tool call once its arguments are complete.
pub(crate) fn tool_call(call: types::ToolCall) -> types::ModelEvent {
    types::ModelEvent::ToolCall(Box::new(call))
}

pub(crate) fn usage(usage: types::Usage) -> types::ModelEvent {
    types::ModelEvent::Usage(Box::new(usage))
}

/// The end of the message, with the stop reason the stream named.
pub(crate) fn done(stop_reason: types::StopReason) -> types::ModelEvent {
    types::ModelEvent::Done(Box::new(types::Done {
        stop_reason,
        ..Default::default()
    }))
}

/// A decode's answer that keeps the events before a failure beside it.
pub(crate) fn answer(
    failed: Option<&types::ModelFailure>,
    events: Vec<types::ModelEvent>,
) -> types::DecodeResponse {
    let mut response = failed.map_or_else(types::DecodeResponse::default, decode_error);
    response.events = events;
    response
}

/// The failure of a stream that ended before its end mark: a dropped stream, class retryable.
pub(crate) fn disconnected(message: &str) -> types::ModelFailure {
    types::ModelFailure {
        class: "retryable".to_string(),
        message: message.to_string(),
        kind: types::ErrorKind::Disconnected,
        ..Default::default()
    }
}

/// The failure of a stream that holds more than `max` bytes.
pub(crate) fn over_cap(max: usize) -> types::ModelFailure {
    crate::common::malformed(format!(
        "the stream holds more than {max} bytes, the most one stream may"
    ))
}

/// Why a call's arguments can't be handed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BadArguments {
    /// Not one JSON value, as a call cut off mid-arguments leaves them.
    NotJson,
    /// A JSON value that isn't an object.
    NotObject,
}

impl BadArguments {
    pub(crate) fn message(self) -> &'static str {
        match self {
            Self::NotJson => "a tool call's arguments aren't JSON",
            Self::NotObject => "a tool call's arguments aren't a JSON object",
        }
    }
}

/// A call's arguments as JSON text, its key order and numbers as the model wrote them. A call with no arguments is
/// `{}`; any other JSON value that isn't an object, `null` included, is refused.
pub(crate) fn call_arguments_object(text: &str) -> Result<String, BadArguments> {
    if text.trim().is_empty() {
        return Ok("{}".to_string());
    }
    match json_text::write(text) {
        Some(text) if text.starts_with('{') => Ok(text),
        Some(_) => Err(BadArguments::NotObject),
        None => Err(BadArguments::NotJson),
    }
}

/// [`call_arguments_object`] for the OpenAI wires, whose providers also write a call with no arguments as `null`.
pub(crate) fn call_arguments_or_null(text: &str) -> Result<String, BadArguments> {
    match call_arguments_object(text) {
        Err(BadArguments::NotObject) if text.trim() == "null" => Ok("{}".to_string()),
        arguments => arguments,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_arguments_are_an_object_or_say_why_not() {
        for read in [call_arguments_object, call_arguments_or_null] {
            for nothing in ["", " \n"] {
                assert_eq!(read(nothing).as_deref(), Ok("{}"), "{nothing:?}");
            }
            assert_eq!(
                read(r#"{ "b": 1.0, "a": 2 }"#).as_deref(),
                Ok(r#"{"b":1,"a":2}"#)
            );
            assert_eq!(read("[1]"), Err(BadArguments::NotObject));
            assert_eq!(read(r#"{"path":"trunc"#), Err(BadArguments::NotJson));
        }
    }

    #[test]
    fn null_arguments_are_no_arguments_only_where_the_provider_writes_them_so() {
        for null in ["null", " null "] {
            assert_eq!(
                call_arguments_object(null),
                Err(BadArguments::NotObject),
                "{null:?}"
            );
            assert_eq!(
                call_arguments_or_null(null).as_deref(),
                Ok("{}"),
                "{null:?}"
            );
        }
    }
}
