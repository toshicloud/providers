//! Model-aware reasoning-field replay policy for chat completion wires.
//!
//! Reasoning models differ in how prior assistant reasoning fields (such as `reasoning_content`)
//! must be handled across multi-turn conversations and tool loops:
//! - [`ReasoningPolicy::EchoAllWhenToolsPresent`]: whenever `tools` are attached to a request,
//!   echo prior assistant reasoning verbatim (required by DeepSeek Thinking Mode to avoid HTTP 400);
//!   when `tools` are absent, strip reasoning fields from prior assistant messages.
//! - [`ReasoningPolicy::RetainWithinTurnTools`]: retain reasoning only on assistant messages
//!   within the active tool-use turn (after the latest user message) when `tools` are present,
//!   and strip reasoning from earlier turns or non-tool requests.
//! - [`ReasoningPolicy::StripOnNonToolTurns`]: retain reasoning only on assistant messages that
//!   carry `tool_calls` when `tools` are present; strip it from plain assistant messages and
//!   whenever `tools` are absent.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default JSON field name carrying replayed assistant reasoning on OpenAI-compatible chat wires.
pub const DEFAULT_REASONING_FIELD: &str = "reasoning_content";

/// Controls how prior assistant reasoning fields are retained or stripped before encoding a request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningPolicy {
    /// Echo prior assistant reasoning on all turns whenever `tools` are present; strip when `tools` are absent.
    EchoAllWhenToolsPresent,
    /// Retain reasoning only on assistant turns after the most recent user message when `tools` are present.
    #[default]
    RetainWithinTurnTools,
    /// Retain reasoning only on assistant messages with `tool_calls` when `tools` are present; strip otherwise.
    StripOnNonToolTurns,
}

impl ReasoningPolicy {
    /// Parses a snake_case policy name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim() {
            "echo_all_when_tools_present" => Some(Self::EchoAllWhenToolsPresent),
            "retain_within_turn_tools" => Some(Self::RetainWithinTurnTools),
            "strip_on_non_tool_turns" => Some(Self::StripOnNonToolTurns),
            _ => None,
        }
    }

    /// Returns the canonical snake_case name of this policy.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EchoAllWhenToolsPresent => "echo_all_when_tools_present",
            Self::RetainWithinTurnTools => "retain_within_turn_tools",
            Self::StripOnNonToolTurns => "strip_on_non_tool_turns",
        }
    }
}

/// Applies `policy` to `messages` in place for the default `reasoning_content` field.
pub fn apply_reasoning_policy(messages: &mut [Value], has_tools: bool, policy: ReasoningPolicy) {
    apply_reasoning_policy_for_field(messages, has_tools, policy, DEFAULT_REASONING_FIELD);
}

/// Applies `policy` to `messages` in place for a custom reasoning JSON field name.
pub fn apply_reasoning_policy_for_field(
    messages: &mut [Value],
    has_tools: bool,
    policy: ReasoningPolicy,
    reasoning_field: &str,
) {
    if reasoning_field.is_empty() {
        return;
    }

    let last_user_index = messages
        .iter()
        .rposition(|msg| msg.get("role").and_then(Value::as_str) == Some("user"));

    for (index, message) in messages.iter_mut().enumerate() {
        let Some(obj) = message.as_object_mut() else {
            continue;
        };
        if obj.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if !obj.contains_key(reasoning_field) {
            continue;
        }

        let keep = match policy {
            ReasoningPolicy::EchoAllWhenToolsPresent => has_tools,
            ReasoningPolicy::RetainWithinTurnTools => {
                has_tools && last_user_index.is_none_or(|user_idx| index > user_idx)
            }
            ReasoningPolicy::StripOnNonToolTurns => {
                has_tools
                    && obj
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .is_some_and(|calls| !calls.is_empty())
            }
        };

        if !keep {
            obj.remove(reasoning_field);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn multi_turn_messages() -> Vec<Value> {
        vec![
            json!({"role": "system", "content": "be helpful"}),
            json!({"role": "user", "content": "first question"}),
            json!({
                "role": "assistant",
                "content": "first answer",
                "reasoning_content": "thought 1",
            }),
            json!({"role": "user", "content": "run ls"}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": "thought 2",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "exec", "arguments": "{}"}}],
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({
                "role": "assistant",
                "content": "done",
                "reasoning_content": "thought 3",
            }),
        ]
    }

    #[test]
    fn echo_all_when_tools_present_keeps_all_with_tools_and_strips_without_tools() {
        let mut with_tools = multi_turn_messages();
        apply_reasoning_policy(
            &mut with_tools,
            true,
            ReasoningPolicy::EchoAllWhenToolsPresent,
        );
        assert_eq!(
            with_tools[2]["reasoning_content"].as_str(),
            Some("thought 1")
        );
        assert_eq!(
            with_tools[4]["reasoning_content"].as_str(),
            Some("thought 2")
        );
        assert_eq!(
            with_tools[6]["reasoning_content"].as_str(),
            Some("thought 3")
        );

        let mut without_tools = multi_turn_messages();
        apply_reasoning_policy(
            &mut without_tools,
            false,
            ReasoningPolicy::EchoAllWhenToolsPresent,
        );
        assert!(without_tools[2].get("reasoning_content").is_none());
        assert!(without_tools[4].get("reasoning_content").is_none());
        assert!(without_tools[6].get("reasoning_content").is_none());
    }

    #[test]
    fn retain_within_turn_tools_keeps_only_active_turn_reasoning() {
        let mut with_tools = multi_turn_messages();
        apply_reasoning_policy(
            &mut with_tools,
            true,
            ReasoningPolicy::RetainWithinTurnTools,
        );
        assert!(
            with_tools[2].get("reasoning_content").is_none(),
            "prior turn stripped"
        );
        assert_eq!(
            with_tools[4]["reasoning_content"].as_str(),
            Some("thought 2")
        );
        assert_eq!(
            with_tools[6]["reasoning_content"].as_str(),
            Some("thought 3")
        );

        let mut without_tools = multi_turn_messages();
        apply_reasoning_policy(
            &mut without_tools,
            false,
            ReasoningPolicy::RetainWithinTurnTools,
        );
        assert!(without_tools[2].get("reasoning_content").is_none());
        assert!(without_tools[4].get("reasoning_content").is_none());
        assert!(without_tools[6].get("reasoning_content").is_none());
    }

    #[test]
    fn strip_on_non_tool_turns_keeps_only_tool_call_messages_when_tools_present() {
        let mut with_tools = multi_turn_messages();
        apply_reasoning_policy(&mut with_tools, true, ReasoningPolicy::StripOnNonToolTurns);
        assert!(with_tools[2].get("reasoning_content").is_none());
        assert_eq!(
            with_tools[4]["reasoning_content"].as_str(),
            Some("thought 2")
        );
        assert!(with_tools[6].get("reasoning_content").is_none());

        let mut without_tools = multi_turn_messages();
        apply_reasoning_policy(
            &mut without_tools,
            false,
            ReasoningPolicy::StripOnNonToolTurns,
        );
        assert!(without_tools[4].get("reasoning_content").is_none());
    }

    #[test]
    fn custom_reasoning_field_and_serde_round_trip() {
        let mut msgs = vec![json!({
            "role": "assistant",
            "content": "hi",
            "reasoning": "internal",
        })];
        apply_reasoning_policy_for_field(
            &mut msgs,
            false,
            ReasoningPolicy::EchoAllWhenToolsPresent,
            "reasoning",
        );
        assert!(msgs[0].get("reasoning").is_none());

        for policy in [
            ReasoningPolicy::EchoAllWhenToolsPresent,
            ReasoningPolicy::RetainWithinTurnTools,
            ReasoningPolicy::StripOnNonToolTurns,
        ] {
            assert_eq!(ReasoningPolicy::parse(policy.as_str()), Some(policy));
            let encoded = serde_json::to_string(&policy).expect("serialize");
            let decoded: ReasoningPolicy = serde_json::from_str(&encoded).expect("deserialize");
            assert_eq!(decoded, policy);
        }
    }
}
