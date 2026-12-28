//! The Messages request's thinking: its mode, its budget or effort, the `max_tokens` that leaves room for it, and which
//! earlier turns' thinking can no longer replay.
//!
//! What the model says of itself decides between adaptive thinking and a manual budget, never its name. A model that
//! says neither gets a manual budget, which the wire always sent.

use std::collections::HashSet;

use serde_json::{Value, json};

use super::decode::setting_int;
use super::{DEFAULT_MAX_TOKENS, WIRE};
use crate::capabilities::{
    ANTHROPIC_ADAPTIVE_LEVELS, ReasoningCaps, ThinkingMode, is_off, text, unsupported,
};

/// The least budget the Messages API takes, and what a clamped one leaves for the answer.
const MIN_BUDGET: i64 = 1024;

/// What a raised `max_tokens` leaves for the answer after the budget.
const ANSWER_ROOM: i64 = 8192;

/// The budget of a manual thinking that names none.
pub const DEFAULT_THINKING_BUDGET: i64 = 8192;

/// What a request's settings come to.
pub(super) struct Plan {
    /// The body's `thinking`, less the prefix binding.
    pub(super) thinking: Option<Value>,
    /// The body's `output_config`, frozen for the conversation when the effort changes inside it.
    pub(super) output_config: Option<Value>,
    /// The `output_config` a system turn after the conversation carries.
    pub(super) mid_conversation: Option<Value>,
    pub(super) max_tokens: i64,
    /// The request asks for thinking, manual or adaptive.
    pub(super) active: bool,
    pub(super) non_reasoning: bool,
}

/// Fit a manual `budget` under `max_tokens`: the budget and the `max_tokens` to send, or `None` when no budget the API
/// takes fits. A `max_tokens` nobody chose (`fixed` is false) is raised first, up to the model's own `cap`.
pub fn fit_budget(
    budget: i64,
    max_tokens: i64,
    fixed: bool,
    cap: Option<i64>,
) -> Option<(i64, i64)> {
    let budget = budget.max(MIN_BUDGET);
    let max_tokens = if fixed {
        max_tokens
    } else {
        let wanted = if budget < max_tokens {
            max_tokens
        } else {
            budget.saturating_add(ANSWER_ROOM)
        };
        cap.map_or(wanted, |cap| wanted.min(cap))
    };
    let budget = if budget < max_tokens {
        budget
    } else {
        max_tokens.saturating_sub(MIN_BUDGET)
    };
    (budget >= MIN_BUDGET).then_some((budget, max_tokens))
}

/// [`fit_budget`] for the budget an effort stands for, which always leaves [`MIN_BUDGET`] for the answer and raises an
/// unchosen `max_tokens` by [`ANSWER_ROOM`].
fn fit_effort(budget: i64, max_tokens: i64, fixed: bool, cap: Option<i64>) -> Option<(i64, i64)> {
    let raised = max_tokens.max(budget + ANSWER_ROOM);
    let max_tokens = if fixed {
        max_tokens
    } else {
        cap.map_or(raised, |cap| raised.min(cap))
    };
    let budget = budget.min(max_tokens.saturating_sub(MIN_BUDGET));
    (budget >= MIN_BUDGET).then_some((budget, max_tokens))
}

/// `config` with no effort; `None` when that was all of it.
fn without_effort(config: Option<Value>) -> Option<Value> {
    let mut config = config?;
    config.as_object_mut()?.remove("effort");
    config
        .as_object()
        .is_some_and(|members| !members.is_empty())
        .then_some(config)
}

/// The thinking `settings` ask for, on the model they describe. Fails on an effort the model has no way to take.
pub(super) fn plan(settings: Option<&Value>) -> Result<Plan, String> {
    let settings = settings.unwrap_or(&Value::Null);
    let caps = ReasoningCaps::of(settings);
    let int = |key: &str| setting_int(&settings[key]);
    let explicit_max = int("max_tokens").or_else(|| int("max_output_tokens"));
    let cap = int("model_max_output_tokens").filter(|&limit| limit > 0);
    let max_tokens = explicit_max
        .unwrap_or_else(|| cap.map_or(DEFAULT_MAX_TOKENS, |cap| cap.min(DEFAULT_MAX_TOKENS)));

    let effort = text(settings, "effort");
    let changes_mid_way = settings["mid_conversation_output_config"] == true;
    let base = text(settings, "base_effort").filter(|_| changes_mid_way);
    let mut output_config = Some(&settings["output_config"])
        .filter(|config| config.is_object())
        .cloned();
    if let Some(base) = base {
        let config = output_config.get_or_insert_with(|| json!({}));
        if config["effort"].is_null() {
            config["effort"] = json!(base);
        }
    }
    let mut plan = Plan {
        thinking: None,
        output_config,
        mid_conversation: mid_conversation(settings, base, effort),
        max_tokens,
        active: false,
        non_reasoning: caps.non_reasoning(),
    };
    let asked = &settings["thinking"];
    let disabled = *asked == false
        || asked["type"] == "disabled"
        || (asked.is_null() && effort.is_some_and(is_off));
    if plan.non_reasoning || disabled {
        plan.thinking = (!plan.non_reasoning).then(|| json!({ "type": "disabled" }));
        plan.output_config = without_effort(plan.output_config.take());
        plan.mid_conversation = without_effort(plan.mid_conversation.take());
        return Ok(plan);
    }

    // The effort the conversation started at stays at the top, so its prefix does too.
    let top = base.or(effort).filter(|effort| !is_off(effort));
    let adaptive = caps.thinking_mode == Some(ThinkingMode::Adaptive);
    let fitted = if asked["type"] == "adaptive"
        || (adaptive && (*asked == true || (asked.is_null() && top.is_some())))
    {
        let mut thinking = if asked.is_object() {
            asked.clone()
        } else {
            json!({ "type": "adaptive" })
        };
        if let Some(members) = thinking.as_object_mut() {
            members.remove("budget_tokens");
        }
        plan.thinking = Some(thinking);
        plan.adaptive_effort(&caps, top)?;
        None
    } else if asked["type"] == "enabled" {
        let budget = setting_int(&asked["budget_tokens"]);
        // One that names no budget has the one its effort stands for.
        let wanted = if budget.is_some() {
            budget
        } else {
            plan.effort_budget(&caps, top)?
        };
        let fitted = fit_budget(
            wanted.unwrap_or(DEFAULT_THINKING_BUDGET),
            max_tokens,
            explicit_max.is_some(),
            cap,
        );
        plan.thinking = fitted.map(|(fitted, _)| {
            let mut thinking = asked.clone();
            if budget != Some(fitted) {
                thinking["budget_tokens"] = json!(fitted);
            }
            thinking
        });
        fitted
    } else if asked.is_object() {
        plan.thinking = Some(asked.clone());
        None
    } else {
        let budget = if *asked == true {
            Some(DEFAULT_THINKING_BUDGET)
        } else {
            plan.effort_budget(&caps, top)?
        };
        let fitted =
            budget.and_then(|budget| fit_effort(budget, max_tokens, explicit_max.is_some(), cap));
        plan.thinking =
            fitted.map(|(budget, _)| json!({ "type": "enabled", "budget_tokens": budget }));
        fitted
    };
    if let Some((_, max_tokens)) = fitted {
        plan.max_tokens = max_tokens;
    }
    plan.active = plan
        .thinking
        .as_ref()
        .is_some_and(|thinking| thinking["type"] == "enabled" || thinking["type"] == "adaptive");
    Ok(plan)
}

impl Plan {
    /// Name the effort of adaptive thinking: `top` unless `output_config` names one, and the later one as the model takes it.
    fn adaptive_effort(&mut self, caps: &ReasoningCaps, top: Option<&str>) -> Result<(), String> {
        if let Some(top) = top {
            let level = caps.level(top, &ANTHROPIC_ADAPTIVE_LEVELS, WIRE)?;
            let config = self.output_config.get_or_insert_with(|| json!({}));
            if config["effort"].is_null() || config["effort"] == top {
                config["effort"] = json!(level);
            }
        }
        if let Some(update) = &mut self.mid_conversation
            && let Some(effort) = update["effort"].as_str()
        {
            update["effort"] = json!(caps.level(effort, &ANTHROPIC_ADAPTIVE_LEVELS, WIRE)?);
        }
        Ok(())
    }

    /// The manual budget `effort` stands for. An effort only the model lists stands for none, so it goes by name.
    fn effort_budget(
        &mut self,
        caps: &ReasoningCaps,
        effort: Option<&str>,
    ) -> Result<Option<i64>, String> {
        let Some(effort) = effort else {
            return Ok(None);
        };
        if caps.leaves_out(effort) {
            return Err(unsupported(effort, WIRE));
        }
        Ok(Some(match effort.to_ascii_lowercase().as_str() {
            "minimal" | "low" => 2048,
            "medium" => 8192,
            "high" => 16384,
            "max" | "xhigh" => 32768,
            _ => {
                let listed = caps
                    .listed(effort)
                    .ok_or_else(|| unsupported(effort, WIRE))?;
                self.output_config.get_or_insert_with(|| json!({}))["effort"] = json!(listed);
                return Ok(None);
            }
        }))
    }
}

/// The `output_config` a system turn gives the conversation from here on: the caller's own, or the effort it moved to
/// from `base`.
fn mid_conversation(settings: &Value, base: Option<&str>, effort: Option<&str>) -> Option<Value> {
    let update = &settings["output_config_update"];
    if update.is_object() {
        return Some(update.clone());
    }
    if let Some(effort) = text(settings, "mid_conversation_effort") {
        return Some(json!({ "effort": effort }));
    }
    let (base, effort) = (base?, effort?);
    (!effort.eq_ignore_ascii_case(base)).then(|| json!({ "effort": effort }))
}

/// The turns whose thinking was signed in a mode the conversation has left, as `models@1` marks them: every step up to
/// `thinking_barrier_step_id`, and every step of the turns in `incompatible_thinking_turn_ids`.
pub(super) struct Stale<'a> {
    up_to: Option<usize>,
    turns: HashSet<&'a str>,
}

impl<'a> Stale<'a> {
    pub(super) fn of(settings: Option<&'a Value>, steps: &[Value]) -> Self {
        let settings = settings.unwrap_or(&Value::Null);
        let barrier = text(settings, "thinking_barrier_step_id");
        let turns = settings["incompatible_thinking_turn_ids"].as_array();
        Self {
            up_to: barrier.and_then(|id| steps.iter().position(|step| step["id"] == id)),
            turns: turns
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect(),
        }
    }

    pub(super) fn covers(&self, at: usize, step: &Value) -> bool {
        self.up_to.is_some_and(|last| at <= last)
            || step["turnId"]
                .as_str()
                .is_some_and(|turn| self.turns.contains(turn))
    }
}
