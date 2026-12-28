//! The one reading of the `inline_tools` / `additional_tools` capability flags: the same capability under two names,
//! set by a catalog entry or by a request's settings.
//!
//! At one level of specificity an explicit `false` always wins over a `true`, whichever name or scope holds it, and
//! no flag at all is unknown ([`None`]), which each caller reads by its own default. A value that is no boolean sets
//! nothing.

use serde_json::Value;

/// The two names of the capability.
const KEYS: [&str; 2] = ["inline_tools", "additional_tools"];

/// Combine the flags of one level of specificity: any `Some(false)` wins over every `Some(true)`.
pub(crate) fn combine(flags: impl IntoIterator<Item = Option<bool>>) -> Option<bool> {
    flags.into_iter().flatten().reduce(|all, flag| all && flag)
}

/// The six flags a request's settings may set: both names at the top level, then under `features`, then under
/// `capabilities`.
pub(crate) fn settings_flags(settings: &Value) -> [Option<bool>; 6] {
    let [inline, additional] = KEYS;
    let (features, capabilities) = (&settings["features"], &settings["capabilities"]);
    [
        settings[inline].as_bool(),
        settings[additional].as_bool(),
        features[inline].as_bool(),
        features[additional].as_bool(),
        capabilities[inline].as_bool(),
        capabilities[additional].as_bool(),
    ]
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn opted_out(settings: &Value) -> bool {
        combine(settings_flags(settings)) == Some(false)
    }

    /// Settings with the flag at each of the six places set to `value`, in the order of [`settings_flags`].
    fn each_place(value: &Value) -> [Value; 6] {
        [
            json!({ "inline_tools": value }),
            json!({ "additional_tools": value }),
            json!({ "features": { "inline_tools": value } }),
            json!({ "features": { "additional_tools": value } }),
            json!({ "capabilities": { "inline_tools": value } }),
            json!({ "capabilities": { "additional_tools": value } }),
        ]
    }

    #[test]
    fn each_of_the_six_keys_is_read_and_opts_out_alone() {
        for flag in [true, false] {
            for (at, settings) in each_place(&json!(flag)).iter().enumerate() {
                let mut want = [None; 6];
                want[at] = Some(flag);
                assert_eq!(settings_flags(settings), want, "{settings}");
                assert_eq!(combine(settings_flags(settings)), Some(flag), "{settings}");
                assert_eq!(opted_out(settings), !flag, "{settings}");
            }
        }
    }

    #[test]
    fn one_false_wins_over_a_true_at_every_other_key() {
        for at in 0..6 {
            let flag = |place: usize| json!(place != at);
            let settings = json!({
                "inline_tools": flag(0),
                "additional_tools": flag(1),
                "features": { "inline_tools": flag(2), "additional_tools": flag(3) },
                "capabilities": { "inline_tools": flag(4), "additional_tools": flag(5) },
            });
            assert!(opted_out(&settings), "{settings}");
        }
    }

    #[test]
    fn no_flag_and_no_boolean_are_unknown_and_no_opt_out() {
        let mut unset = vec![
            json!({}),
            json!(null),
            json!([true]),
            json!("inline_tools"),
            json!({ "features": true, "capabilities": [] }),
        ];
        for value in [json!(null), json!("false"), json!(0), json!({})] {
            unset.extend(each_place(&value));
        }
        for settings in unset {
            assert_eq!(settings_flags(&settings), [None; 6], "{settings}");
            assert!(!opted_out(&settings), "{settings}");
        }
    }

    #[test]
    fn combining_keeps_unknown_apart_from_false() {
        assert_eq!(combine([]), None);
        assert_eq!(combine([None, None]), None);
        assert_eq!(combine([None, Some(true)]), Some(true));
        assert_eq!(combine([Some(true), None, Some(false)]), Some(false));
        assert_eq!(combine([Some(false), Some(true)]), Some(false));
    }
}
