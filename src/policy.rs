//! Managed `policy.models`: one matcher, which the catalog reads for `CatalogModel.allowed` and the kernel applies
//! to a concrete ref at the send.
//!
//! A pattern is `<provider>[@<account>]/<model>[#<variant>]`. `*` matches within one segment and never
//! crosses `@`, `/` or `#`. A missing `@<account>` or `#<variant>` matches any account or variant, and a
//! `#<variant>` pattern doesn't match a ref without a variant, nor an `@<account>` pattern a ref without an
//! account. The model segment matches the model's id or any of its aliases. `deny` wins.
//!
//! [`Policy::may_allow`] is the catalog's advisory read: false only when the policy denies every ref to a model, on
//! every account and variant. [`models_allow`] judges one concrete ref, as a send names it.

/// One `policy.models` pattern, split into its segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern<'a> {
    pub provider: &'a str,
    pub account: Option<&'a str>,
    pub model: &'a str,
    pub variant: Option<&'a str>,
}

impl<'a> Pattern<'a> {
    /// `None` for a pattern that isn't a ref's form, which matches none: one with no `/`, which names no model, an
    /// empty segment, or a segment holding a delimiter it can't hold. The provider holds none of `@`, `/` and `#`;
    /// the account no `/` or `#` (it may hold `@`); the model no `@` or `#` (it may hold `/`, as an aggregator's
    /// model id does); the variant none of the three.
    pub fn parse(text: &'a str) -> Option<Self> {
        let (left, right) = text.split_once('/')?;
        let (provider, account) = match left.split_once('@') {
            Some((provider, account)) => (provider, Some(account)),
            None => (left, None),
        };
        let (model, variant) = match right.split_once('#') {
            Some((model, variant)) => (model, Some(variant)),
            None => (right, None),
        };
        let segment = |s: &str, held: &[char]| !s.is_empty() && !s.contains(held);
        let formed = segment(provider, &['@', '/', '#'])
            && account.is_none_or(|a| segment(a, &['/', '#']))
            && segment(model, &['@', '#'])
            && variant.is_none_or(|v| segment(v, &['@', '/', '#']));
        formed.then_some(Self {
            provider,
            account,
            model,
            variant,
        })
    }

    /// Whether the pattern names this provider and this model, by its id or an alias.
    fn names(&self, model: &Model) -> bool {
        glob(self.provider, model.provider)
            && (glob(self.model, model.id) || model.aliases.iter().any(|a| glob(self.model, a)))
    }

    /// Whether every ref to the model matches: any account, any variant or none.
    fn matches_every_ref(&self, model: &Model) -> bool {
        self.account.is_none() && self.variant.is_none() && self.names(model)
    }

    /// Whether some ref to the model matches: some account, and a variant the model has when the pattern
    /// names one.
    pub fn matches_some_ref(&self, model: &Model) -> bool {
        self.names(model)
            && self
                .variant
                .is_none_or(|v| model.variants.iter().any(|name| glob(v, name)))
    }
}

/// The model a policy is read against.
pub struct Model<'a> {
    pub provider: &'a str,
    pub id: &'a str,
    pub aliases: &'a [String],
    pub variants: &'a [String],
}

/// The session's `policy.models`, as the request carries it.
pub struct Policy<'a> {
    pub allow: &'a [String],
    pub deny: &'a [String],
}

impl Policy<'_> {
    /// `CatalogModel.allowed`: false when a deny pattern matches every ref to the model, or when the policy
    /// allows some refs and none of its allow patterns matches a ref to this model.
    ///
    /// The request's `models_allow` is a repeated field, so "no allow" and "an empty allow" are the same
    /// empty list here, and both read as no allow: every ref not denied may be allowed.
    pub fn may_allow(&self, model: &Model) -> bool {
        if patterns(self.deny).any(|p| p.matches_every_ref(model)) {
            return false;
        }
        self.allow.is_empty() || patterns(self.allow).any(|p| p.matches_some_ref(model))
    }
}

/// The patterns of one list that parse.
fn patterns(list: &[String]) -> impl Iterator<Item = Pattern<'_>> {
    list.iter().filter_map(|p| Pattern::parse(p))
}

/// The characters that end a segment of a ref, which a `*` never matches.
const DELIMITERS: [char; 3] = ['@', '/', '#'];

/// `pattern` against `text`, where `*` matches any run of characters other than `@`, `/` and `#`, none included.
/// Since no `*` takes a delimiter, each delimiter of `text` is one of `pattern`'s, in the same order: a model id
/// holding a `/` matches `*` only where the pattern writes that `/`.
pub fn glob(pattern: &str, text: &str) -> bool {
    let delimiters = |s: &str| {
        s.chars()
            .filter(|c| DELIMITERS.contains(c))
            .collect::<Vec<char>>()
    };
    delimiters(pattern) == delimiters(text)
        && pattern
            .split(DELIMITERS)
            .zip(text.split(DELIMITERS))
            .all(|(p, t)| glob_within(p, t))
}

/// [`glob`] on one segment, which holds no delimiter.
fn glob_within(pattern: &str, text: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = text.strip_prefix(first) else {
        return false;
    };
    let parts: Vec<&str> = parts.collect();
    let Some((last, middle)) = parts.split_last() else {
        return rest.is_empty();
    };
    for part in middle {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.len() >= last.len() && rest.ends_with(last)
}

/// One concrete model ref, as a send names it.
#[derive(Clone, Copy, Debug)]
pub struct PolicyRef<'a> {
    pub provider: &'a str,
    /// The account the ref names; `None` when it names none.
    pub account: Option<&'a str>,
    pub model: &'a str,
    /// The model's catalog aliases, each of which the model segment may match.
    pub aliases: &'a [String],
    /// `None` for a ref without a variant.
    pub variant: Option<&'a str>,
}

/// Whether `policy.models` allows the concrete ref `model`: no `deny` pattern matches it, and `allow` is unset or
/// holds a pattern that matches it. An empty `allow` allows none.
pub fn models_allow(allow: Option<&[String]>, deny: &[String], model: &PolicyRef<'_>) -> bool {
    let matches = |list: &[String]| patterns(list).any(|p| p.matches_ref(model));
    !matches(deny) && allow.is_none_or(matches)
}

impl Pattern<'_> {
    /// Whether the pattern matches the concrete ref `r`: an account or a variant the pattern names must be the
    /// ref's, and a ref without one isn't matched by a pattern that names one.
    fn matches_ref(&self, r: &PolicyRef<'_>) -> bool {
        let optional = |pattern: Option<&str>, text: Option<&str>| match (pattern, text) {
            (None, _) => true,
            (Some(pattern), Some(text)) => glob(pattern, text),
            (Some(_), None) => false,
        };
        glob(self.provider, r.provider)
            && optional(self.account, r.account)
            && (glob(self.model, r.model) || r.aliases.iter().any(|alias| glob(self.model, alias)))
            && optional(self.variant, r.variant)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    fn allows(
        allow: Option<&[&str]>,
        deny: &[&str],
        r: (&str, Option<&str>, &str, &[&str], Option<&str>),
    ) -> bool {
        let allow = allow.map(strings);
        let (deny, aliases) = (strings(deny), strings(r.3));
        let r = PolicyRef {
            provider: r.0,
            account: r.1,
            model: r.2,
            aliases: &aliases,
            variant: r.4,
        };
        models_allow(allow.as_deref(), &deny, &r)
    }

    #[test]
    fn the_example_policy_allows_anthropic_anywhere_and_openai_on_team_never_in_max() {
        let allow: &[&str] = &["anthropic/*", "openai@team/*"];
        let deny: &[&str] = &["*/*#max"];
        assert!(allows(
            Some(allow),
            deny,
            ("anthropic", None, "claude", &[], None)
        ));
        assert!(allows(
            Some(allow),
            deny,
            ("anthropic", Some("work"), "claude", &[], Some("low"))
        ));
        assert!(!allows(
            Some(allow),
            deny,
            ("anthropic", None, "claude", &[], Some("max"))
        ));
        assert!(allows(
            Some(allow),
            deny,
            ("openai", Some("team"), "gpt", &[], None)
        ));
        assert!(!allows(
            Some(allow),
            deny,
            ("openai", Some("home"), "gpt", &[], None)
        ));
        assert!(!allows(
            Some(allow),
            deny,
            ("openai", None, "gpt", &[], None)
        ));
    }

    #[test]
    fn deny_wins_and_an_empty_allow_allows_none() {
        assert!(!allows(
            Some(&["acme/*"]),
            &["acme/m1"],
            ("acme", None, "m1", &[], None)
        ));
        assert!(!allows(Some(&[]), &[], ("acme", None, "m1", &[], None)));
        assert!(allows(None, &[], ("acme", None, "m1", &[], None)));
    }

    #[test]
    fn an_alias_matches_the_model_segment() {
        assert!(!allows(
            None,
            &["acme/fast"],
            ("acme", None, "m1", &["fast"], None)
        ));
        assert!(allows(
            None,
            &["acme/fast"],
            ("acme", None, "m1", &["slow"], None)
        ));
    }

    #[test]
    fn a_variant_pattern_skips_a_ref_without_one_and_a_star_stays_in_its_segment() {
        assert!(allows(
            None,
            &["acme/m1#high"],
            ("acme", None, "m1", &[], None)
        ));
        assert!(!allows(
            None,
            &["acme/m1#high"],
            ("acme", None, "m1", &[], Some("high"))
        ));
        assert!(allows(
            None,
            &["acme/*"],
            ("acme", None, "org/m1", &[], None)
        ));
        assert!(!allows(
            None,
            &["acme/*/*"],
            ("acme", None, "org/m1", &[], None)
        ));
    }

    #[test]
    fn a_pattern_not_in_a_refs_form_matches_nothing() {
        for bad in ["acme", "/m1", "acme/", "acme/m1#", "ac#me/m1"] {
            assert!(
                allows(None, &[bad], ("acme", None, "m1", &[], None)),
                "{bad}"
            );
        }
    }
}
