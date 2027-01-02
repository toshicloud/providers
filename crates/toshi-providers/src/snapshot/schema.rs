//! Validate the models.dev snapshot before reading provider entries.

use serde_json::{Map, Value};

use super::SnapshotError;

/// Checks a snapshot against `catalog-snapshot.schema.json` and names, as a JSON pointer, the first place it
/// breaks the schema.
///
/// What the schema asks:
/// - the snapshot is an object of providers, each id matching `^[A-Za-z0-9][A-Za-z0-9._-]*$`;
/// - a provider is an object whose `id`, `name`, `npm` and `api` are strings and whose `models` is an object
///   of models;
/// - a model is an object whose `id`, `name` and `status` are strings, `deprecated` a boolean, `limit` an
///   object of integers ≥ 0, `cost` an object of numbers ≥ 0, and `modalities` an object of string arrays.
///
/// Every other field is allowed and unchecked. A number with no fraction, such as `200000.0`, is an integer,
/// as the schema's draft says. A `null` is never a string, object or number.
pub fn check(snapshot: &Value) -> Result<(), SnapshotError> {
    for (id, provider) in object(snapshot, "")? {
        let at = pointer("", id);
        if !crate::entry::is_provider_id(id) {
            return Err(fail(
                &at,
                "a provider id must match ^[A-Za-z0-9][A-Za-z0-9._-]*$",
            ));
        }
        let fields = object(provider, &at)?;
        strings(fields, &at, &["id", "name", "npm", "api"])?;
        if let Some(models) = fields.get("models") {
            let at = pointer(&at, "models");
            for (id, model) in object(models, &at)? {
                check_model(model, &pointer(&at, id))?;
            }
        }
    }
    Ok(())
}

fn check_model(model: &Value, at: &str) -> Result<(), SnapshotError> {
    let fields = object(model, at)?;
    strings(fields, at, &["id", "name", "status"])?;
    if fields.get("deprecated").is_some_and(|v| !v.is_boolean()) {
        return Err(fail(&pointer(at, "deprecated"), "must be a boolean"));
    }
    if let Some(limit) = fields.get("limit") {
        let at = pointer(at, "limit");
        let limit = object(limit, &at)?;
        for key in ["context", "input", "output"] {
            if let Some(n) = limit.get(key) {
                let at = pointer(&at, key);
                if !is_integer(n) {
                    return Err(fail(&at, "must be an integer"));
                }
                at_least_zero(n, &at)?;
                if !at_most_exact(n) {
                    return Err(fail(
                        &at,
                        "must be at most 2^53, the largest integer every JSON reader holds exactly",
                    ));
                }
            }
        }
    }
    if let Some(cost) = fields.get("cost") {
        let at = pointer(at, "cost");
        let cost = object(cost, &at)?;
        for key in ["input", "output", "cache_read", "cache_write"] {
            if let Some(n) = cost.get(key) {
                let at = pointer(&at, key);
                if !n.is_number() {
                    return Err(fail(&at, "must be a number"));
                }
                at_least_zero(n, &at)?;
            }
        }
    }
    if let Some(modalities) = fields.get("modalities") {
        let at = pointer(at, "modalities");
        let modalities = object(modalities, &at)?;
        for key in ["input", "output"] {
            if let Some(names) = modalities.get(key) {
                let at = pointer(&at, key);
                let names = names
                    .as_array()
                    .ok_or_else(|| fail(&at, "must be an array"))?;
                if let Some(i) = names.iter().position(|n| !n.is_string()) {
                    return Err(fail(&pointer(&at, &i.to_string()), "must be a string"));
                }
            }
        }
    }
    Ok(())
}

fn object<'a>(value: &'a Value, at: &str) -> Result<&'a Map<String, Value>, SnapshotError> {
    value
        .as_object()
        .ok_or_else(|| fail(at, "must be an object"))
}

fn strings(fields: &Map<String, Value>, at: &str, keys: &[&str]) -> Result<(), SnapshotError> {
    match keys
        .iter()
        .find(|key| fields.get(**key).is_some_and(|v| !v.is_string()))
    {
        Some(key) => Err(fail(&pointer(at, key), "must be a string")),
        None => Ok(()),
    }
}

fn is_integer(n: &Value) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

/// 2^53, the schema's `maximum` for a limit: above it a JSON number may not be the integer it was written as,
/// and a float far above it would saturate to `u64::MAX` when read.
const MAX_EXACT: u64 = 1 << 53;

fn at_most_exact(n: &Value) -> bool {
    n.as_u64().map_or_else(
        || n.as_f64().is_some_and(|f| f <= MAX_EXACT as f64),
        |n| n <= MAX_EXACT,
    )
}

fn at_least_zero(n: &Value, at: &str) -> Result<(), SnapshotError> {
    match n.as_f64() {
        Some(f) if f >= 0.0 => Ok(()),
        _ => Err(fail(at, "must be at least 0")),
    }
}

/// `at` with one more JSON pointer step, `~` and `/` escaped.
fn pointer(at: &str, key: &str) -> String {
    format!("{at}/{}", key.replace('~', "~0").replace('/', "~1"))
}

fn fail(at: &str, why: &str) -> SnapshotError {
    match at {
        "" => SnapshotError(format!("the snapshot {why}")),
        _ => SnapshotError(format!("{at} {why}")),
    }
}
