//! Serde helpers for the canonical proto3 JSON mapping the types are written in: 64-bit integers as decimal
//! strings, bytes as base64, and `null` read as a field's default.

use std::fmt::Display;

use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig, general_purpose};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serializer};
use serde_json::Value;

/// The largest whole double read as an integer: past it, a parse one unit off would name a neighbour.
const MAX_WHOLE_DOUBLE: f64 = 4_503_599_627_370_495.0;

/// Whether a field holds its default, which the JSON form leaves out.
pub(super) fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// A field whose `null` reads as its default.
pub(super) fn nullable<'de, T, D>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer).map(Option::unwrap_or_default)
}

/// An integer written as a number, a whole double or a decimal string; `null` is zero.
pub(super) fn int<'de, T, D>(deserializer: D) -> Result<T, D::Error>
where
    T: TryFrom<i128>,
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    let whole = match &value {
        Value::Null => Some(0),
        Value::Number(number) => number
            .as_i64()
            .map(i128::from)
            .or_else(|| number.as_u64().map(i128::from))
            .or_else(|| number.as_f64().and_then(whole_double)),
        Value::String(text) => text
            .parse()
            .ok()
            .or_else(|| text.parse().ok().and_then(whole_double)),
        _ => None,
    };
    whole
        .and_then(|whole| T::try_from(whole).ok())
        .ok_or_else(|| D::Error::custom(format!("{value} isn't an integer in the field's range")))
}

fn whole_double(number: f64) -> Option<i128> {
    (number.fract() == 0.0 && number.abs() <= MAX_WHOLE_DOUBLE).then_some(number as i128)
}

/// A 64-bit integer, written as a decimal string and read as [`int`] reads one.
pub(super) mod int64 {
    use super::{Deserializer, Display, Serializer};

    pub(crate) fn serialize<T: Display, S: Serializer>(
        value: &T,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_str(value)
    }

    pub(crate) fn deserialize<'de, T, D>(deserializer: D) -> Result<T, D::Error>
    where
        T: TryFrom<i128>,
        D: Deserializer<'de>,
    {
        super::int(deserializer)
    }
}

/// An optional 64-bit integer: `null` and an absent field are `None`.
pub(super) mod optional_int64 {
    use super::{Deserialize, Deserializer, Serializer, Value};

    pub(crate) fn serialize<S: Serializer>(
        value: &Option<i64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(value) => serializer.collect_str(value),
            None => serializer.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<i64>, D::Error> {
        Option::<Value>::deserialize(deserializer)?
            .map(|value| super::int(value).map_err(serde::de::Error::custom))
            .transpose()
    }
}

/// Bytes as padded standard base64; the URL-safe alphabet and unpadded text are read too.
pub(super) mod bytes {
    use super::{
        DecodePaddingMode, Deserialize, Deserializer, GeneralPurpose, GeneralPurposeConfig,
        Serializer, alphabet, general_purpose,
    };
    use base64::Engine as _;
    use serde::de::Error as _;

    const LENIENT: GeneralPurpose = GeneralPurpose::new(
        &alphabet::STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );

    pub(crate) fn serialize<S: Serializer>(value: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&general_purpose::STANDARD.encode(value))
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        let Some(text) = Option::<String>::deserialize(deserializer)? else {
            return Ok(Vec::new());
        };
        let text = text.replace('-', "+").replace('_', "/");
        LENIENT.decode(text).map_err(D::Error::custom)
    }
}

/// The one set member of a `oneof`, or an error when the JSON sets two.
pub(super) fn one_of<T, E: serde::de::Error>(
    name: &str,
    members: impl IntoIterator<Item = Option<T>>,
) -> Result<Option<T>, E> {
    let mut set = members.into_iter().flatten();
    let first = set.next();
    match set.next() {
        Some(_) => Err(E::custom(format!(
            "more than one member of '{name}' is set"
        ))),
        None => Ok(first),
    }
}
