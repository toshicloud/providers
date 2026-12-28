//! How a call fails: the class a retry policy reads, and the error detail a caller gets.

use serde::{Deserialize, Serialize};

use super::{ErrorKind, Timestamp, json};

/// A provider's failure, classified from its HTTP response or its stream.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ModelFailure {
    /// What to do about it: `quota`, `rate_limited`, `overloaded`, `unavailable`, `auth`, `overflow`, `refusal`,
    /// `retryable` or `terminal`.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub class: String,
    /// The provider's own code.
    #[serde(
        alias = "provider_code",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub provider_code: String,
    /// The provider's message, or a summary of its body.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub message: String,
    /// The wait the provider asked for, in milliseconds; 0 when it asked for none.
    #[serde(
        alias = "retry_after_ms",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub retry_after_ms: i64,
    /// The model the request went to.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub model: String,
    /// When the limit resets, when the provider says.
    #[serde(alias = "reset_at", skip_serializing_if = "json::is_default")]
    pub reset_at: Option<Timestamp>,
    /// The account the request used.
    #[serde(
        alias = "account_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub account_id: String,
    /// Why it failed.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: ErrorKind,
    /// The host's own cause, when it refused the request itself.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub reason: String,
}

/// The error an encode or a decode answers with. An encode fills in `kind` and `message`; a decode fills in
/// `failure_class`, `retryable` and `retry_after_ms` too. The rest is a host's to fill.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ErrorDetail {
    /// Why it failed.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub kind: ErrorKind,
    /// What went wrong, in words.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub message: String,
    /// Whether the same request may succeed later.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub retryable: bool,
    /// The wait the provider asked for, in milliseconds.
    #[serde(
        alias = "retry_after_ms",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub retry_after_ms: i64,
    /// The invalid field.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub field: String,
    /// The provider.
    #[serde(
        alias = "provider_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub provider_id: String,
    /// The account.
    #[serde(
        alias = "account_id",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub account_id: String,
    /// When the limit resets.
    #[serde(alias = "reset_at", skip_serializing_if = "json::is_default")]
    pub reset_at: Option<Timestamp>,
    /// The auth method that would supply a credential.
    #[serde(
        alias = "auth_method",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub auth_method: String,
    /// The process that holds a busy session.
    #[serde(
        alias = "holder_pid",
        deserialize_with = "json::int",
        skip_serializing_if = "json::is_default"
    )]
    pub holder_pid: u32,
    /// The version a conditional write lost to.
    #[serde(
        alias = "current_version",
        with = "json::int64",
        skip_serializing_if = "json::is_default"
    )]
    pub current_version: i64,
    /// The budget that ran out.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub meter: String,
    /// The failure's [`ModelFailure::class`].
    #[serde(
        alias = "failure_class",
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub failure_class: String,
    /// The configuration layer that refused.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub layer: String,
    /// The cause, as a stable token.
    #[serde(
        deserialize_with = "json::nullable",
        skip_serializing_if = "json::is_default"
    )]
    pub reason: String,
    /// What the budget had spent.
    #[serde(
        alias = "meter_spent",
        with = "json::optional_int64",
        skip_serializing_if = "json::is_default"
    )]
    pub meter_spent: Option<i64>,
}
