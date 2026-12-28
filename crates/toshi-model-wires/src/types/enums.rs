//! The enums the types name. Each is written in JSON by its canonical name and read from that name or its number.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use serde_json::Value;

/// Defines an open enum: its named values, and `Unknown` for a number this version has no name for.
macro_rules! open_enum {
    (
        $(#[$meta:meta])*
        $name:ident, $unspecified:literal {
            $( $(#[$value_meta:meta])* $value:ident = $number:literal, $text:literal; )+
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub enum $name {
            /// No value was given: the default, number 0.
            #[default]
            Unspecified,
            $( $(#[$value_meta])* $value, )+
            /// A number this version has no name for, kept as it came. `From<i32>` gives this only for such a number.
            Unknown(i32),
        }

        impl $name {
            /// The value's canonical name, as the JSON form writes it; `None` for [`Unknown`](Self::Unknown).
            #[must_use]
            pub const fn name(self) -> Option<&'static str> {
                match self {
                    Self::Unspecified => Some($unspecified),
                    $( Self::$value => Some($text), )+
                    Self::Unknown(_) => None,
                }
            }

            /// The value a canonical name names, if it names one.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $unspecified => Some(Self::Unspecified),
                    $( $text => Some(Self::$value), )+
                    _ => None,
                }
            }
        }

        impl From<i32> for $name {
            fn from(number: i32) -> Self {
                match number {
                    0 => Self::Unspecified,
                    $( $number => Self::$value, )+
                    number => Self::Unknown(number),
                }
            }
        }

        impl From<$name> for i32 {
            fn from(value: $name) -> Self {
                match value {
                    $name::Unspecified => 0,
                    $( $name::$value => $number, )+
                    $name::Unknown(number) => number,
                }
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                match self.name() {
                    Some(name) => serializer.serialize_str(name),
                    None => serializer.serialize_i32(i32::from(*self)),
                }
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                match Value::deserialize(deserializer)? {
                    Value::Null => Ok(Self::Unspecified),
                    Value::String(name) => Self::from_name(&name).ok_or_else(|| {
                        de::Error::custom(format!(concat!("{:?} names no ", stringify!($name)), name))
                    }),
                    number => super::json::int(number).map(i32::into).map_err(de::Error::custom),
                }
            }
        }
    };
}
open_enum! {
    /// What a [`Step`](super::Step) is.
    StepKind, "STEP_KIND_UNSPECIFIED" {
        /// A person's message.
        User = 1, "STEP_KIND_USER";
        /// The model's answer: its text, reasoning and tool calls.
        Agent = 2, "STEP_KIND_AGENT";
        /// A tool call's result.
        Tool = 3, "STEP_KIND_TOOL";
        /// A system entry, which no wire sends.
        System = 4, "STEP_KIND_SYSTEM";
        /// A note to the model, sent as a user message.
        Note = 5, "STEP_KIND_NOTE";
        /// A step of the host's own kind, which no wire sends.
        Custom = 6, "STEP_KIND_CUSTOM";
        /// A message from another agent, sent as a user message.
        Message = 7, "STEP_KIND_MESSAGE";
        /// A question opened or answered, which no wire sends.
        Ask = 8, "STEP_KIND_ASK";
    }
}

open_enum! {
    /// The state a tool call's work is in, or ended in.
    TaskState, "TASK_STATE_UNSPECIFIED" {
        /// Running.
        Running = 1, "TASK_STATE_RUNNING";
        /// Ended well.
        Succeeded = 2, "TASK_STATE_SUCCEEDED";
        /// Ended in a failure.
        Failed = 3, "TASK_STATE_FAILED";
        /// Stopped before it ended.
        Cancelled = 4, "TASK_STATE_CANCELLED";
        /// Cut off, with nothing to say how it ended.
        OutcomeUnknown = 5, "TASK_STATE_OUTCOME_UNKNOWN";
        /// Held back by a limit.
        Queued = 6, "TASK_STATE_QUEUED";
        /// Blocked on an answer or on input.
        Waiting = 7, "TASK_STATE_WAITING";
        /// Refused before it ran.
        Denied = 8, "TASK_STATE_DENIED";
        /// Not yet admitted, such as a call whose arguments still stream.
        Pending = 9, "TASK_STATE_PENDING";
        /// Its arguments were cut off at the output limit, so it never ran.
        IncompleteInput = 10, "TASK_STATE_INCOMPLETE_INPUT";
    }
}

open_enum! {
    /// How a prompt [`Block`](super::Block) caches.
    CacheClass, "CACHE_CLASS_UNSPECIFIED" {
        /// Part of the cached prefix.
        Stable = 1, "CACHE_CLASS_STABLE";
        /// For this turn only: sent after the conversation, out of the cached prefix.
        Volatile = 2, "CACHE_CLASS_VOLATILE";
    }
}

open_enum! {
    /// What a tool may do.
    Effect, "EFFECT_UNSPECIFIED" {
        /// Reads.
        Read = 1, "EFFECT_READ";
        /// Writes.
        Write = 2, "EFFECT_WRITE";
        /// Runs a command.
        Exec = 3, "EFFECT_EXEC";
        /// Reaches the network.
        Network = 4, "EFFECT_NETWORK";
        /// Starts other work.
        Spawn = 5, "EFFECT_SPAWN";
        /// Asks a person.
        Ask = 6, "EFFECT_ASK";
    }
}

open_enum! {
    /// How a tool reaches the model.
    Exposure, "EXPOSURE_UNSPECIFIED" {
        /// As a tool of its own.
        Direct = 1, "EXPOSURE_DIRECT";
        /// From inside a code-running tool.
        Codemode = 2, "EXPOSURE_CODEMODE";
        /// Both ways.
        Both = 3, "EXPOSURE_BOTH";
        /// Not at all.
        Hidden = 4, "EXPOSURE_HIDDEN";
        /// Loaded once a tool search finds it.
        Deferred = 5, "EXPOSURE_DEFERRED";
    }
}

open_enum! {
    /// How news of background work is delivered.
    Delivery, "DELIVERY_UNSPECIFIED" {
        /// Not delivered.
        None = 1, "DELIVERY_NONE";
        /// Seen at the next model request.
        Note = 2, "DELIVERY_NOTE";
        /// Seen at the next model request, starting a turn when none runs.
        Wake = 3, "DELIVERY_WAKE";
        /// A turn of its own, in arrival order.
        Queue = 4, "DELIVERY_QUEUE";
        /// One next turn with all else that arrived.
        Batch = 5, "DELIVERY_BATCH";
        /// Ends the current model call, then as [`Wake`](Self::Wake).
        Interrupt = 6, "DELIVERY_INTERRUPT";
    }
}

open_enum! {
    /// Why a message ended.
    StopReason, "STOP_REASON_UNSPECIFIED" {
        /// The model finished, or asked for tools.
        EndTurn = 1, "STOP_REASON_END_TURN";
        /// The output limit was reached.
        MaxTokens = 2, "STOP_REASON_MAX_TOKENS";
        /// The host's own request limit was reached. No wire gives it.
        MaxTurnRequests = 3, "STOP_REASON_MAX_TURN_REQUESTS";
        /// The model or its provider refused.
        Refusal = 4, "STOP_REASON_REFUSAL";
        /// The call was cancelled.
        Cancelled = 5, "STOP_REASON_CANCELLED";
    }
}

open_enum! {
    /// Why a call failed. The wires give the kinds from [`Unauthenticated`](Self::Unauthenticated) to
    /// [`MalformedResponse`](Self::MalformedResponse); the rest are a host's own, kept so that an error passes through
    /// unchanged.
    ErrorKind, "ERROR_KIND_UNSPECIFIED" {
        /// No usable credential.
        Unauthenticated = 1, "ERROR_KIND_UNAUTHENTICATED";
        /// The provider didn't answer in time.
        Timeout = 2, "ERROR_KIND_TIMEOUT";
        /// The provider or the account is rate limited.
        RateLimited = 3, "ERROR_KIND_RATE_LIMITED";
        /// The account's quota is used up.
        QuotaExhausted = 4, "ERROR_KIND_QUOTA_EXHAUSTED";
        /// The provider failed.
        ServerError = 7, "ERROR_KIND_SERVER_ERROR";
        /// The provider, or the wire, refused the request.
        ClientError = 8, "ERROR_KIND_CLIENT_ERROR";
        /// The request overflows the context window.
        ContextTooLong = 10, "ERROR_KIND_CONTEXT_TOO_LONG";
        /// The request is too large (HTTP 413).
        PayloadTooLarge = 11, "ERROR_KIND_PAYLOAD_TOO_LARGE";
        /// The stream ended before its end mark.
        Disconnected = 12, "ERROR_KIND_DISCONNECTED";
        /// The provider's response isn't its wire's shape.
        MalformedResponse = 13, "ERROR_KIND_MALFORMED_RESPONSE";
        /// An interactive sign-in failed.
        AuthFlowFailed = 14, "ERROR_KIND_AUTH_FLOW_FAILED";
        /// No such session.
        SessionNotFound = 15, "ERROR_KIND_SESSION_NOT_FOUND";
        /// Another process holds the session.
        SessionBusy = 16, "ERROR_KIND_SESSION_BUSY";
        /// Nothing can run the turn.
        NoEngine = 17, "ERROR_KIND_NO_ENGINE";
        /// No store is bound.
        NoStore = 18, "ERROR_KIND_NO_STORE";
        /// A sandbox the policy needs isn't available.
        SandboxUnavailable = 19, "ERROR_KIND_SANDBOX_UNAVAILABLE";
        /// The tool isn't exposed.
        NotExposed = 20, "ERROR_KIND_NOT_EXPOSED";
        /// Policy refused the action or the endpoint.
        PolicyDenied = 21, "ERROR_KIND_POLICY_DENIED";
        /// No attached client can answer.
        NoClient = 22, "ERROR_KIND_NO_CLIENT";
        /// Too many background tasks.
        TaskLimit = 23, "ERROR_KIND_TASK_LIMIT";
        /// The caller lacks the right.
        NotGranted = 24, "ERROR_KIND_NOT_GRANTED";
        /// The peer can't be reached.
        Unreachable = 25, "ERROR_KIND_UNREACHABLE";
        /// A budget ran out.
        BudgetExhausted = 26, "ERROR_KIND_BUDGET_EXHAUSTED";
        /// A conditional write lost.
        Conflict = 27, "ERROR_KIND_CONFLICT";
        /// No snapshot could be taken before a write.
        CheckpointUnavailable = 28, "ERROR_KIND_CHECKPOINT_UNAVAILABLE";
        /// A part or document is over a local size cap.
        TooLarge = 29, "ERROR_KIND_TOO_LARGE";
        /// A restore target holds changes that can't be undone.
        NotRestorable = 30, "ERROR_KIND_NOT_RESTORABLE";
        /// A request field is invalid.
        InvalidArgument = 31, "ERROR_KIND_INVALID_ARGUMENT";
        /// The caller cancelled the call.
        Cancelled = 32, "ERROR_KIND_CANCELLED";
        /// No such record.
        NotFound = 33, "ERROR_KIND_NOT_FOUND";
        /// Configuration refuses it.
        ConfigRefused = 34, "ERROR_KIND_CONFIG_REFUSED";
        /// A state the call needs doesn't hold.
        PreconditionFailed = 35, "ERROR_KIND_PRECONDITION_FAILED";
        /// The store's write lock was held too long.
        StoreBusy = 36, "ERROR_KIND_STORE_BUSY";
        /// The work was cut off, with nothing to say how it ended.
        OutcomeUnknown = 37, "ERROR_KIND_OUTCOME_UNKNOWN";
    }
}
