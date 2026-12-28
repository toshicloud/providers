# toshi-model-wires

Encoders, stream decoders and failure classifiers for five LLM wire protocols, as pure functions over plain Rust types.

| Wire | Module | Speaks |
| --- | --- | --- |
| `openai-chat` | `openai_chat` | OpenAI Chat Completions and compatible servers, plus embeddings |
| `openai-responses` | `openai_responses` | OpenAI Responses, over SSE or WebSocket frames, and the ChatGPT sign-in backend |
| `anthropic-messages` | `anthropic_messages` | Anthropic Messages: prompt caching, preserved thinking, citations, context management |
| `google` | `google` | Gemini `generateContent` and Interactions, on the Gemini API or Vertex AI |
| `ollama` | `ollama` | Ollama's OpenAI-compatible endpoint |

The crate is `#![forbid(unsafe_code)]` and sans-I/O: it opens no socket, spawns nothing and needs no async runtime. You
send the request it encodes with your own HTTP client, and feed it the bytes that come back. The one thing it reads
from its surroundings is the system clock, to turn a `Retry-After` date into a wait.

## Encode

```rust
use toshi_model_wires::openai_chat;
use toshi_model_wires::types::{ModelRequest, Part, PartContent, Step, StepKind};

let request = ModelRequest {
    model_ref: "openai/gpt-5.4".into(),
    steps: vec![Step {
        kind: StepKind::User,
        parts: vec![Part {
            content: Some(PartContent::Text("Say hello.".into())),
            ..Default::default()
        }],
        ..Default::default()
    }],
    ..Default::default()
};

let encoded = openai_chat::encode(&request, "https://api.openai.com/v1");
let http = encoded.request.expect("the request encodes");
assert_eq!(http.url, "https://api.openai.com/v1/chat/completions");
```

An encoded request never carries a credential. Add your `Authorization` or `x-api-key` header before you send it.

## Decode

A `Decoder` takes a stream's bytes as they arrive, cut anywhere, and gives the events they complete. Call `finish` when
the stream ends: a stream that stops before its end mark is an error, not a short answer.

```rust
use toshi_model_wires::openai_chat::{Decoder, realm};
use toshi_model_wires::types::{ModelEvent, StopReason};

let realm = realm("https://api.openai.com/v1").expect("an http or https address");
let mut decoder = Decoder::new(realm);

let mut events = decoder.push(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel").events;
events.extend(decoder.push(b"lo\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n").events);
let end = decoder.finish();
assert!(end.error.is_none());
events.extend(end.events);

assert_eq!(events[0], ModelEvent::TextDelta("Hello".into()));
assert!(matches!(events.last(), Some(ModelEvent::Done(done)) if done.stop_reason == StopReason::EndTurn));
```

`StreamWire` does the same for many streams at once, keyed by an id you choose.

## Classify

```rust
use toshi_model_wires::anthropic_messages;
use toshi_model_wires::types::{ErrorKind, Header};

let headers = [Header { name: "retry-after".into(), value: "2".into() }];
let body = br#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#;
let failure = anthropic_messages::classify(429, &headers, body);
assert_eq!(failure.class, "rate_limited");
assert_eq!(failure.kind, ErrorKind::RateLimited);
assert_eq!(failure.retry_after_ms, 2000);
```

## Reasoning replay

Providers want their own reasoning back: a signature, an encrypted item, a thought signature on a tool call. A decoder
gives each as `opaque` bytes tagged with a `realm`, the wire and the endpoint's origin. Put the `Reasoning` and
`ToolCall` values back in the next request's steps, and the encoder replays them to that realm only.

## Types

`types` holds the whole seam: `ModelRequest` in, `HttpRequest` out; bytes in, `ModelEvent`s out; `HttpResponse` in,
`ModelFailure` out. As JSON the types follow the canonical proto3 mapping, so recorded requests and events are easy to
store and compare.

The `test-support` feature adds `test_support`, small readers for encoded bodies and event lists.

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
