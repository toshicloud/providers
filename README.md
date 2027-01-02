# Toshi Providers

Pure-Rust, `#![forbid(unsafe_code)]`, zero-I/O workspace for LLM provider catalogs, model resolution, policy matching, and sans-I/O provider wire protocols.

## Crates

| Crate | Purpose |
| --- | --- |
| [`toshi-providers`](crates/toshi-providers) | Compiled-in `models.dev` catalog snapshot, snapshot validator/parser, provenance-preserving provider/model entries, `<provider>[@account]/<model>[#variant]` resolver, allowlist/denylist policy matcher, and built-in local/cloud/external presets. |
| [`toshi-model-wires`](crates/toshi-model-wires) | Sans-I/O request encoders, streaming decoders, and failure classifiers for OpenAI Chat (including embeddings), OpenAI Responses (SSE and WebSocket), Anthropic Messages, Google Gemini / Vertex AI, and Ollama wire protocols. |

## Development & Verification

```sh
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo test --workspace --doc
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo deny check
```

## License

Dual-licensed under either of:

- Apache License, Version 2.0 (`LICENSE-APACHE`)
- MIT License (`LICENSE-MIT`)

at your option (`Apache-2.0 OR MIT`).