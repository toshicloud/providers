# toshi-providers

This repository holds two crates:

- **`toshi-providers`** (this directory): the provider catalog, resolver and policy matcher described below.
- **[`toshi-model-wires`](https://github.com/toshicloud/providers/tree/main/crates/toshi-model-wires)**: sans-I/O encoders, stream decoders and failure classifiers for the OpenAI Chat, OpenAI Responses, Anthropic Messages, Google Gemini and Ollama wire protocols.

Pure-Rust, `#![forbid(unsafe_code)]`, zero-I/O LLM provider catalog, `models.dev` snapshot parser/validator, model-reference resolver, and allowlist/denylist policy matcher.

## What's Inside

- **`shipped`**: Compiled-in `catalog/models.json` snapshot (`SHIPPED`) plus an O(1) `ShippedProvider` index with verified HTTPS endpoints, vetted credential environment variables, auth methods, and model aliases.
- **`snapshot`**: Hand-written `models.dev` snapshot validator (`check`) and parser (`Snapshot::parse`) with npm package → wire mapping (`wire_for_npm`).
- **`entry`**: Strongly-typed provider and model configuration entries carrying per-field provenance (`Source` / `Endpoint`) and header-redacting config serialization (`ProviderEntry::to_config`).
- **`resolve`**: Concrete `<provider>[@account]/<model>[#variant]` parser (`parse_ref` / `ModelRef`) and merged-catalog resolver (`resolve`).
- **`policy`**: Managed allowlist/denylist pattern matcher (`models_allow`).
- **`presets`**: Built-in local server presets (`ollama`, `lmstudio`, `vllm`, `llama-cpp`) and enterprise cloud presets (`bedrock-api`, `vertex-express`, `azure-foundry`).
- **`external_presets`**: Built-in external CLI/ACP agent presets and default context/output limit lookup (`external_model_limit`).
- **`validate`**: Validation for custom user-configured providers not present in the catalog.

## Design Guarantees

- **`#![forbid(unsafe_code)]`** and pure in-memory parsing: no filesystem, network, environment, or process access.
- **Minimal dependencies:** only `serde` and `serde_json`.
- **Provenance-preserving endpoints:** every `Endpoint` tracks its `Source` (`Shipped`, `Refreshed`, `Preset`, `User`, `Managed`, `Config`, `Plugin`, `Discovered`), so callers can enforce strict local-address egress rules without re-parsing config layers.

## Usage

```rust
use toshi_providers::{parse_ref, resolve, shipped_provider, shipped_providers};

let openai = shipped_provider("openai").expect("shipped openai provider");
assert!(openai.catalog_endpoint.is_some());

let parsed = parse_ref("openai/gpt-5.4").expect("valid ref");
assert_eq!(parsed.provider, "openai");

let providers = shipped_providers().expect("shipped catalog parses");
let resolved = resolve(providers, "openai/gpt-5.4");
assert!(resolved.is_ok());
```

## Catalog Provenance

See [`catalog/models.SOURCE.md`](catalog/models.SOURCE.md) for the exact source cut, SHA-256 checksums, and selection rules for the bundled `catalog/models.json`.

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
