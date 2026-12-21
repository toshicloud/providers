# Where `models.json` came from

`models.json` is one cut of models.dev's provider API, read once and committed, so a build or a test makes no
network call. Its model names, limits, costs and modalities come from that read, and so do the provider
addresses for entries that carry an `api` field; the 14 direct-wire provider addresses named at the end are
written here. The canonical snapshot lives at `catalog/models.json` and is compiled into `toshi-providers`
as `toshi_providers::SHIPPED`.

- Address: `https://models.dev/api.json`, read at 2026-11-30T06:32Z (6,901,408 bytes).
- sha256 of the response: `e5349f6479b5f97cc1e44bda2a4059f99f2c5656b66782e7f741319210d1b3d7`.
- sha256 of `catalog/models.json`: `3ec6435e5019da4bbc21fd983df1c77ae56d0f3d6038b3853b0dceb84031e502`
  (1,761,963 bytes).

## The selection rule

The source holds 327 providers. This cut includes every provider whose `api` is a plain `https://` endpoint
(excluding template URLs with `{...}` or `${...}` placeholders, `http://` addresses, and loopback or local
hosts), plus the 14 direct-wire providers listed below whose source entries omit `api`. For each included
provider, the cut keeps every model with no `type` field whose `release_date` is on or after 2025-11-01, in
the order of the response; if a provider has no models on or after 2025-11-01, all of its non-`type` models
are kept so no compatible provider is dropped. `type` is a model field (embedding, image, realtime), not a
provider field, and marks the kinds this catalog does not ship. A model keeps only `id`, `name`, `limit`,
`cost` and `modalities`. Providers that end up with zero models are dropped. That gives 307 providers and
6,921 models in all.

## The provider fields

A provider keeps `id`, `name`, `npm` (defaulting to `@ai-sdk/openai-compatible` when absent) and `api`, and
drops the source's `env` and `doc`. Every shipped provider carries its endpoint root, so the 14 direct-wire
providers whose source entries omit `api` take their documented official HTTPS API roots:

- `anthropic`: `https://api.anthropic.com`
- `openai`: `https://api.openai.com/v1`
- `google`: `https://generativelanguage.googleapis.com/v1beta`
- `groq`: `https://api.groq.com/openai/v1`
- `xai`: `https://api.x.ai/v1`
- `mistral`: `https://api.mistral.ai/v1`
- `togetherai`: `https://api.together.xyz/v1`
- `cerebras`: `https://api.cerebras.ai/v1`
- `perplexity`: `https://api.perplexity.ai`
- `cohere`: `https://api.cohere.ai/compatibility/v1`
- `deepinfra`: `https://api.deepinfra.com/v1/openai`
- `venice`: `https://api.venice.ai/api/v1`
- `vercel`: `https://ai-gateway.vercel.sh/v1`
- `aihubmix`: `https://aihubmix.com/v1`
