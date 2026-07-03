# PROV-0001 — Reranker gateway binds its profile per call, not at construction

```yaml
id: PROV-0001
layer: providers
status: APPLIED
key_concepts: [reranker, gateway, lifecycle, cache_key, tensor-engine]
rejected_alternatives:
  - "Bind one reranker profile at construction (NerGateway-style eager binding)"
  - "Construct one gateway per reranker profile in the container"
edges:
  relates_to: []
```

## Context
The reranker is the cross-encoder consumed by both the rerank stage and
the judge metrics layer, behind a `RerankerPort`. A single worker may
process retrieve_* workflows whose `RetrieverConfig` selects different
reranker profiles from the catalog, and the judge-circularity guard
(`RerankerSettingDriftError`) is an across-run uniformity check, not a
within-worker constraint — the worker itself must be able to load any
reranker the catalog publishes.

`NerGateway` resolves its `(cache_key, loader)` once at construction
from a single `NERProfile` injected by the container, because there is
exactly one NER model for the whole worker lifetime. The same shape on
the reranker side would either force one-gateway-per-profile in the
container (lifecycle proliferation) or freeze the worker to a single
reranker at boot.

## Decision
`RerankerGateway` takes only `tensor_engine` and `model_factory` at
construction. Every `rerank(query, candidates, profile)` call resolves
`cache_key, loader = model_factory.build_reranking(profile)` itself,
fetches the model via `tensor_engine.get_model(cache_key, loader)`,
and picks a per-`cache_key` semaphore from a dict keyed by the same
cache_key.

The container declares exactly one `RerankerGateway` Singleton; it
serves every reranker profile that flows through the worker.

## Consequences
- Any number of reranker profiles can be served by one gateway over
  the worker's life. The catalog grows without container churn.
- The TensorEngine sees rerankers under the same `(provider, model,
  device)` cache_key shape used by embedding and NER models, so the
  existing `release_models_not_in` keep-set machinery works without
  reranker-aware special-casing.
- Per-call dispatch cost is one dict lookup (`_semaphores`) and one
  call into `build_reranking` (cheap: only assembles a closure). The
  closure body — the actual `CrossEncoder(...)` load — runs only on
  TensorEngine cache miss.
- Cost owned: profile-validation errors that NerGateway catches at
  worker boot now surface on the first rerank call. Acceptable: the
  catalog (`config/catalog/rerankers.py`) is the validation seam,
  loaded at boot by the resolution layer; an unknown reranker name
  raises at resolve time, not in the gateway.
