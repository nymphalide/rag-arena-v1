# CORE-0002 — Inference profiles are a two-axis taxonomy; `output_kind` is a field, not a class split

```yaml
id: CORE-0002
layer: core
status: APPLIED
key_concepts: [taxonomy, strategy-pattern, discriminated-union, profile, pydantic, hexagonal]
rejected_alternatives:
  - "One profile class per concrete (provider, task, output_kind) triple"
  - "Two flat unions (VectorProfile, GenerationProfile) without the network/in-process split"
  - "Discriminate on `provider` instead of execution boundary"
edges:
  relates_to: [CORE-0003, ADR-0010, ADR-0012]
```

## Context

Inference models in this project span two qualitatively different
execution worlds: **Network** providers (Ollama, OpenAI, Anthropic —
even a locally-running Ollama daemon counts, because we cross an
HTTP boundary to reach it) and **InProcess** providers (fastembed,
transformers, huggingface — model weights load into our Python
process). Each world has its own subsystem in the infrastructure
layer: `ProviderGateway` for network sockets, `ModelFactory` +
`TensorEngine` for in-process model lifecycle.

Each world is independently relevant to two task families: vector
embedding (drives retrieval) and text generation (drives QuOTE,
routing, answers). That gives four corners:

| | Vector | Generation |
|---|---|---|
| Network | `NetworkVectorProfile` | `NetworkGenerationProfile` |
| InProcess | `InProcessVectorProfile` | `InProcessGenerationProfile` |

The four classes have genuinely different field sets:
`max_concurrent_requests` and `base_url` for network;
`max_threads`, `device_override`, `dtype` for in-process. A
"unified profile" would have to carry every field as Optional and
mean nothing for half of them. The four-corner split is the shape
the data already has.

Vector profiles additionally vary along a *third* axis — the shape
of vector they produce (multivector / dense / sparse). This axis
does **not** justify a class split: all three shapes are emitted by
the same execution boundary in the same way; only Qdrant routing
cares about the difference, and Qdrant routing is a small lookup
table. Encoding it as a class would multiply the surface 4 × 3 = 12
without any field-shape benefit.

## Decision

Two axes drive class identity; the third axis is a field.

- **Class taxonomy** (axes 1 + 2): four concrete profile classes,
  one per (task family × execution boundary). The `type` Literal on
  each is the Pydantic discriminator (`"network_vector"`,
  `"in_process_vector"`, `"network_generation"`,
  `"in_process_generation"`). NER and other narrow tasks introduce
  their own discriminated members in `task_configs.py` rather than
  joining this taxonomy.
- **Domain aliases**: `VectorStrategyConfig = Union[NetworkVectorProfile,
  InProcessVectorProfile]` and `GenerationStrategyConfig = Union[
  NetworkGenerationProfile, InProcessGenerationProfile]`. These are
  the symbols call sites depend on; the discriminated union routes
  validation to the correct concrete class on deserialisation.
- **Output kind as a field**: `BaseVectorProfile.output_kind:
  VectorOutputKind` ∈ `{MULTIVECTOR, DENSE, SPARSE}`. The mapping
  from `VectorOutputKind` to the `NamedVectors` slot name is the
  table `VECTOR_FIELD_FOR_KIND` (in `inference/vectors.py`).

The "Strategy" in the alias name is the Strategy Pattern: at any
given call site, the polymorphic union represents the choice of
execution strategy. Each variant is consumed by exactly one
infrastructure component (see README for the dispatch map).

## Consequences

- The class taxonomy mirrors infrastructure ownership. A profile's
  type tells you, structurally, which subsystem will execute it:
  `Network*` → `ProviderGateway`; `InProcess*` → `ModelFactory` +
  `TensorEngine`. `InferenceService` is the Facade that hides this
  dispatch from service-layer code.
- Adding a new (provider, task) combination is the well-understood
  shape: declare a new field on the concrete class. Adding a new
  *output_kind* is a single new enum member plus a row in
  `VECTOR_FIELD_FOR_KIND` and a slot on `NamedVectors`.
- The discriminator-based unions deserialise cleanly from YAML
  catalogs and `.env`. A misspelled `type` is a validation error at
  config load, not a runtime crash.
- The `provider` string remains a *field*, not a discriminator. Many
  providers can share an execution boundary; the field carries the
  vendor identity for the gateway/factory to route on at execution
  time. See ADR-0010 for the network-vendor specifics.
