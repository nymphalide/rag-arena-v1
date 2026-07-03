# CORE-0004 — Run configuration is a tree of frozen, stage-scoped parameter objects

```yaml
id: CORE-0004
layer: core
status: APPLIED
key_concepts: [parameter-object, data-clumps, hydra-structured-configs, frozen, run-scoped, khorikov]
rejected_alternatives:
  - "Pass a flat kwargs dict through `submit_*` and workflow bodies"
  - "One mega-config carrying every stage's parameters as a flat field list"
  - "Mutable configs that workflow bodies may patch in-flight"
  - "Pass each stage's fields as positional arguments to its submit function"
edges:
  relates_to: [CORE-0003, SL-0005]
```

## Context

A single ingestion run is parameterised by something between 10 and
30 values: lawunit batch size; the vector stage's profile suite plus
QuOTE config plus per-arm toggles plus optional walk_spec; the graph
stage's own embedding profile, clustering profile, and NER profile;
and run-scoped identifiers (`version_hash`, `cache_key`).

The naïve shape — pass these as flat kwargs or positional arguments
— is a classic data-clump (Fowler): the same group of values travels
together across many boundaries (`submit_*`, workflow body,
per-stage helpers). Every signature listing them is duplication; a
new parameter is a six-file change.

Hydra's structured-configs pattern frames the alternative: the
config is both the schema validation happens against and the carrier
the validated values travel in. Combined with Khorikov's always-valid
discipline (CORE-0003), this means: once a `RunConfig` instance
exists, every downstream consumer treats it as authoritative — no
re-parsing, no defaults filling, no schema drift.

## Decision

A run's configuration is a tree of five frozen Pydantic models:

```
RunConfig
├── lawunit:  LawunitConfig
├── vector:   VectorConfig
├── graph:    GraphConfig
└── shared:   SharedConfig
```

- **Per-stage configs** (`LawunitConfig`, `VectorConfig`,
  `GraphConfig`) own the parameters their stage *and only their
  stage* reads. The vector stage's profile suite and the graph
  stage's single dense embedding profile are different concerns; the
  graph stage does **not** read from `VectorConfig.profiles`. This
  independence is enforced by giving each stage its own typed slice.
- **`SharedConfig`** carries run-scoped identifiers that thread
  alongside every stage but don't belong inside any one stage:
  `version_hash` (emitted by the lawunit stage), `cache_key`
  (populated for repair flows). Declared as `Optional` so the
  transport shape is pinned in advance.
- **`RunConfig`** composes the four. It is the top-level parameter
  object the CLI hands to `submit_full_ingest`; individual stage
  commands receive the relevant slice (`run.vector` / `run.graph` /
  `run.lawunit`) paired with `run.shared`.

All five are `ConfigDict(frozen=True)`. A run's configuration does
not change after resolution; mutation would silently invalidate the
always-valid guarantee. Per-call data (unit_ids, collection_name)
flows alongside these models as ordinary arguments, not inside them.

## Consequences

- A new stage parameter is a one-line addition to its stage config.
  Signatures across `submit_*`, workflow bodies, and step methods
  are unchanged.
- The independence between stage configs is enforceable by reading:
  `GraphConfig` doesn't import `VectorConfig`'s profile type, so a
  cross-read can't accidentally compile. The split matches the way
  the stages actually run.
- Frozenness means workflow bodies can pass the same config object
  to multiple helpers without defensive copies.
- The shape is JSON-roundtrippable (SL-0005). Each `BaseModel`
  serialises with `model_dump(mode="json", exclude_none=True)` at
  the producer and `model_validate` at the consumer.
- `SharedConfig`'s `Optional` fields are deliberate: they document
  the transport shape, not "this field might be missing." A
  `version_hash` of `None` is meaningful (the lawunit stage hasn't
  run yet); the consuming workflow asserts presence at its top.
