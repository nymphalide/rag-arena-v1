# SL-0005 — Workflow inputs cross the producer/consumer boundary as JSON, not pickle

```yaml
id: SL-0005
layer: service_layer
status: APPLIED
key_concepts: [serialization, dbos, rolling-deploy, version-skew, observability]
rejected_alternatives:
  - "Pass Pydantic instances directly across enqueue (DBOS accepts arbitrary picklable objects)"
  - "Custom binary protocol tuned for the ingestion shape"
edges:
  relates_to: [SL-0002, SL-0004]
```

## Context

DBOS will carry arbitrary picklable objects across the queue boundary;
the workflow inputs are persisted in its system database and replayed
on recovery. The ingestion stage's typed parameter objects (Fowler,
Introduce Parameter Object) are `pydantic.BaseModel` subclasses
(`LawunitConfig`, `VectorConfig`, `GraphConfig`, `RunConfig`,
`SharedConfig`); both pickle and JSON-via-`model_dump` are available
to us.

Three pressures favour JSON over pickle:

1. **Rolling-deploy version skew.** A workflow enqueued by a producer
   running version *N* may be picked up by a worker running version
   *N+1* (or vice versa). Pickled Pydantic instances embed class
   identity; a renamed or moved class breaks deserialisation. JSON
   dicts decode against whatever `BaseModel` the consuming workflow
   names — same-shape parameter objects survive refactors that
   wouldn't survive pickle.

2. **DBOS UI rendering.** The DBOS system database exposes workflow
   inputs in its admin UI. JSON-dict inputs render legibly; pickled
   blobs do not.

3. **Framework-agnostic producer.** `invoke.py` is the driving port
   imported by the CLI, FastAPI routes, and scripts. Keeping its
   payload shape JSON-only means a future non-Python producer (a Go
   service, a webhook) could enqueue the same workflows without
   needing to speak Python's pickle format.

## Decision

The producer/consumer boundary carries JSON-serialisable dicts only.
`payloads.py` owns both halves:

- `encode_config(model)` → `model.model_dump(mode="json",
  exclude_none=True)`. `mode="json"` emits enums, decimals, datetimes
  as JSON-safe primitives; `exclude_none=True` keeps persisted inputs
  compact.
- `decode_config(model_cls, payload)` → `model_cls.model_validate(
  payload)`. Workflow bodies call this once per declared parameter at
  their first lines; validation errors raise
  `pydantic.ValidationError` before any step runs.

Workflow signatures type their parameters as `Dict[str, Any]`, not as
the Pydantic class. The boundary is the dict; the typed object is
local to the body. Lists of primitive scalars (`unit_ids: List[str]`)
cross as themselves.

## Consequences

- Rolling deploys are safe as long as the on-the-wire shape is
  preserved (field name and JSON type). A renamed Pydantic class is
  invisible to the wire.
- The DBOS UI shows workflow inputs as readable JSON during ops
  investigations.
- The cost is one `decode_config` call per parameter at every
  workflow body's first lines, plus the corresponding `encode_config`
  in `invoke.py`. Trivial.
- The driving-port shape is portable. Adding a non-Python producer
  later is a small change at the call site, not a serialisation
  rework.
