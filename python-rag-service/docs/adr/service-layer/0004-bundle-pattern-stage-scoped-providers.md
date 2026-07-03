# SL-0004 — Stage-scoped step providers are composed into a frozen bundle, bound once at worker boot

```yaml
id: SL-0004
layer: service_layer
status: APPLIED
key_concepts: [bundle, dbos, composition-root, idempotent-binding, module-level-workflows]
rejected_alternatives:
  - "Workflow body looks up step classes from a service locator at call time"
  - "Pass the step classes in through workflow signatures"
  - "One global `IngestionBundle` constructed at import time"
  - "Per-workflow binding (each workflow accepts its own bundle slot)"
edges:
  blocks: []
  relates_to: [SL-0001, SL-0002]
```

## Context

Two DBOS facts shape the wiring:

1. `DBOSClient.enqueue` can only target module-level workflow
   functions. It cannot enqueue methods bound to a class instance.
   The workflow bodies must therefore be module-level `async def`s
   decorated with `@DBOS.workflow`.

2. Those module-level workflow bodies need the configured-instance
   step classes (SL-0002), whose `__init__`s receive live adapters
   from the composition root.

A module-level function and an instance-bound dependency graph have
to meet somewhere. The choices are: (a) the workflow body looks up
the step class at call time (service-locator anti-pattern), (b) the
step classes are passed in through the workflow signature (forces
non-serialisable objects through the call edge, breaking SL-0002), or
(c) a single binding act at process boot installs the step classes
on a module-private slot, after which workflow bodies reach them by
attribute access.

## Decision

A frozen dataclass `IngestionBundle` carries the three step-class
instances (`lawunits`, `vectors`, `graph`). At worker boot, the
composition root in `entrypoints/worker.py` constructs the three step
classes from the resolved `LocalComputeContainer`, packs them into an
`IngestionBundle`, and calls `bind_bundle(bundle)` on
`service_layer/orchestrators/ingestion/workflows.py`. That setter
populates the module-private `_bundle` slot.

The setter is **idempotent-guarded**: a second call raises
`RuntimeError` rather than silently swapping the bundle. Re-binding
while workflows are registered would risk swapping an active bundle
out from under in-flight workflows; the explicit failure is the
correct shape.

Workflows reach step methods via `_bundle.lawunits.<step>`,
`_bundle.vectors.<step>`, `_bundle.graph.<step>`. They assert the
bundle is bound at the top of their body and unbind nothing.

The `full_ingest` workflow additionally needs cross-stage
collaborators (the inference-lifecycle stage's eviction step at phase
boundaries — see SL-0007). A second slot `_worker_bundle` holds the
top-level `WorkerBundle`; same idempotency guard.

The bundle is `dataclass(frozen=True)`. Composition is a one-time act
at process boot; accidental mutation would silently invalidate the
binding held by the workflows module.

## Consequences

- The producer/consumer separation is preserved: `invoke.py` (driving
  port) calls `enqueue_async` on module-level workflow names; the
  consumer worker process owns adapter wiring.
- Architecture tests `DBOS-d` and `DBOS-e` [verify: names in
  `tests/architecture/test_dbos_orchestration.py`] pin the rules —
  `_bundle` is read only inside `@DBOS.workflow` bodies and the
  `bind_bundle` setter; a second `bind_bundle` call raises.
- Each stage owns its own bundle module-side. Retrieval (when it
  lands) introduces its own `RetrievalBundle` and `_bundle` slot in
  its own workflows module; the pattern composes per stage without
  shared mutable state.
- The `IngestionBundle` fields are named for the verb domain they own
  (`lawunits`, `vectors`, `graph`), not for the step-class type names
  (`LawunitSteps`, `VectorSteps`, `GraphSteps`). The workflow body
  reads as `bundle.vectors.embed_content(...)`, which is closer to
  the operation than the type would have been.
