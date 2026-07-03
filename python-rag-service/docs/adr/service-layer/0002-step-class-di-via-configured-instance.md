# SL-0002 — DBOS step classes receive adapters via `DBOSConfiguredInstance`; step signatures take data only

```yaml
id: SL-0002
layer: service_layer
status: APPLIED
key_concepts: [dependency-injection, dbos, configured-instance, workflow-recovery, port-adapter]
rejected_alternatives:
  - "Pass live Protocol-typed adapters through workflow/step signatures"
  - "Module-level globals for adapter handles, set at boot"
  - "Resolve adapters from a service locator inside each step body"
edges:
  blocks: [SL-0004]
  relates_to: [SL-0001, ADR-0003, ADR-0012]
  amends: []
```

## Context

DBOS persists workflow inputs and step outputs to its system database
on each call. On recovery, a workflow body re-executes from a
different process — possibly a different worker host — replaying its
inputs and resuming from the last completed step's checkpointed
output. Anything serialised through the call edge must therefore
round-trip through JSON: live Protocol-typed adapter objects cannot.

The step classes need their adapters somewhere. The available shapes
are: (a) pass adapters through method signatures, (b) module-level
globals, (c) bind them on `self`. Only (c) survives the recovery edge:
the worker process that resumes a workflow constructs its step
classes at boot from the resolved `LocalComputeContainer`, and the
adapter handles live on those instances, never on the wire.

ADR-0012 places driven-adapter contracts in `core/ports/` as PEP 544
`Protocol`s. The step classes type their `__init__` parameters against
those ports; the worker composition root binds concrete adapters that
satisfy them.

## Decision

Each step class subclasses `DBOSConfiguredInstance` with a stage-scoped
`config_name` (`"ingestion.lawunits"`, `"ingestion.vectors"`,
`"ingestion.graph"`). Its `__init__` lists the literal ports/operations
its step methods touch — nothing speculative, nothing unused. Step
method signatures take **data only**: JSON-roundtrippable Pydantic
models, primitives, and lists thereof. They reach adapters through
`self`.

Adapter wiring is the worker entrypoint's job. The composition root
constructs the three step classes from the resolved compute container,
packs them into an `IngestionBundle` (see SL-0004), and binds that
bundle to the workflows module.

The `config_name` strings are stage-scoped (`ingestion.*`). Retrieval
and other future stages use their own prefixes and cannot collide.

## Consequences

- Workflow recovery is safe by construction: the call edge carries
  only serialisable data, and adapter handles are reconstituted by
  the new worker's composition root, not by deserialisation.
- `GraphSteps` has no `uow_factory`: nothing in the current graph
  workflow shape reads or writes Postgres, so the field would be dead
  state. When a future graph step needs Postgres, the field is added
  then. Honest signatures over future-proof ones.
- Architecture test `DBOS-a` [verify: name in `tests/architecture/
  test_dbos_orchestration.py`] pins both halves: step signatures take
  data only; adapters live on `self`.
- This ADR is the DBOS-era analogue of ADR-0009 (which described the
  Prefect-era SYS-1 DI rules). ADR-0009 is stale and needs supersession
  separately; this ADR does not attempt that rewrite.
- LAW-8's UoW rule (ADR-0003) flows through unchanged: `uow_factory`
  is the bound dependency; each `async with await self._uow_factory()
  as uow:` opens a fresh per-operation session.
