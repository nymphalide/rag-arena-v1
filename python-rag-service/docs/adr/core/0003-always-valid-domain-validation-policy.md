# CORE-0003 — Domain models are always-valid; validation runs at the resolution boundary

```yaml
id: CORE-0003
layer: core
status: APPLIED
key_concepts: [always-valid, validation, khorikov, fail-fast, resolution-layer]
rejected_alternatives:
  - "Re-validate at every consumer (defence in depth)"
  - "Validate at the persistence boundary, not at resolution"
  - "Make validation opt-in via a flag on the model"
edges:
  relates_to: [CORE-0002, CORE-0004]
```

## Context

The project's domain types (vector strategy profiles, run configs,
ontology, manifest) are constructed at the edges of the system: from
catalog YAML, from CLI flags, from `.env`, from on-disk JSON. Once
constructed, they thread through the rest of the system as
parameters to step methods, workflow bodies, and pure operations.

The validation question is *where*. The two patterns in common use:

- **Defence-in-depth.** Every consumer re-validates. Safe but
  expensive and signal-deadening: a `ValueError` six layers deep is
  hard to relate back to the bad input.
- **Always-valid domain model** (Khorikov). Validation runs at the
  single boundary where the domain object is *constructed*. Once an
  instance exists, every downstream consumer treats it as valid. A
  downstream violation is a bug in construction, not a runtime
  concern.

The resolution layer (`rag_backend.resolution`) is the single
boundary. It composes leaf inputs (catalog lookups, driving-adapter
arguments) into typed configs and runs the validators that live in
`core/models/inference/validators.py`. The CLI and the API both go
through resolution before they reach service-layer code; nothing
constructs a `VectorStrategyConfig` outside resolution in normal
operation.

## Decision

Domain models in `core/models/` are **always-valid by construction**.
Once an instance exists, downstream consumers trust it.

Validation runs in two places:

1. **Pydantic field-level validators** on the model itself. These
   are cheap structural checks (e.g.
   `BaseVectorProfile._check`'s "DENSE/MULTIVECTOR requires
   `dimensions`"). They fire at every construction site, including
   tests that build minimal instances.
2. **Domain validators in `validators.py`**, called from the
   resolution layer's typed-config emission. These are cross-field
   or cross-profile rules:
   - `validate_profile_dimensions` — known-model dimensions match
     the model card.
   - `validate_graph_embedding_profile` — graph stage's embedding
     profile is `DENSE`.
   - `validate_at_most_one_profile_per_output_kind` — see SL-0008.
   - `validate_transformers_profile_max_tokens` — late-chunking
     guard requires `max_tokens`.

   `validate_profile()` is the single entry point: it runs every
   per-profile validator. New rules are added there.

Downstream of resolution — workflow bodies, step methods, persistence
adapters — do **not** re-validate. A violation arriving there is a
bug in resolution (or in the model's own field-level check).

## Consequences

- Errors surface at the resolution boundary, where the offending
  input is most legible (a YAML path, a CLI flag, an env var). A
  user gets the failure synchronously on submit, not deep in a
  worker log.
- Consumers can treat fields as guaranteed (e.g. "any
  `VectorStrategyConfig` whose `output_kind != SPARSE` has
  `dimensions: int`"). Code reads cleaner without defensive
  `assert`s.
- Adding a new cross-cutting invariant is a single-file change in
  `validators.py` plus a call from `validate_profile`. No drive-by
  edits across the codebase.
- The pattern depends on resolution being the only construction
  boundary in practice. Tests that build `VectorStrategyConfig`
  inline must build *valid* ones, or skip the domain check
  explicitly. The single-entry-point shape makes the skip impossible
  to do accidentally.
