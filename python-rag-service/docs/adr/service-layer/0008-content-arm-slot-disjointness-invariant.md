# SL-0008 — At-most-one profile per output kind: validated at resolution time, RuntimeError at merge

```yaml
id: SL-0008
layer: service_layer
status: APPLIED
key_concepts: [validation, invariant, fail-fast, named-vectors, late-chunking, internal-bug]
rejected_alternatives:
  - "Allow multiple profiles per output kind and last-write-wins at merge"
  - "Make the merge a silent overwrite with a warning log"
  - "Defer validation to Qdrant's own conflict surface"
edges:
  relates_to: [SL-0006]
```

## Context

The vector stage's profile suite is a list of `VectorStrategyConfig`s,
each producing one of three named-vector outputs in Qdrant:
`multivector`, `dense_vector`, or `sparse_vector`. The
content-embedding arm has two execution branches:

- **Standard branch.** Non-`transformers` profiles ride a single
  `embed_content_batch` call per batch — the enricher writes every
  profile's output into the right slot of a `NamedVectors` envelope.
- **Late-chunking branch.** A `transformers`-provider profile rides
  the `late_chunk_batch` path — one forward pass per eligible seed,
  emitting a `dense_vector` slot only.

When both branches run for the same batch, the merge has to produce
one `UnitContentEmbedding` per unit by grafting the late branch's
dense vector into the standard branch's envelope. If both branches
populate the same slot for the same unit, the merge has no
well-defined choice.

The resolution layer already runs
`validate_at_most_one_profile_per_output_kind` over the profile
suite at config-resolution time. That validator rejects the
ill-formed configuration before any workflow runs.

## Decision

Slot disjointness is a **resolution-time invariant**, not a
runtime-detected condition.
`validate_at_most_one_profile_per_output_kind` is the canonical
gate; a profile suite that names two `dense_vector`-producing
profiles is rejected with a clear error before the workflow is
enqueued.

`_merge_content_embeddings` (the per-batch merge in `workflows.py`)
asserts the invariant defensively. If it sees a unit whose
`standard.vectors.dense_vector` and `late.vectors.dense_vector` are
both non-`None`, it raises `RuntimeError` — explicitly framed as an
*internal bug*, not a config error. The resolution validator should
have prevented arrival at this point; reaching it means the
invariant slipped through.

The merge additionally tolerates one-sided cases:

- A unit appearing only in `standard` (no late branch ran, or seed
  was excluded from the late branch): emitted as-is.
- A unit appearing only in `late` (the suite contains *only* a
  late-chunking profile, no standard ones): emitted as-is.

## Consequences

- The error surface for an over-configured profile suite is the
  resolution layer, not a workflow body deep in the queue. Operators
  see the failure synchronously on submit, not from a worker log
  three minutes later.
- The merge's `RuntimeError` is the loud-and-fast fallback. A user
  cannot construct a profile suite that reaches the merge with a
  collision; if it ever does, the resolution-time check has drifted
  and that's what needs fixing — not the merge logic.
- The pattern generalises: resolution-time validators are the
  canonical place for cross-profile invariants. A merge-time guard
  is a tripwire that flags validator regressions, not a user-facing
  contract.
