# SL-0007 — VRAM eviction runs at `full_ingest` phase boundaries; standalone workflows stay resident

```yaml
id: SL-0007
layer: service_layer
status: APPLIED
key_concepts: [vram, gpu, model-lifecycle, eviction, long-running-worker]
rejected_alternatives:
  - "Self-evict at the end of every child workflow"
  - "Reference-count models per active workflow"
  - "Stay resident forever (no eviction at all)"
edges:
  relates_to: [SL-0006]
```

## Context

The worker process is long-running (DBOS-managed) and serves many
workflow invocations over its lifetime. Two model families are
GPU-resident:

- Graph-stage models: NER (`GLiNER`), and the dense embedder for
  concept resolution when an in-process profile is configured.
- Vector-stage models: the late-chunking transformers model (when a
  late-chunking profile is in the suite), the standard dense /
  multivector / sparse embedders, and the QuOTE generation model.

These do not share weights. After the graph stage of a `full_ingest`
run completes, none of its models will be touched by the subsequent
vector stage in the same run. Leaving them resident wastes VRAM and
risks OOM on the next stage's model load.

Standalone child workflows (`ingest_graph` and `ingest_vectors`
invoked outside `full_ingest`) face a different shape: a follow-up
invocation of the same stage is the common case, not the exception.
Evicting at the end of every standalone workflow would re-load the
same models from disk on the very next request.

## Decision

VRAM eviction runs **only inside `full_ingest`**, at two phase
boundaries:

- **Boundary 1 — graph → vector.** After `ingest_graph` returns,
  `lifecycle.release_models_not_in(set())` is called. Empty keep-set:
  vector stage does not reuse any graph-stage model.
- **Boundary 2 — end of run.** After `ingest_vectors` returns,
  another `release_models_not_in(set())`. Empty keep-set: nothing
  resident is expected to outlive the run from this orchestrator's
  perspective.

Standalone child workflows do not self-evict. The canonical default
for long-running ML worker processes is "stay resident; evict at
explicit pressure points." Pressure points are operator-controlled
(restart the worker, call an eviction admin step) or composition-
controlled (`full_ingest`'s phase boundaries).

The eviction step is provided by the inference-lifecycle stage's
`lifecycle` collaborator, reached via the `WorkerBundle` (the
cross-stage bundle bound separately from `IngestionBundle`; see
SL-0004's `_worker_bundle` slot).

## Consequences

- A `full_ingest` run frees graph-stage VRAM before the vector stage
  begins, eliminating the worst overlap window.
- Standalone re-runs of `ingest_vectors` or `ingest_graph` against
  warm models are cheap — no cold-start re-load between calls.
- The keep-set parameter is a forward affordance: when a future
  scheduling change wants partial retention (e.g. keep the dense
  embedder across the boundary because graph and vectors share it
  under a specific config), the call site passes a non-empty set.
- Operators retain explicit eviction control via admin tooling and
  worker restart. This ADR makes the *default* path tractable; it
  does not foreclose on more aggressive eviction shapes if memory
  pressure ever forces them.
