# SL-0006 — `full_ingest` runs lawunits → graph → vectors, sequentially

```yaml
id: SL-0006
layer: service_layer
status: APPLIED
key_concepts: [orchestration, late-chunking, gpu, sequential, dependency-order]
rejected_alternatives:
  - "Run graph and vectors in parallel"
  - "Run vectors before graph (the original migration-plan ordering)"
  - "Run graph and vectors concurrently with a GPU-arbitration mutex"
edges:
  blocks: [SL-0007]
  relates_to: [SL-0004]
```

## Context

`full_ingest` composes the three child workflows of the ingestion
stage. Two ordering constraints are non-negotiable:

1. **Lawunits must run first.** Both downstream stages take a
   `unit_ids: List[str]` input — the IDs produced by the lawunit
   upsert. Without lawunits, there is nothing to embed and nothing to
   build a graph from.

2. **Graph must run before vectors when a late-chunking vector
   profile is in the suite.** The late-chunking recipe walks the
   graph for each seed unit (ancestors, descendants, references) to
   compose its macro-text. A `transformers`-provider profile in the
   vector suite implies `LateChunker` is invoked, which calls
   `Walks.walk(seed_id, walk_spec)`. If the graph is empty,
   `walk` raises `SeedNotInGraphError` — a structural failure, not a
   per-seed skip.

A standalone `ingest_vectors` invocation against a database whose
graph has never been built (and that requests a late-chunking
profile) is allowed to fail loudly: that combination is a
configuration error caught at the first walk. Within `full_ingest`,
the reorder removes the failure mode entirely.

## Decision

`full_ingest` runs three child workflows in sequence:

```
ingest_lawunits  →  ingest_graph  →  ingest_vectors
```

Sequential, not parallel. The worker has one GPU, and both vector and
graph stages are GPU-bound (late-chunking forward passes on the
vector side; the dense embedder for concept resolution on the graph
side, when an in-process profile is configured). Sequential is also
the lower-memory-pressure choice — only one stage's models are
resident at a time, which makes the VRAM eviction story (SL-0007)
tractable.

DBOS supports workflow-from-workflow invocation: calling another
`@DBOS.workflow` function directly from a workflow body runs it as a
child workflow with its own checkpointing lineage on the same event
loop. `full_ingest` uses this — no `enqueue_async` indirection from
inside, just direct `await ingest_lawunits(...)`,
`await ingest_graph(...)`, `await ingest_vectors(...)`.

Fresh-corpus implies all vector arms run: regen + content + q-embed.
`full_ingest` does not expose arm-suppression knobs; the per-arm
elision logic lives in `ingest_vectors`'s `resolve_arm_plan` and is
relevant only to non-fresh re-runs.

## Consequences

- Late-chunking is safe inside `full_ingest`: the graph it walks is
  the one this run just built.
- The single-GPU sequencing is honest. A future multi-GPU worker
  could parallelise — but that change wants its own ADR and its own
  VRAM strategy.
- Standalone `ingest_vectors` against a never-graphed database fails
  loudly when a late-chunking profile is in the suite. The reorder
  fixes the supported path (`full_ingest`); the unsupported path
  remains a clear error rather than a silent degradation.
- The ordering creates two phase boundaries (graph→vector,
  end-of-run) at which VRAM eviction runs — see SL-0007.
