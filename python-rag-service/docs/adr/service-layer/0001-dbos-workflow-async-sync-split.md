# SL-0001 — Class step methods are `async`, module-level steps are `def`

```yaml
id: SL-0001
layer: service_layer
status: APPLIED
key_concepts: [dbos, async, workflow, step, migration-deviation]
rejected_alternatives:
  - "Keep ingestion synchronous end-to-end per the original migration plan phrasing"
  - "Make module-level steps async too for uniformity, even though they do only sync I/O"
edges:
  blocks: [SL-0002, SL-0004]
  relates_to: [SL-0003]
```

## Context

The class-bound step methods on `LawunitSteps`, `VectorSteps`, and
`GraphSteps` reach `async` adapters: `asyncpg` (Postgres), the async
Qdrant client, the async Neo4j driver, and the async inference
gateways. Module-level steps — `validate_manifest`, `load_ontology`,
`parse_lawunit_files` — do only synchronous filesystem reads and pure
parsing; they have no async surface to await.

The Prefect-era migration plan phrased the ingestion stage as
"synchronous." That phrasing was written before the async-adapter
constraint was confronted head-on. Under DBOS, the only way for a step
to reach an async adapter is to `await` it, which forces the step
itself to be `async def`. The original phrasing is therefore
inoperable for the class steps.

## Decision

Class step methods are `async def`. Module-level steps are plain `def`.
The mixed shape is honest: each method declares the I/O paradigm it
actually uses, not the one the plan abstracted to.

Workflow bodies (`@DBOS.workflow`) are `async def` because they await
the class step methods. The `submit_*` driving-port functions in
`invoke.py` use `client.enqueue_async`, not `enqueue`, to match.

This is a knowing deviation from `MIGRATION_PLAN.md`'s
"ingestion is synchronous" phrasing [verify: file currently lists this
sentence]. DBOS supports `async` workflows and `async` steps as
first-class citizens — the only consequence of the mix is the
`enqueue_async` choice at the producer.

## Consequences

- A step's signature reflects what its body does. No spurious `async`
  on filesystem-only steps; no spurious sync wrappers around async
  adapter calls.
- `client.enqueue_async` (not `enqueue`) is the canonical producer
  call in `invoke.py` for every ingestion workflow.
- Future steps follow the same rule: `async def` only if the body
  awaits something; `def` otherwise.
- `MIGRATION_PLAN.md`'s synchronous phrasing is superseded for the
  ingestion stage; other stages adopting the same shape should cite
  this ADR rather than the migration plan.
