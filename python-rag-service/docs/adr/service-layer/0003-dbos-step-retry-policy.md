# SL-0003 — DBOS step retries are opt-in: writes and model calls retry, pure reads do not

```yaml
id: SL-0003
layer: service_layer
status: APPLIED
key_concepts: [retries, idempotency, backoff, dbos, fail-fast]
rejected_alternatives:
  - "Default-on retries for every step"
  - "Default-off everywhere (workflow body handles all retry shaping)"
  - "Per-call retry configuration threaded through method signatures"
edges:
  relates_to: [SL-0001, SL-0009]
```

## Context

DBOS step retries are opt-in: a `@DBOS.step()` with no arguments has
`retries_allowed=False`. The ingestion stage crosses three unreliable
boundaries — Postgres writes, Qdrant upserts, and model invocations
(in-process and network) — that benefit from automatic retry. Pure
reads (`consult_cache_record`, `collection_exists`) do not: their
failure is meaningful to the surrounding workflow's control flow,
which decides whether to proceed, branch, or abort.

The Prefect-era code expressed retry shapes as `retry_delay_seconds`
lists (geometric-ish). DBOS expresses the same shape declaratively
as `interval_seconds` + `backoff_rate` + `max_attempts`.

## Decision

Retries are opt-in per step. The convention:

- **Pure reads — no retries.** `consult_cache_record`,
  `collection_exists`. `@DBOS.step()` only.
- **Postgres / Qdrant writes — retry with the standard shape.**
  `@DBOS.step(retries_allowed=True, max_attempts=3, interval_seconds=2.0,
  backoff_rate=2.0)`. Doubling backoff up to three attempts.
- **Model calls (embed, generate, extract) — fewer attempts, steeper
  backoff.** `@DBOS.step(retries_allowed=True, max_attempts=2,
  interval_seconds=2.0, backoff_rate=5.0)`. A model failing once is
  more likely to be a load condition than a transient network blip;
  retry once with a long pause, then surface.
- **Structural extraction (`extract_semantic_concepts`) — single
  attempt.** `max_attempts=1`. A GLiNER failure on a batch is not the
  kind of thing a retry helps; let it surface.

Steps that write must be replay-safe. The cache-record writes are
guarded by composite-PK `ON CONFLICT DO NOTHING` on the exclusions
table; the Postgres bulk-upsert is `ON CONFLICT DO UPDATE`; Qdrant
upserts use deterministic point IDs derived from `unit_id`. A retried
write is therefore a no-op or an idempotent replacement.

## Consequences

- A workflow's `except` clause sees only failures the retry policy
  was unable to absorb — meaningful errors, not transient noise.
- The retry shape lives on the decorator, not in workflow bodies.
  Workflow bodies read as straight-line orchestration.
- Steps that mutate state must justify replay safety in their
  docstring (e.g. composite PK + `ON CONFLICT`, deterministic IDs).
  A step that cannot be made replay-safe is a workflow-body concern,
  not a step.
- `mark_run_failed` is `retries_allowed=True, max_attempts=3` and
  additionally wraps its body in `try/except` to log-and-swallow on
  compensation failure (see SL-0009).
