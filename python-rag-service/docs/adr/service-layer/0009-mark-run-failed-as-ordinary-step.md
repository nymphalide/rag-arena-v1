# SL-0009 — `mark_run_failed` is an ordinary DBOS step, not a compensation function

```yaml
id: SL-0009
layer: service_layer
status: APPLIED
key_concepts: [compensation, failure-handling, dbos, prefect-supersession, defensive-swallow]
rejected_alternatives:
  - "Keep mark_run_failed as a plain function in a separate compensation.py module"
  - "Move it onto a teardown handler outside the workflow"
  - "Let the workflow's except block do the Postgres write inline"
edges:
  relates_to: [SL-0003]
  supersedes_local_history: "Prefect-era compensation.py mark_run_failed"
```

## Context

In the Prefect-era code, `mark_run_failed` lived in a separate
`compensation.py` module as a plain function, not as a Prefect
`@task`. The reason was concrete: running a `@task` from inside a
failing flow's `except` block tripped a Prefect-engine failure mode
in which the engine's HTTP client tore down mid-teardown, raising a
secondary exception that masked the original ingestion failure.

That failure mode does not exist under DBOS. A step failure inside a
workflow does not tear the engine down; a step invocation from inside
a workflow body's `except` clause is supported and ordinary. The
Prefect-era exception that justified the `compensation.py` carve-out
is gone.

## Decision

`mark_run_failed` moves to `VectorSteps` as an ordinary `@DBOS.step`,
sitting alongside the other cache-record-write steps it logically
peers with (`start_cache_record`, `mark_arm_completed`,
`complete_cache_record`). Workflow bodies call it from their `except`
clause:

```python
try:
    ...arm execution...
    await bundle.vectors.complete_cache_record(cache_key, unit_count=len(units))
except Exception:
    await bundle.vectors.mark_run_failed(cache_key)
    raise
```

The body's defensive log-and-swallow on the compensation write is
preserved:

```python
try:
    async with await self._uow_factory() as uow:
        await uow.cache_records.fail_run(cache_key)
        await uow.commit()
except Exception as comp_err:  # noqa: BLE001
    logger.error("Compensation write failed ...")
```

A compensation-write failure must not mask the original ingestion
exception the workflow is about to re-raise. Logging the secondary
error and swallowing it preserves the primary failure as the workflow
exit cause. The `noqa: BLE001` is justified by this contract.

`compensation.py` is deleted.

## Consequences

- The cache-record write surface is uniform: every cache-record
  lifecycle write is a step method on `VectorSteps`, decorated for
  retries per SL-0003, and reached the same way (`bundle.vectors.<step>`).
- The exception-masking risk is closed by the defensive swallow,
  which is local to one method and documented by reference to this
  ADR.
- This decision is local to the DBOS migration. It is not a general
  rule that compensations must always be ordinary steps — under a
  different orchestrator with a different failure model the
  carve-out could be the right answer again. The rule is "let the
  orchestrator's failure model decide," and DBOS's model permits
  the simpler shape.
