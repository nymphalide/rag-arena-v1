# PERS-0001 — Query-target labels are recipe-independent, with first-writer provenance

```yaml
id: PERS-0001
layer: persistence
status: APPLIED
key_concepts: [labels, provenance, idempotency, trec-graded, retrieval]
rejected_alternatives:
  - "Per-recipe labels (composite PK includes recipe_name): one label per (query, target, recipe)"
  - "Per-workflow labels: append-only history with workflow_id in the PK"
edges:
  relates_to: []
```

## Context
The retrieval stage writes relevance labels as a side effect of
`retrieve_*` workflows when the caller supplies a `target_unit_id`.
Two questions sit at the schema boundary: (1) what *is* a label —
the truth about a (query, target) pair, or the truth about one
recipe's run? (2) what role do `workflow_id` and `recipe_name` play
on the row — primary-key components, or provenance?

The label is consumed downstream by future convex-combination
fusion training (Bruch et al. 2023): the trainer needs ground-truth
(query, target, relevance) tuples that are *about the corpus*, not
about a particular retrieval recipe. A recipe is the thing being
evaluated against labels; making the label recipe-keyed would make
evaluation circular.

The MVP writes only `relevance=1` (the operator surfaced a target
they consider relevant). A future human-labelling pass may add 0
and 2 (TREC graded scale).

## Decision
`QueryTargetLabel` has composite PK `(normalized_query,
target_unit_id)`. `relevance: int` (default 1) carries the graded
scale.

`workflow_id` and `recipe_name` are stored as **first-writer
provenance**: the workflow id and recipe that first surfaced and
labelled the pair. They are non-key columns; subsequent writes for
the same pair are `ON CONFLICT DO NOTHING` noops that preserve the
original provenance.

`raw_query` is stored alongside `normalized_query` so labels survive
normalization-rule evolution — the normalized form is re-derivable
from the raw one, but the raw form can't be re-derived from the
normalized one.

`created_at` is server-default `now()`.

## Consequences
- One label per (query, target) regardless of how many recipes
  surface it, regardless of how many times it is re-surfaced. The
  downstream trainer joins by the pair, not by the recipe.
- Idempotent writes under DBOS step replay: `pg_insert(...).
  on_conflict_do_nothing(index_elements=["normalized_query",
  "target_unit_id"])` makes retries silent noops.
- Provenance is honest about its scope: `recipe_name` on a label
  tells you which recipe was the *first* to surface this pair, not
  which recipe believes it relevant. A future "label history" view
  would be a separate append-only table; the current shape doesn't
  prevent that.
- Graded relevance is available now without a schema migration:
  callers who later pass `relevance=2` write through to the same
  row when it doesn't yet exist, and remain a noop afterwards. The
  upgrade path to mutable graded labels (overwrite on higher
  relevance, e.g.) is a localized change to `record_label`.
- Schema lands automatically: `QueryTargetLabel` inherits the
  shared `Base`, so `_bootstrap_schemas` picks it up at worker boot.
  No Alembic.
