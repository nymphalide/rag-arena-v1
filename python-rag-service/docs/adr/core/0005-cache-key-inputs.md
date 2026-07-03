# CORE-0005 — Cache-key inputs: profile suite + QuOTE config + corpus version + optional walk_spec

```yaml
id: CORE-0005
layer: core
status: APPLIED
key_concepts: [content-addressing, cache-key, canonicalization, sha256, qdrant-collection]
rejected_alternatives:
  - "Include embedding-library package versions in the hash"
  - "Include random seeds (currently unset) in the hash"
  - "Hash a non-canonical JSON form and live with input-order sensitivity"
  - "Use the cache_key as opaque; do not derive it from any inputs"
edges:
  relates_to: [CORE-0002, CORE-0004, SL-0008]
```

## Context

The vector stage is content-addressed: the Qdrant collection that
holds a run's outputs is named for a deterministic hash of the
inputs that determine "what's in this collection." The hash is also
the row key for the cache-record table in Postgres. Two runs with
the same inputs share the same hash and the same collection; cache
elision relies on this.

Three pressures shape the input set:

1. **Correctness.** Any input that changes the *content* of the
   collection must participate. Different profile suites produce
   different points; different QuOTE configs produce different
   hypothetical questions; different corpus versions ingest
   different source text.
2. **Stability.** Equivalent runs must hash the same across machines
   and across time. Library-version churn shouldn't invalidate a
   collection that the user knows produces the same outputs.
3. **Forward compatibility.** Adding a new optional parameter to the
   schema must not invalidate hashes that didn't use it.

## Decision

### Inputs that participate

- **Profile suite.** Each `VectorStrategyConfig` in full, serialised
  with `model_dump(mode="json", exclude_none=True)`, then sorted by
  `(output_kind, model)` before serialisation so list-order doesn't
  affect the hash.
- **QuOTE config.** Full `model_dump`, same options.
- **Corpus version hash.** The `version_hash` field from the
  validated manifest. Captures "what corpus snapshot was this run
  against."
- **Walk spec, when present.** Only set for late-chunking runs.
  When omitted (the default), the canonical payload is byte-identical
  to the three-input form — runs that pre-date the parameter still
  hash to the same value they always did.

The serialised payload is `json.dumps(..., sort_keys=True,
separators=(",", ":"))`, then SHA-256, then `.hexdigest()`. 64
characters; deterministic across Python versions and across machines.

### Inputs that do NOT participate

- **Embedding library versions** (fastembed, transformers, etc.).
  Captured implicitly by the model identifier inside each profile:
  if a model's outputs change, the model name change (or a profile
  field change) reflects that. Pinning library versions would
  invalidate caches on routine dependency upgrades for no
  correctness gain.
- **Random seeds.** Not currently set anywhere. If QuOTE or any
  other stage starts seeding, the seed value belongs **inside the
  task config**, not as a separate hash input — which means it
  participates automatically through the existing inputs.

## Consequences

- The hash is the canonical identity for a collection. Adjacent
  code uses it as the collection-name suffix (truncated to 12
  chars) and as the cache-record row key.
- `exclude_none=True` means adding a new optional field to a profile
  schema does not invalidate hashes that didn't use it. Field
  additions are backward-compatible by default; the breaking case
  (a new *required* field) requires a hash-version bump, which is a
  deliberate separate decision.
- The "library versions excluded" choice has a known trade-off: a
  library update that silently changes a model's tokenisation or
  output normalisation would not invalidate the cache. The bet is
  that such changes are rare and the cost of noisy invalidation on
  every dependency bump is higher than the cost of one-off manual
  invalidation when a library breaks.
- `LAW-13` [verify: name in `INVARIANTS.md`] is the architecture-
  test pin of this input set. Changes to the participating inputs
  are cache-invalidating by definition; treat such changes as a
  hash-version event.
