# CORE-0001 — Hand-mapped ORM→domain seam: `from_attributes` is disallowed for Response DTOs

```yaml
id: CORE-0001
layer: core
status: APPLIED
key_concepts: [dto, orm, mapper, sqlalchemy, async, missing-greenlet, repository-pattern]
rejected_alternatives:
  - "Use Pydantic's `from_attributes=True` to construct Response DTOs directly from ORM rows"
  - "Use `from_attributes` selectively, with explicit relationship loading"
  - "Move the conversion onto the ORM model itself as a `.to_dto()` method"
edges:
  relates_to: [ADR-0003, ADR-0012]
```

## Context

Pydantic's `from_attributes=True` walks every declared field through
`getattr` on the source object. On an ORM row, that `getattr` can
trigger implicit IO for unloaded relationships — and under async
SQLAlchemy, any implicit IO outside a greenlet context raises
`MissingGreenlet`. The crash is immediate and the error is
infrastructural: the domain caller didn't ask for IO, but a Pydantic
field walk silently demanded it.

The DTOs sit at the boundary between `persistence/relational/` and
the rest of the system. `LawUnitResponse`, `CacheRecordResponse`, and
the `ArmExclusion` child rows all cross that boundary.

The pattern is well-established in the senior literature: Cosmic
Python ch.2, Klaviyo Engineering's repository-pattern writeup, and
Khalil Stemmler on DDD mappers all converge on hand-mapping at a
single named seam.

## Decision

Response-shaped DTOs that the persistence layer emits are constructed
**only** via an explicit mapper method on the repository — never via
`from_attributes`.

- `CacheRecordResponse` ← `CacheRecordRepository._to_response`
- `LawUnitResponse` ← `LawUnitRepository._to_response`
- `ArmExclusion` ← built inside `_to_response`, never via
  `from_attributes`

The mapper is the **one** place that reads ORM attributes. Pydantic
sees only already-loaded scalars; the implicit-getattr risk is
contained to a single, named, greenlet-aware seam.

The rule is **shape-specific**, not blanket. `Create`-shaped DTOs
(e.g. `LawUnitCreate`) **may** enable `from_attributes=True`. Those
are constructed from caller-supplied data and from other
already-validated DTOs (e.g. re-hydrated `LawUnitResponse` rows in
`hydrate_units`) — the source object on the `getattr` path is itself
a Pydantic model with scalar fields, not an ORM row with potential
relationships. The `MissingGreenlet` risk is structurally absent.

`LAW-14.b` is the architecture-test pin of this rule [verify: name in
`tests/architecture/`].

## Consequences

- No domain caller can accidentally trigger lazy-load IO by reading
  a DTO field. The boundary is a hand-written mapper, and a relation
  that needs loading is loaded explicitly (`selectinload`,
  eager join) before the mapper runs.
- The repository owns the wire-format. A schema change on the ORM
  side that doesn't ripple to the DTO is caught at the mapper, not
  at a downstream `getattr`.
- Adding a new Response DTO means writing a new `_to_response`
  mapper. That cost is borne once per model, and is the natural place
  for the team to think about what relationships to preload.
- `Create`-vs-`Response` shapes are intentionally asymmetric. The
  blanket "no `from_attributes` anywhere" rule would be safer but
  would force every domain-to-domain conversion through a manual
  copy; the asymmetric rule keeps that ergonomic.
