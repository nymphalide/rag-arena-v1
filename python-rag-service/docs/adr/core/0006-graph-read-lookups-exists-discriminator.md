# CORE-0006 — Graph-read lookup DTOs use an `exists` discriminator for absence vs empty

```yaml
id: CORE-0006
layer: core
status: APPLIED
key_concepts: [dto, discriminator, absence-semantics, graph-read, defensive-api]
rejected_alternatives:
  - "Return `Optional[Lookup]`, with `None` meaning the id wasn't in the graph"
  - "Two methods per read: `is_in_graph(id)` and `get_neighbours(id)`"
  - "Raise an exception for absent ids"
  - "Return an empty result for both cases (silent collapse)"
edges:
  relates_to: [ADR-0012]
```

## Context

The graph read-traversal port (`GraphReadPort`) returns
`Mapping[str, <Lookup>]` keyed by the caller's input ids — exactly
one entry per input, including ids that don't exist in the graph.
Each lookup carries neighbour ids (parent, children, or outgoing
references).

For any input id, two cases produce the same neighbour list:

| Case | `parent_id` / `*_ids` |
|---|---|
| Id is in the graph, has no neighbours of this kind (root / leaf / no refs) | empty |
| Id is not in the graph at all | empty |

Without disambiguation, a caller cannot tell "I gave you a seed id
that doesn't exist" from "your seed exists but is a root/leaf." A
graph walk built on the former silently produces a degenerate
result; the failure surfaces only at the next stage, with no clear
attribution.

## Decision

Every per-input lookup DTO carries an `exists: bool` field
**in addition to** its neighbour data:

- `ParentLookup` — `exists`, `parent_id: Optional[str]`
- `ChildrenLookup` — `exists`, `child_ids: Sequence[str]`
- `OutgoingReferencesLookup` — `exists`, `target_ids: Sequence[str]`

Disambiguation rule:

```
exists=True,  parent_id=None / *_ids=[]   -> in graph, no such neighbours
exists=False, parent_id=None / *_ids=[]   -> not in graph
```

Callers that care about the difference (most walks) check `exists`
before treating an empty neighbour set as "leaf reached." Callers
that don't care (e.g. a pure traversal that's fine with degenerate
empties) ignore the field.

All `*_ids` collections are returned in lexicographic order — the
repository sorts on the way out so the deterministic-ordering
contract holds at the port boundary, not inside walks.

## Consequences

- The discrimination is structural and uniform across every
  per-input lookup type. Callers learn the pattern once.
- Walk code that needs the distinction reads cleanly:
  `if not lookup.exists: raise SeedNotInGraphError(...)` at the
  walk's first step. No `Optional[Lookup]` unwrapping with
  ambiguous semantics.
- The DTO is slightly fatter than the minimum (one extra bool per
  entry). Trivial overhead next to the neighbour-id payload.
- Repository implementations must populate `exists` correctly,
  including for ids that have no matching node. The Neo4j query
  uses a left-join shape so the missing-id case returns a row with
  `exists=False`, not no row.
- The "exists + empty neighbours" case is *correct*, not a bug.
  Root nodes, leaves, and units with no outgoing references all
  hit it; the discriminator is what lets a caller treat that as
  expected rather than as a missing entry.
