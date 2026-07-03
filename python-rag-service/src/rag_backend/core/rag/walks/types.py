# rag-tier: none
from enum import Enum
from typing import Dict, Literal, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field


WALK_VERSION: str = "1.0"
"""Format version of the walk output (macro_text + char spans).

Bump on any change to:
  - separator between concatenated units (currently ``"\\n\\n"``)
  - emission order (currently ancestors-outermost-first, seed,
    descendants-BFS, references-as-emitted)
  - dedupe default (currently ``across_directions``)
  - any other choice that alters the byte-identical output

This is a code-review discipline: there is no automated test that
catches a forgotten bump. Reviewers must verify when changing any
file in ``core/rag/walks/`` whose change could alter assembled output.
"""


class WalkEdge(str, Enum):
    """Edge directions a walk can traverse.
    """
    PART_OF_UP = "part_of_up"
    PART_OF_DOWN = "part_of_down"
    REFERENCES = "references"


class WalkRole(str, Enum):
    """The role a walked unit plays relative to the seed.
    """
    SEED = "seed"
    ANCESTOR = "ancestor"
    DESCENDANT = "descendant"
    REFERENCE = "reference"


class WalkedUnit(BaseModel):
    """One unit picked up during a walk.
    """
    model_config = ConfigDict(frozen=True)

    unit_id: str = Field(..., description="The walked LawUnit's canonical id.")
    role: WalkRole = Field(
        ...,
        description=(
            "Why this unit appeared in the walk -- seed, ancestor, "
            "descendant, or reference. The walked-units list emits "
            "ancestors-outermost-first, then the seed, then descendants "
            "in BFS order, then references in walk-emission order."
        ),
    )
    distance: int = Field(
        ...,
        ge=0,
        description=(
            "Hops from the seed. 0 for the seed itself; positive for "
            "every other role. The exact meaning of distance differs "
            "by role: for ancestors it is the number of PART_OF_UP "
            "edges to the seed; for descendants the number of "
            "PART_OF_DOWN edges from the seed; for references the "
            "number of REFERENCES edges from the seed (BFS depth)."
        ),
    )


class WalkSpec(BaseModel):
    """Run-time choice of how to walk.
    """
    model_config = ConfigDict(frozen=True)

    strategy: Literal[
        "ancestors_only",
        "ancestors_and_descendants",
        "ancestors_descendants_and_references",
    ] = Field(
        default="ancestors_and_descendants",
        description=(
            "Which composition of leaves to run. Registered in "
            "``strategies.py``; adding a new strategy is a registry "
            "extension, not a caller-side composition closure. "
            "Constrains the walking intelligence to this package. "
            "Default is the article-context strategy: ancestry above "
            "the seed plus the seed's full subtree below -- the "
            "natural shape for late-chunking an article."
        ),
    )

    max_depth_per_edge: Dict[WalkEdge, int] = Field(
        default_factory=lambda: {
            WalkEdge.PART_OF_UP: 8,
            WalkEdge.PART_OF_DOWN: 4,
            WalkEdge.REFERENCES: 1,
        },
        description=(
            "Per-direction BFS depth cap. Defaults sized for the "
            "Romanian Traffic Code: 8 up covers the deepest "
            "chapter->section->article->paragraph->letter chain with "
            "headroom; 4 down covers full subtree expansion below an "
            "article; 1 ref keeps references-of-references out of the "
            "default walk (deeper ref expansion is opt-in)."
        ),
    )

    max_units: int = Field(
        default=100,
        gt=0,
        description=(
            "Structural cap on walk output. A runaway-BFS guard, NOT "
            "a token-budget guard -- walks does not depend on the "
            "embedding port. Token-budget overflow is the caller's "
            "concern (e.g. late chunker checks "
            "``SpanEmbeddingPort.count_tokens(macro_text)`` ahead of "
            "embedding). 50 is roughly half a BGE-M3 8192-token "
            "context at typical legal-paragraph sizes, leaving clear "
            "headroom for that downstream check."
        ),
    )

    dedupe: Literal["across_directions", "per_direction", "none"] = Field(
        default="across_directions",
        description=(
            "How to handle a unit reachable via multiple leaves:\n"
            "  across_directions: emit once; first-leaf role wins "
            "(ancestor > descendant > reference, by emission order). "
            "The default -- avoids duplicate content in macro_text.\n"
            "  per_direction: dedupe within each leaf's output only.\n"
            "  none: emit everything as found. Diagnostic only."
        ),
    )


class WalkResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    walked: Sequence[WalkedUnit] = Field(
        ...,
        description=(
            "Ordered walked units. Emission order is "
            "ancestors-outermost-first, seed, descendants-BFS, "
            "references; index 0 is the outermost ancestor (or the "
            "seed if no ancestors)."
        ),
    )
    macro_text: str = Field(
        ...,
        description=(
            "Walked units' content concatenated in emission order "
            "with ``\\n\\n`` separators. No structural bracket "
            "markers (e.g. ``[ART. 5]``) -- BGE-M3 tokenises prose "
            "and bracket markers would add tokens without information "
            "while also coupling the macro_text format to "
            "WALK_VERSION more tightly than necessary."
        ),
    )
    unit_char_spans: Sequence[Tuple[int, int]] = Field(
        ...,
        description=(
            "Per-walked-unit (start, end) character offsets into "
            "``macro_text``. Aligned by index with ``walked``. The "
            "shape ``SpanEmbeddingPort.embed_with_spans`` consumes."
        ),
    )