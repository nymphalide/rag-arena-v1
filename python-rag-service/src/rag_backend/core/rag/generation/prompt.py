# rag-tier: inner
from typing import List, Sequence

from rag_backend.core.rag.generation.types import ChunkWithNeighbours


_HEADER: str = (
    "You are a Romanian legal expert. Answer the user's question using "
    "only the provided excerpts from the Romanian Traffic Code. If the "
    "excerpts do not contain the answer, say so plainly. Cite excerpts "
    "by their unit ID."
)


def build_prompt(
    query: str,
    chunks_with_neighbours: Sequence[ChunkWithNeighbours],
) -> str:
    parts: List[str] = [
        _HEADER,
        "",
        f"Question: {query}",
        "",
    ]

    for i, cwn in enumerate(chunks_with_neighbours, start=1):
        parts.append(
            f"Excerpt {i} (unit {cwn.chunk.unit_id}, score {cwn.chunk.score:.4f}):"
        )
        if cwn.ancestors:
            parts.append("Structural context (outermost first):")
            for ancestor in cwn.ancestors:
                parts.append(f"- {ancestor.id}: {ancestor.content}")
        parts.append(f"Main content: {cwn.chunk.content}")
        if cwn.references:
            parts.append("Referenced units:")
            for ref in cwn.references:
                parts.append(f"- {ref.id}: {ref.content}")
        parts.append("")

    parts.append("Answer:")
    return "\n".join(parts)