# rag-tier: none
"""Ingestion-stage domain exceptions.
"""


class MacroTextOverflowError(Exception):
    """Raised when a unit's text exceeds the embedding model's context window.
    """

    def __init__(
        self,
        unit_id: str,
        model: str,
        token_count: int,
        max_tokens: int,
    ) -> None:
        self.unit_id = unit_id
        self.model = model
        self.token_count = token_count
        self.max_tokens = max_tokens
        super().__init__(
            f"Unit {unit_id!r} text overflows {model!r} window: "
            f"{token_count} tokens > {max_tokens} max."
        )