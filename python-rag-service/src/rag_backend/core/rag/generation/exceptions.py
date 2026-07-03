# rag-tier: none
"""Generation-stage domain exceptions.
"""


class SourceRunCardNotFoundError(Exception):
    """The source retrieval workflow's result is missing or unreadable.
    """

    def __init__(self, workflow_id: str, reason: str = "") -> None:
        self.workflow_id = workflow_id
        self.reason = reason
        suffix = f" ({reason})" if reason else ""
        super().__init__(
            f"Source RunCard for workflow_id={workflow_id!r} could not be "
            f"loaded{suffix}. Confirm the retrieve_* workflow completed "
            f"successfully under this id before invoking generation."
        )