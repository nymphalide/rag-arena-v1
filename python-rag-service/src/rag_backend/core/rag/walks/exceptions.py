# rag-tier: none
"""Exceptions raised by the graph-walks package.
"""


class WalkTooLargeError(Exception):
    def __init__(self, seed_id: str, walked_count: int, max_units: int) -> None:
        self.seed_id = seed_id
        self.walked_count = walked_count
        self.max_units = max_units
        super().__init__(
            f"Walk from seed {seed_id!r} produced {walked_count} units, "
            f"exceeding max_units={max_units}."
        )

    def __reduce__(self):
        # Tells pickle to reconstruct using: Class(arg1, arg2, arg3)
        return WalkTooLargeError, (self.seed_id, self.walked_count, self.max_units)


class SeedNotInGraphError(Exception):
    def __init__(self, seed_id: str) -> None:
        self.seed_id = seed_id
        super().__init__(
            f"Seed id {seed_id!r} does not exist as a LawUnit in the "
            f"graph. Check that the ingestion pipeline's graph stage "
            f"has populated this id before invoking walks."
        )

    def __reduce__(self):
        return SeedNotInGraphError, (self.seed_id,)