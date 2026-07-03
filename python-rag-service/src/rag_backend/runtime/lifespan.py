"""Process-wide container access.
"""
from typing import Optional

from rag_backend.runtime.container import Container

_container: Optional[Container] = None


async def init_runtime(container: Container) -> None:
    global _container
    if _container is not None:
        raise RuntimeError(
            "init_runtime() called twice; the composition root must "
            "seed the container exactly once per process."
        )
    _container = container
    await container.init_resources()  # type: ignore[attr-defined]


def get_container() -> Container:
    if _container is None:
        raise RuntimeError(
            "get_container() called before init_runtime(container). "
            "The composition root (entrypoints/api.py or "
            "entrypoints/worker.py) must seed the container at startup."
        )
    return _container


async def shutdown_runtime() -> None:
    global _container
    if _container is None:
        return
    await _container.shutdown_resources()  # type: ignore[attr-defined]
    _container = None