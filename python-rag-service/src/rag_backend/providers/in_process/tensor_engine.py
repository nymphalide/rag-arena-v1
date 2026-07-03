import logging
import asyncio
import gc
from typing import Any, Callable, Dict, Set


logger = logging.getLogger(__name__)


class TensorEngine:
    """
    Process-wide registry for locally-loaded ML models (ONNX & PyTorch).
    """

    def __init__(self):
        # A dynamic registry replacing hardcoded attributes
        self._active_models: Dict[str, Any] = {}
        # The master lock that prevents VRAM race conditions during loads/evictions
        self._lock = asyncio.Lock()

    async def get_model(self, model_key: str, loader_func: Callable[[], Any]) -> Any:
        """
        Retrieves a model from memory or loads it safely if missing.
        """
        if model_key not in self._active_models:
            async with self._lock:
                if model_key not in self._active_models:
                    logger.info(f"Loading '{model_key}' into TensorEngine memory...")
                    # Offload the heavy synchronous weight-loading to a thread
                    self._active_models[model_key] = await asyncio.to_thread(loader_func)
        return self._active_models[model_key]

    async def evict_model(self, model_key: str) -> None:
        """
        Surgically removes a single model to free VRAM without affecting
        other active tasks.

        Args:
            model_key (str): The registry key of the model to evict.
        """
        if model_key in self._active_models:
            async with self._lock:
                # Double-check inside the lock to ensure another task didn't already evict it
                if model_key in self._active_models:
                    logger.info(f"Surgically evicting '{model_key}' to free VRAM...")

                    # 1. Destroy the specific Python reference (snip the leash)
                    del self._active_models[model_key]

                    # 2. Force ONNX/C++ memory eviction immediately
                    gc.collect()

                    # 3. PyTorch Cleanup
                    self._sweep_pytorch_cache()

                    logger.info(f"VRAM for '{model_key}' successfully released.")

    def loaded_keys(self) -> Set[str]:
        """Return a snapshot of the currently resident model cache keys.
        """
        return set(self._active_models)

    async def shutdown(self) -> None:
        """
        Agnostic teardown logic. Destroys all references regardless of the model type.
        Called during global worker shutdown (SIGTERM).
        """
        logger.info("Initiating TensorEngine memory teardown...")

        # 1. Destroy all Python references dynamically
        loaded_keys = list(self._active_models.keys())
        if loaded_keys:
            logger.info(f"Evicting models from memory: {loaded_keys}")
            self._active_models.clear()

            # 2. Force ONNX/C++ memory eviction
            gc.collect()

        # 3. PyTorch Cleanup
        self._sweep_pytorch_cache()

        logger.info("Hardware memory successfully cleared.")

    @staticmethod
    def _sweep_pytorch_cache() -> None:
        """
        Safely empties unreferenced PyTorch CUDA memory.
        Does not affect active PyTorch models still in the registry.
        """
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass