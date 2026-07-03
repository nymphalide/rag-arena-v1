import logging
from typing import Any, Callable, Literal, Tuple

from rag_backend.core.models.inference.enums import (
    ComputeDevice,
    EmbeddingMode,
    InProcessProvider,
    OnnxExecutionProvider,
)
from rag_backend.core.models.inference.profiles import (
    InProcessRerankerProfile,
    InProcessVectorProfile,
)
from rag_backend.core.models.inference.task_configs import NERProfile
from rag_backend.providers.in_process.transformers_bundle import TransformersBundle

logger = logging.getLogger(__name__)


class ModelFactory:
    """
    Factory Method Pattern for in-process model construction.
    """

    # MAINTAINER NOTES:
    # To add a new in-process provider:
    #   1. Add a member to InProcessProvider in enums.py.
    #   2. Add a private `_build_<provider>_loader` method below.
    #   3. Add a dispatch arm to `build()`.
    # The fastembed branch is the reference implementation. The transformers
    # branch is intentionally stubbed; see _build_transformers_loader.

    def __init__(self, default_device: ComputeDevice) -> None:
        """Hold the process default compute device.
        """
        self._default_device = default_device

    def build(self, profile: InProcessVectorProfile) -> Tuple[str, Callable[[], Any]]:
        """
        Produce a (cache_key, loader_func) pair for the given profile.
        """
        try:
            provider = InProcessProvider(profile.provider.lower())
        except ValueError:
            supported = [p.value for p in InProcessProvider]
            raise ValueError(
                f"Unknown in-process provider: '{profile.provider}'. "
                f"Supported providers: {supported}"
            )

        if provider is InProcessProvider.FASTEMBED:
            return self._build_fastembed_loader(profile)

        if provider is InProcessProvider.TRANSFORMERS:
            return self._build_transformers_loader(profile)

        # Defensive: enum members exist that no dispatch arm handles. This means
        # the enum was extended without a corresponding builder method.
        raise NotImplementedError(
            f"InProcessProvider.{provider.name} is recognized but has no loader builder. "
            "Add a dispatch arm in ModelFactory.build()."
        )

    def build_extraction(
        self, profile: NERProfile
    ) -> Tuple[str, Callable[[], Any]]:
        """Produce a (cache_key, loader_func) pair for a GLiNER extraction model.
        """
        provider = profile.provider.lower()
        if provider != InProcessProvider.HUGGINGFACE.value:
            supported = [InProcessProvider.HUGGINGFACE.value]
            raise ValueError(
                f"Unknown extraction provider: '{profile.provider}'. "
                f"Supported extraction providers: {supported}"
            )

        target_device = self._resolve_extraction_device(profile)
        cache_key = f"{profile.provider}:{profile.model}:{target_device.value}"

        def load() -> Any:
            # Lazy import: gliner pulls in torch + transformers and is
            # heavy. Graph-only paths that never extract do not pay it.
            from gliner import GLiNER  # type: ignore

            logger.info(
                f"Loading GLiNER model '{profile.model}' on "
                f"{target_device.value}."
            )
            return GLiNER.from_pretrained(profile.model).to(target_device.value)

        return cache_key, load

    def build_reranking(
        self, profile: InProcessRerankerProfile
    ) -> Tuple[str, Callable[[], Any]]:
        """Produce a (cache_key, loader_func) pair for a CrossEncoder reranker.
        """
        target_device = self._resolve_reranker_device(profile)
        cache_key = f"{profile.provider}:{profile.model}:{target_device.value}"

        def load() -> Any:
            from sentence_transformers import CrossEncoder  # type: ignore

            logger.info(
                "Loading CrossEncoder %r on %s (max_length=%d).",
                profile.model, target_device.value, profile.max_tokens,
            )
            return CrossEncoder(
                profile.model,
                max_length=profile.max_tokens,
                device=target_device.value,
            )

        return cache_key, load

    def _resolve_extraction_device(self, profile: NERProfile) -> ComputeDevice:
        """Profile-level device override wins; else the process default."""
        if profile.device_override is None:
            return self._default_device
        try:
            return ComputeDevice(profile.device_override.lower())
        except ValueError:
            supported = [d.value for d in ComputeDevice]
            raise ValueError(
                f"Invalid device_override: '{profile.device_override}'. "
                f"Supported devices: {supported}"
            )

    def _resolve_reranker_device(
        self, profile: InProcessRerankerProfile
    ) -> ComputeDevice:
        """Profile-level device override wins; else the process default.
        """
        if profile.device_override is None:
            return self._default_device
        try:
            return ComputeDevice(profile.device_override.lower())
        except ValueError:
            supported = [d.value for d in ComputeDevice]
            raise ValueError(
                f"Invalid device_override: '{profile.device_override}'. "
                f"Supported devices: {supported}"
            )

    # ==========================================
    # CACHE KEY GENERATION
    # ==========================================

    @staticmethod
    def _build_cache_key(profile: InProcessVectorProfile, target_device: ComputeDevice) -> str:
        """Compose the unique TensorEngine registry key for a profile + device."""
        return f"{profile.provider}:{profile.model}:{target_device.value}"

    def _resolve_device(self, profile: InProcessVectorProfile) -> ComputeDevice:
        """Profile-level override wins; otherwise the injected process default."""
        if profile.device_override is None:
            return self._default_device
        # The override field is typed as Optional[str] for YAML/env compatibility,
        # so we coerce through the enum to validate the value at this boundary.
        try:
            return ComputeDevice(profile.device_override.lower())
        except ValueError:
            supported = [d.value for d in ComputeDevice]
            raise ValueError(
                f"Invalid device_override: '{profile.device_override}'. "
                f"Supported devices: {supported}"
            )

    # ==========================================
    # PROVIDER-SPECIFIC LOADER BUILDERS
    # ==========================================

    def _build_fastembed_loader(
        self, profile: InProcessVectorProfile
    ) -> Tuple[str, Callable[[], Any]]:
        """Build a loader for any fastembed-supported model."""

        try:
            from fastembed import (
                LateInteractionTextEmbedding,
                SparseTextEmbedding,
                TextEmbedding,
            )
        except ImportError as e:
            raise ImportError(
                "fastembed is not installed but a fastembed profile is configured. "
                "Install it with: pip install fastembed"
            ) from e

        target_device = self._resolve_device(profile)
        cache_key = self._build_cache_key(profile, target_device)

        # Ask fastembed itself which class handles this model. Avoids maintaining
        # a parallel registry that would drift on library upgrades.
        embedding_class = self._resolve_fastembed_class(
            profile.model,
            (LateInteractionTextEmbedding, TextEmbedding, SparseTextEmbedding),
        )

        if target_device is ComputeDevice.CUDA:
            providers = [OnnxExecutionProvider.CUDA.value, OnnxExecutionProvider.CPU.value]
        else:
            providers = [OnnxExecutionProvider.CPU.value]

        def load() -> Any:
            logger.info(
                f"Loading fastembed model '{profile.model}' "
                f"via {embedding_class.__name__} on {target_device.value} "
                f"(threads={profile.max_threads})."
            )
            return embedding_class(
                model_name=profile.model,
                threads=profile.max_threads,
                providers=providers,
            )

        return cache_key, load

    def _build_transformers_loader(
        self, profile: InProcessVectorProfile
    ) -> Tuple[str, Callable[[], Any]]:
        """Build a loader for a transformers-backed embedding model.
        """
        try:
            import torch  # noqa: F401  -- used below
            from transformers import AutoModel, AutoTokenizer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "transformers and/or torch are not installed but a "
                "transformers profile is configured. Install with: "
                "pip install transformers torch"
            ) from e

        target_device = self._resolve_device(profile)
        cache_key = self._build_cache_key(profile, target_device)

        def load() -> Any:
            import torch  # local rebind; the outer import already ran

            torch_dtype, effective_dtype = _resolve_torch_dtype(
                profile.dtype, target_device, torch,
            )
            if effective_dtype != profile.dtype:
                logger.info(
                    "Profile %r requested dtype=%r but device=%s; "
                    "downgrading to %r (CPU + half-precision is "
                    "unsupported in most PyTorch builds).",
                    profile.model, profile.dtype,
                    target_device.value, effective_dtype,
                )

            logger.info(
                "Loading transformers model %r on %s with dtype=%s.",
                profile.model, target_device.value, effective_dtype,
            )
            model = AutoModel.from_pretrained(
                profile.model,
                dtype=torch_dtype,
            )
            model = model.to(target_device.value).eval()
            tokenizer = AutoTokenizer.from_pretrained(profile.model)

            if profile.max_threads > 0:
                torch.set_num_threads(profile.max_threads)

            encoder = _select_encoder(model, profile.model, torch)
            query_pooling = _select_query_pooling(profile.model)
            return TransformersBundle(
                model=model,
                tokenizer=tokenizer,
                encode=encoder,
                device=target_device.value,
                query_pooling=query_pooling,
            )

        return cache_key, load

    # ==========================================
    # FASTEMBED INTROSPECTION HELPERS
    # ==========================================

    @staticmethod
    def _resolve_fastembed_class(
        model_name: str,
        candidate_classes: Tuple[type, ...],
    ) -> type:
        """
        Resolve which fastembed embedding class handles a given model name.

        """
        for cls in candidate_classes:
            # list_supported_models() is fastembed's public introspection API.
            # Defensively guarded against future versions renaming or removing it
            # so we get a clear warning rather than a cryptic AttributeError deep
            # in the stack.
            try:
                supported = cls.list_supported_models()  # type: ignore[attr-defined]
            except AttributeError:
                logger.warning(
                    f"{cls.__name__} does not expose list_supported_models(); "
                    "skipping. Check fastembed version compatibility."
                )
                continue

            for entry in supported:
                if entry.get("model") == model_name:
                    return cls

        recognized_names = [cls.__name__ for cls in candidate_classes]
        raise ValueError(
            f"No fastembed class recognizes model '{model_name}'. "
            f"Queried: {recognized_names}. Verify the model identifier or "
            "update fastembed to a version that supports it."
        )


# ==========================================
# TRANSFORMERS HELPERS (module-level)
# ==========================================


def _resolve_torch_dtype(
    requested: str,
    device: ComputeDevice,
    torch: Any,
) -> Tuple[Any, str]:
    """Map a profile's dtype string to ``torch.dtype`` with CPU fallback.
    """
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if device is ComputeDevice.CPU and requested != "float32":
        return mapping["float32"], "float32"
    return mapping[requested], requested


def _select_encoder(
    model: Any,
    model_name: str,
    torch: Any,
) -> Callable[..., Any]:
    """Pick the per-call forward closure for a loaded transformers model.

    """
    if model_name == "jinaai/jina-embeddings-v3-hf":
        for task in ("retrieval_query", "retrieval_passage"):
            model.load_adapter(
                model_name,
                adapter_name=task,
                adapter_kwargs={"subfolder": task},
            )

        def encode_jina(inputs, mode: EmbeddingMode):
            adapter = "retrieval_query" if mode is EmbeddingMode.QUERY else "retrieval_passage"
            model.set_adapter(adapter)
            with torch.no_grad():
                out = model(**inputs)
            return out[0]  # last_hidden_state

        return encode_jina

    def encode_default(inputs, mode: EmbeddingMode):
        with torch.no_grad():
            out = model(**inputs)
        return out[0]

    return encode_default


def _select_query_pooling(model_name: str) -> Literal["cls", "mean"]:
    """Pick the model's native query-side pooling convention.
    """
    if model_name == "BAAI/bge-m3":
        return "cls"
    return "mean"