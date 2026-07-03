import logging
import asyncio
from typing import Any, List, Tuple

from rag_backend.core.models.inference.profiles import InProcessVectorProfile, InProcessGenerationProfile
from rag_backend.core.models.inference.enums import EmbeddingMode
from rag_backend.providers.in_process.tensor_engine import TensorEngine
from rag_backend.providers.in_process.model_factory import ModelFactory

logger = logging.getLogger(__name__)


class InProcessGateway:

    def __init__(self, tensor_engine: TensorEngine, model_factory: ModelFactory):
        self._tensor_engine = tensor_engine
        self._model_factory = model_factory
        # Cache for dynamic local hardware concurrency locks
        self._semaphores = {}

    @property
    def tensor_engine(self) -> TensorEngine:
        return self._tensor_engine

    def _get_semaphore(self, cache_key: str, limit: int) -> asyncio.Semaphore:
        if cache_key not in self._semaphores:
            self._semaphores[cache_key] = asyncio.Semaphore(limit)
        return self._semaphores[cache_key]

    async def embed(
            self,
            texts: List[str],
            profile: InProcessVectorProfile,
            mode: EmbeddingMode,
    ) -> List[Any]:
        if profile.provider == "transformers":
            if mode is EmbeddingMode.QUERY:
                return await self._embed_transformers_query(texts, profile)
            raise TypeError(
                f"Transformers profile {profile.model!r} accepts embed() only "
                "under mode=QUERY; document-side embedding is late chunking "
                "via embed_with_spans()."
            )

        cache_key, loader_func = self._model_factory.build(profile)
        model = await self._tensor_engine.get_model(cache_key, loader_func)

        semaphore = self._get_semaphore(cache_key, profile.max_threads)

        # Offload the blocking C++ ONNX calculations to a background thread
        # to prevent hijacking the async event loop.
        def _sync_embed() -> List[Any]:
            # Asymmetric model dispatch. fastembed's LateInteractionTextEmbedding
            # exposes both .embed() (documents) and .query_embed() (queries) with
            # different token padding strategies. Symmetric models (TextEmbedding,
            # SparseTextEmbedding) only have .embed(); the query branch falls back
            # to .embed() on those, which is correct because symmetric models
            # produce the same vector regardless of intent.
            # Duck-typed via hasattr to avoid a top-level fastembed import here.
            if mode is EmbeddingMode.QUERY and hasattr(model, "query_embed"):
                raw_results = list(model.query_embed(texts))
            else:
                raw_results = list(model.embed(texts))

            out: List[Any] = []
            for r in raw_results:
                if hasattr(r, "indices") and hasattr(r, "values") and not hasattr(r, "tolist"):
                    out.append(dict(zip(r.indices.tolist(), r.values.tolist())))
                else:
                    out.append(r.tolist())
            return out

        # Apply the Bulkhead Pattern right before we push the work to the CPU
        async with semaphore:
            return await asyncio.to_thread(_sync_embed)

    async def _embed_transformers_query(
        self,
        texts: List[str],
        profile: InProcessVectorProfile,
    ) -> List[List[float]]:
        """Transformers QUERY path: tokenize, forward, pool, L2-normalize.
        """
        cache_key, loader_func = self._model_factory.build(profile)
        bundle = await self._tensor_engine.get_model(cache_key, loader_func)
        semaphore = self._get_semaphore(cache_key, profile.max_threads)

        def _sync_query_embed() -> List[List[float]]:
            import torch
            import torch.nn.functional as F

            encoded = bundle.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=profile.max_tokens,
                add_special_tokens=True,
            ).to(bundle.device)

            last_hidden = bundle.encode(encoded, EmbeddingMode.QUERY)
            # last_hidden shape: (batch, seq, hidden)

            if bundle.query_pooling == "cls":
                pooled = last_hidden[:, 0, :]
            else:  # "mean"
                mask = encoded["attention_mask"].unsqueeze(-1).to(last_hidden.dtype)
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

            normalized = F.normalize(pooled, p=2, dim=-1)
            return normalized.detach().cpu().float().tolist()

        async with semaphore:
            return await asyncio.to_thread(_sync_query_embed)

    async def embed_with_spans(
            self,
            text: str,
            char_spans: List[Tuple[int, int]],
            profile: InProcessVectorProfile,
            mode: EmbeddingMode = EmbeddingMode.DOCUMENT,
    ) -> List[List[float]]:
        """Tokenize ``text`` once, run one forward pass, return one vector per char_span.
        """
        if profile.provider != "transformers":
            raise TypeError(
                f"embed_with_spans supports transformers profiles only; "
                f"got provider={profile.provider!r} for model "
                f"{profile.model!r}."
            )

        cache_key, loader_func = self._model_factory.build(profile)
        bundle = await self._tensor_engine.get_model(cache_key, loader_func)
        semaphore = self._get_semaphore(cache_key, profile.max_threads)

        def _sync_embed_with_spans() -> List[List[float]]:
            encoded = bundle.tokenizer(
                text,
                return_offsets_mapping=True,
                return_tensors="pt",
                add_special_tokens=True,
                truncation=False,
            )
            offset_mapping = encoded.pop("offset_mapping")[0].tolist()
            encoded = encoded.to(bundle.device)

            last_hidden = bundle.encode(encoded, mode)  # (1, seq, hidden)
            token_embeds = last_hidden[0]  # (seq, hidden)
            hidden_dim = token_embeds.shape[-1]

            results: List[List[float]] = []
            for (cs_start, cs_end) in char_spans:
                indices = [
                    i for i, (tok_start, tok_end) in enumerate(offset_mapping)
                    if tok_start != tok_end          # drop specials with (0,0)
                    and tok_start < cs_end
                    and tok_end > cs_start
                ]
                if not indices:
                    results.append([0.0] * hidden_dim)
                    continue

                pooled = token_embeds[indices].mean(dim=0)
                results.append(pooled.detach().cpu().float().tolist())

            return results

        async with semaphore:
            return await asyncio.to_thread(_sync_embed_with_spans)

    async def count_tokens(
            self,
            text: str,
            profile: InProcessVectorProfile,
    ) -> int:
        """Tokenize ``text`` and return its token count.
        """
        if profile.provider != "transformers":
            raise TypeError(
                f"count_tokens supports transformers profiles only; "
                f"got provider={profile.provider!r} for model "
                f"{profile.model!r}."
            )

        cache_key, loader_func = self._model_factory.build(profile)
        bundle = await self._tensor_engine.get_model(cache_key, loader_func)
        return len(bundle.tokenizer.encode(text, add_special_tokens=False))

    async def generate(self, prompt: str, profile: InProcessGenerationProfile, system_prompt: str = None) -> str:
        raise NotImplementedError("In-process generation is not yet wired up.")

    async def generate_stream(self, prompt: str, profile: InProcessGenerationProfile, system_prompt: str = None):
        raise NotImplementedError("In-process streaming generation is not yet wired up.")