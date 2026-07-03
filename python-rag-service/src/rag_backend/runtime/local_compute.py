"""Worker-process composition root.
"""
import logging
from typing import AsyncIterator

from dependency_injector import providers  # type: ignore

from rag_backend.config.settings import settings
from rag_backend.core.models.inference.task_configs import NERProfile
from rag_backend.core.rag.ingestion.late_chunker import LateChunker
from rag_backend.core.rag.ingestion.reference_extractor import ReferenceExtractor
from rag_backend.core.rag.ingestion.unit_enricher import EnricherService
from rag_backend.core.rag.walks.coordinator import Walks
from rag_backend.providers.in_process.in_process_gateway import InProcessGateway
from rag_backend.providers.in_process.model_factory import ModelFactory
from rag_backend.providers.in_process.ner_gateway import NerGateway
from rag_backend.providers.in_process.reranker_gateway import RerankerGateway
from rag_backend.providers.in_process.tensor_engine import TensorEngine
from rag_backend.providers.inference_service import InferenceService
from rag_backend.runtime.container import Container

logger = logging.getLogger(__name__)


# ==========================================
# RESOURCE GENERATORS (for graceful teardown)
# ==========================================

async def init_tensor_engine() -> AsyncIterator[TensorEngine]:
    """Manage the tensor engine lifecycle. Releases ONNX/CUDA model memory on teardown."""
    engine = TensorEngine()
    yield engine
    await engine.shutdown()
    logger.info("TensorEngine closed via DI Container.")


# ==========================================
# THE WORKER CONTAINER
# ==========================================

class LocalComputeContainer(Container):
    """Worker-process container: Container plus weight-bearing compute.

    """

    # 5. In-process compute machinery

    tensor_engine = providers.Resource(init_tensor_engine)

    model_factory = providers.Singleton(
        ModelFactory,
        default_device=settings.device,
    )

    ner_gateway = providers.Singleton(
        NerGateway,
        tensor_engine=tensor_engine,
        model_factory=model_factory,
        ner_profile=NERProfile(),
    )

    reranker_gateway = providers.Singleton(
        RerankerGateway,
        tensor_engine=tensor_engine,
        model_factory=model_factory,
    )

    in_process_gateway = providers.Singleton(
        InProcessGateway,
        tensor_engine=tensor_engine,
        model_factory=model_factory,
    )

    # 6. Stateless facades & services -- bound to core/ports role ports.

    inference_service = providers.Singleton(
        InferenceService,
        provider_gateway=Container.provider_gateway,
        in_process_gateway=in_process_gateway,
        ner_gateway=ner_gateway,
        reranker_gateway=reranker_gateway,
    )

    enricher = providers.Factory(
        EnricherService,
        embedder=inference_service,
        generator=inference_service,
    )

    reference_extractor = providers.Singleton(ReferenceExtractor)

    walks = providers.Singleton(
        Walks,
        graph_read=Container.graph_repository,
    )

    late_chunker = providers.Singleton(
        LateChunker,
        span_embedder=inference_service,
    )