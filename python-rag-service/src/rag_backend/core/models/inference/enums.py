"""Enums for the inference subsystem.
"""
from enum import Enum


class NetworkProvider(str, Enum):
    """LLM and embedding providers reached over a network socket."""
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    BEDROCK = "bedrock"


class InProcessProvider(str, Enum):
    """Embedding providers whose weights load directly into our Python process."""
    FASTEMBED = "fastembed"
    TRANSFORMERS = "transformers"
    HUGGINGFACE = "huggingface"


class VectorOutputKind(str, Enum):
    """The shape of vector data a profile produces.
    """
    MULTIVECTOR = "multivector"
    DENSE = "dense"
    SPARSE = "sparse"


class EmbeddingMode(str, Enum):
    """Distinguishes document-side from query-side embedding for asymmetric models.
    """
    DOCUMENT = "document"
    QUERY = "query"


class ComputeDevice(str, Enum):
    """Compute devices for in-process model execution."""
    CPU = "cpu"
    CUDA = "cuda"


class OnnxExecutionProvider(str, Enum):
    """ONNX Runtime execution provider identifiers.
    """
    CUDA = "CUDAExecutionProvider"
    CPU = "CPUExecutionProvider"


class ClusteringAlgorithm(str, Enum):
    """The concept-resolution clustering algorithm.
    """
    HDBSCAN = "hdbscan"