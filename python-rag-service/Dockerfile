# syntax=docker/dockerfile:1.7
# =============================================================================
# Romanian Traffic Code RAG - Python service image
#
# Stages:
#   builder  - uv + build tooling; installs a managed Python, creates
#              the venv, installs all deps
#   runtime  - same CUDA base; copies ONLY the managed Python, the
#              finished venv, and the source
#
# Version pinning (all verified current-stable, May 2026):
#   - Base image: nvidia/cuda 12.8.1, cudnn (== cuDNN 9), ubuntu24.04.
#     cuDNN 9 is REQUIRED by onnxruntime-gpu >= 1.19.
#   - Python 3.13: newest version with PyTorch CUDA wheels (3.14 has
#     none - torch silently installs CPU-only there). Managed by uv.
#   - torch 2.9.1 + cu128: the torch wheel bundles its own CUDA + cuDNN.
#
# THE MANAGED-PYTHON COPY (important):
#   uv's venv does NOT contain a real interpreter - /opt/venv/bin/python
#   is a SYMLINK into uv's managed-Python directory. Copying only
#   /opt/venv to the runtime stage leaves that symlink dangling
#   ("exec: python: not found"). So the managed Python is installed to
#   a fixed, neutral, world-readable path (/python) via
#   UV_PYTHON_INSTALL_DIR, and BOTH /python and /opt/venv are copied to
#   runtime. /python is outside /root, so the non-root user can read it.
# =============================================================================


# -----------------------------------------------------------------------------
# STAGE 1: builder
# -----------------------------------------------------------------------------
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON=3.13 \
    UV_HTTP_RETRIES=10 \
    UV_HTTP_TIMEOUT=180 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# curl + ca-certificates to fetch uv; build headers for any sdist that
# needs compiling.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# uv as a pinned static binary copied from the official image.
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /bin/

WORKDIR /app

# Install a managed CPython 3.13 into /python, then create the venv on
# it. The venv's python symlink will point into /python - which is why
# /python must also be copied to the runtime stage.
RUN uv python install 3.13
RUN uv venv "$VIRTUAL_ENV" --python 3.13

# --- Layer A: PyTorch CUDA wheels (heavy ~2.5GB, flaky download) --------------
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/cu128

# --- Layer B: the rest of requirements.txt -----------------------------------
# Pulls in `gliner`, which hard-depends on plain CPU `onnxruntime`.
# That CPU package IS installed here; Layer C fixes it.
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r requirements.txt

# --- Layer C: onnxruntime-gpu, installed LAST so it wins ---------------------
# onnxruntime and onnxruntime-gpu unpack into the SAME directory;
# whichever is installed last keeps its shared library. Installing the
# GPU build after Layer B's CPU `onnxruntime` keeps CUDAExecutionProvider.
#   - onnxruntime-gpu 1.26.x: last CUDA-12 line. 1.27.0 dropped CUDA 12
#     from the default PyPI wheel (switched to CUDA 13). Do not unpin
#     without also moving the base image to nvidia/cuda:13.x.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --reinstall-package onnxruntime-gpu "onnxruntime-gpu>=1.19,<1.27"

# --- Layer D: the application itself -----------------------------------------
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps -e .


# -----------------------------------------------------------------------------
# STAGE 2: runtime
# -----------------------------------------------------------------------------
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# curl is needed by the HEALTHCHECK below.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
	tzdata \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (least privilege). Fixed uid so bind-mounted host files
# have predictable ownership.
RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --create-home appuser

WORKDIR /app

# The managed Python interpreter (the venv's python symlink resolves
# into here), the finished venv, and the app source. /python is
# world-readable so the non-root appuser can execute the interpreter.
COPY --from=builder /python /python
COPY --from=builder --chown=appuser:appgroup /opt/venv /opt/venv
COPY --from=builder --chown=appuser:appgroup /app /app

# Writable cache dir for HuggingFace / fastembed model downloads.
RUN mkdir -p /app/cache && chown -R appuser:appgroup /app/cache

USER 10001
EXPOSE 8000

# Image-level liveness probe (compose adds its own; this keeps the
# image self-describing if run standalone).
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Exec form => uvicorn is PID 1 and receives SIGTERM directly.
CMD ["python", "-m", "uvicorn", "rag_backend.entrypoints.api:app", "--host", "0.0.0.0", "--port", "8000"]

# -----------------------------------------------------------------------------
# STAGE 3: dev (Targeted by local overrides)
# -----------------------------------------------------------------------------
FROM runtime AS dev

# Temporarily switch to root to copy the uv binary straight from the source
USER root
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /bin/

# Switch back to the non-root application user
USER 10001

# Install dev dependencies into the existing venv without touching prod build.
# Cache is disabled to avoid root/appuser permission conflicts.
RUN uv pip install --no-cache -e ".[dev]"