# rag-arena

A modular RAG pipeline for comparing retrieval strategies on legal-domain corpora, built around the Romanian Traffic Code (Codul Rutier) as a case study.

> **v1 — CLI backend, July 2026.** v2 in active development, adding a React frontend on the same pipeline.

---

`rag-arena` answers one question: *for a given legal corpus, which retrieval strategy actually works best?* It ingests the corpus under multiple embedding profiles, runs configurable retrieval recipes against each, and compares runs side-by-side without re-execution. The whole system runs in Docker Compose and is controlled through a CLI.

## Features

- **Content-addressed ingestion.** Every run is keyed by a SHA-256 of its resolved configuration; changing a Pydantic default forces re-ingestion.
- **Compositional retrieval.** Recipes (`dense_late_chunking_bge`, `sparse_bm25`, `multivector_colbert`, `native_hybrid_rrf`, `quote_dense_late_chunking_bge`, `concept_anchored_graph_default`, ...) are catalog entries dispatched via a Strategy pattern.
- **Durable runs.** Every retrieval persists as a card identified by `workflow_id`; `search compare` computes cross-run metrics (rank-biased overlap, top-K overlap) over any set of prior runs without re-executing them.
- **Enforced architecture.** Import direction checked by `import-linter`; internal invariants checked by custom AST-based fitness tests.
- **Polyglot persistence.** PostgreSQL (source of truth), Qdrant (vectors: dense / sparse / multivector), Neo4j (structural graph).

## Architecture

Hexagonal (ports and adapters): `core/` is fully isolated from infrastructure; adapters implement ports per technology. Durable workflows run on DBOS, decomposed into idempotent steps whose JSON payloads persist at every boundary — a failure in step N resumes from step N-1 rather than restarting.

DBOS's workflow persistence doubles as the run store: `search compare` reads directly from workflow state. The planned application backend will take durable session concerns off DBOS eventually.

![Architecture — hexagonal ports and adapters](python-rag-service/docs/architecture.png)

## Stack

- **Language & typing:** Python 3.11, Pydantic v2
- **Orchestration:** DBOS
- **Persistence:** PostgreSQL 16, Qdrant, Neo4j
- **Inference:** Ollama (`llama3.1:8b`), BGE-M3, `bge-reranker-v2-m3`, GLiNER
- **Delivery:** Docker Compose, Typer CLI

## Setup

```bash
git clone https://github.com/nymphalide/rag-arena-v1.git
cd rag-arena-v1
cp .env.example .env
bash init-secrets.sh          # populates .secrets/ — edit passwords/tokens first
docker compose up -d
docker compose ps             # wait until healthy (~30-60s)
```

Requires Docker Compose v2, ~15 GB free disk, and an Ollama instance with `llama3.1:8b` pulled if using the default generator. GPU + CUDA optional but strongly recommended.

## Usage

Ingest → list → query → generate or compare:

```powershell
# Ingest under one or more embedding profiles
docker compose exec python-rag-service python -m rag_backend_cli.main `
  ingest all -p late_chunking_bge_m3 -p bm25

# Inspect what's been ingested and what recipes exist
docker compose exec python-rag-service python -m rag_backend_cli.main search list-cache-keys
docker compose exec python-rag-service python -m rag_backend_cli.main search list-recipes

# Retrieve against a specific ingestion with a specific recipe
docker compose exec python-rag-service python -m rag_backend_cli.main `
  search query "Când poate poliția rutieră să ceară desființarea de amenajări rutiere?" `
  --recipe dense_late_chunking_bge --cache-key <cache_key>

# Generate an answer grounded in a retrieval run
docker compose exec python-rag-service python -m rag_backend_cli.main `
  search generate <workflow_id> --generator llama3_1_8b_ollama_deterministic

# Compare N prior retrieval runs (no re-execution)
docker compose exec python-rag-service python -m rag_backend_cli.main `
  search compare <workflow_id_1> <workflow_id_2> <workflow_id_3>
```

Append `--explain` to any `ingest`, `search query`, or `search generate` to print the resolved configuration (with per-field provenance) without executing.

## Repository layout

```
rag-arena-v1/
├── docker-compose.yml
├── init-secrets.sh
├── .env.example
├── scripts/db-init/
└── python-rag-service/
    ├── data/                       # Corpus, ontology, synonyms
    ├── docs/adr/                   # Architectural Decision Records
    └── src/
        ├── rag_backend/
        │   ├── core/               # Domain: models, ports, RAG primitives (ingestion / retrieval / generation / walks)
        │   ├── config/             # Catalog (profiles, recipes, generators, rerankers) + settings
        │   ├── resolution/         # Config resolution and provenance
        │   ├── persistence/        # Postgres / Qdrant / Neo4j adapters
        │   ├── providers/          # Adapters behind the inference port, so the domain stays agnostic
        │   ├── service_layer/
        │   │   ├── orchestrators/  # DBOS workflows (ingestion, retrieval, generation, inference lifecycle)
        │   │   └── operations/     # Non-DBOS operations (gc, reconcile, stats, wipe)
        │   ├── runtime/            # DI container, lifespan, compute placement
        │   ├── api/                # FastAPI dependency wiring (stub for v2)
        │   └── entrypoints/        # FastAPI app + DBOS worker
        └── rag_backend_cli/        # Typer CLI
```

Design decisions are recorded as ADRs under `python-rag-service/docs/adr/`.

## Roadmap

**v2** — React frontend on the existing FastAPI stubs. Pipeline unchanged.

**Beyond v2:**

- Spring Boot application backend for auth, sessions, and user data
- Dynamic retrieval-recipe router keyed on query features
- Groundedness-scored self-correction loop
- Romanian legal-synonym ontology
- Cloud LLM adapters (OpenAI, Anthropic) against the existing `AdapterProtocol`
- Cross-encoder and embedding fine-tuning on Romanian legal QA

## AI usage disclosure

LLMs were used during development as a pair-programming tool — boilerplate, prototyping, targeted debugging — within the constraints of the architecture and invariants. Every substantive design decision was made by the author. Full responsibility for the design and the code rests with the author.

## Author

Antonia Goagă · Bachelor's thesis, Faculty of Informatics, "Alexandru Ioan Cuza" University of Iași · July 2026 · Coordinator: Lect. Dr. Simona-Elena Vârlan.

## License

See [`LICENSE`](./LICENSE). Copyright retained by the author; the Faculty holds a non-exclusive non-commercial license per Anexa III. Contact the author for reuse.
