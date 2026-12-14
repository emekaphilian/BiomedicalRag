# 🧬 Biomedical RAG — Medical Question Answering System

> A research prototype for biomedical question answering with a React + TypeScript frontend, a FastAPI backend, hybrid retrieval, optional Cohere/OpenAI/Hugging Face generation, and evaluation and governance tools.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Cohere](https://img.shields.io/badge/Provider-Cohere-39594C?style=flat-square)](https://cohere.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0064BD?style=flat-square)](https://faiss.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Deployment Status](#deployment-status)
- [Architecture](#architecture)
- [Project Status](#project-status)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Evaluation Framework](#evaluation-framework)
- [System Design Decisions](#system-design-decisions)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Safety & Ethics](#safety--ethics)
- [Citation](#citation)

---

## Overview

This project implements a **research prototype for biomedical question answering** using Retrieval-Augmented Generation (RAG). Retrieval provides candidate evidence for answer generation; heuristic checks can reject some unsupported or poorly cited output. They do not establish medical accuracy or clinical safety.

**Research context:** MSc dissertation project — University of Aveiro | ACM Student Project Conference 2026

### What makes this different from standard RAG

| Feature | Standard RAG | This System |
|---|---|---|
| Retrieval | Dense-only | **Hybrid: FAISS + BM25 + RRF** |
| Reranking | None | **Available as an evaluation strategy; not enabled on every normal query** |
| Safety | None | **Refusal logic + confidence thresholds** |
| Query handling | One-size-fits-all | **Query classification (factoid / multi-hop / adversarial)** |
| Evaluation | Evolving | **PubMedQA labeled adapter + expanded adversarial cases** |
| Corpus | Generic | **Biomedical documents from local files/uploads, with optional PubMed fallback** |

---

## Architecture

### Application boundary

The React dashboard calls a single FastAPI application. FastAPI delegates query
and ingestion work to the existing `RAGService` and Python RAG pipeline, and
exposes the research metrics, answer audit, responsible-AI, and security-control
helpers as API services. Audit and governance records are isolated by dashboard
session but currently remain in API-process memory.

```text
React + TypeScript + Vite
          │ JSON / multipart HTTP
          ▼
FastAPI (app.main:app)
   ├── session, query, upload, retrieval
   ├── audit, evaluation, governance, security
   └── RAGService (app.services)
               │
               ▼
     Existing Python RAG pipeline
```

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                    Query Classifier                      │
│       factoid │ multi-hop │ ambiguous │ adversarial      │
└──────────────────────────┬──────────────────────────────┘
                           │
          ┌────────────────┴────────────────┐
          ▼                                 ▼
┌──────────────────┐             ┌──────────────────────┐
│  Dense Retrieval │             │  Sparse Retrieval    │
│  FAISS + MiniLM  │             │  BM25 (rank-bm25)    │
│  all-MiniLM-L6   │             │                      │
└────────┬─────────┘             └──────────┬───────────┘
         │                                  │
         └──────────────┬───────────────────┘
                        ▼
            ┌────────────────────┐
            │ Reciprocal Rank    │
            │ Fusion (RRF)       │
            └────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Cross-Encoder        │
         │  Reranker             │
         │  ms-marco-MiniLM-L6   │
         └────────┬──────────────┘
                  │
                  ▼
    ┌─────────────────────────────┐
    │  Evidence-grounded prompt   │
    │  + Safety constraints       │
    └──────────────┬──────────────┘
                   │
                   ▼
      ┌────────────────────────┐
      │ Configured provider/model │
      │ Cohere / OpenAI / HF      │
      └────────────┬───────────┘
                   │
                   ▼
    Grounded answer + source citations
```

### Corpus

| Statistic | Value |
|---|---|
| Default corpus | Optional normalized files under `data/processed/downloaded_sources/` |
| Data included in Git | No; local corpus files are ignored by `.gitignore` |
| External fallback | Optional PubMed abstracts via NCBI E-utilities |
| Embedding model | `all-MiniLM-L6-v2` (SentenceTransformers) |
| Index type | FAISS vector store; sparse BM25 and hybrid retrieval are also available |

### File Structure

```
Biomedical-RAG/
├── frontend/
│   ├── src/                ← React + TypeScript research dashboard
│   └── package.json        ← Vite build and frontend tests
├── app/
│   ├── api.py              ← Canonical FastAPI endpoints and session services
│   ├── main.py             ← FastAPI entry point: app.main:app
│   └── services.py         ← Shared RAG service adapter
├── rag/
│   ├── retriever.py        ← Hybrid FAISS + BM25 retrieval
│   ├── reranker.py         ← Cross-encoder reranking
│   └── pipeline.py         ← End-to-end RAG pipeline
├── evaluation/
│   ├── PubMedQA adapter    ← labeled biomedical test split
│   └── metrics.py          ← Recall@K, Precision@K, MRR
├── configs/
│   └── config.yaml         ← Legacy configuration (not loaded by FastAPI)
├── data/                   ← MedQuAD processed corpus (not committed)
├── requirements.txt
├── runtime.txt             ← python-3.11
└── README.md
```

---

## Project Status

The repository contains a working research prototype with a React + TypeScript +
Vite frontend and a FastAPI backend. The backend exposes session, ingestion,
retrieval, question answering, evaluation, audit, review, security, fairness,
and risk-management endpoints. The Python pipeline supports dense, sparse,
hybrid retrieval and reranking, plus configurable Cohere, OpenAI, and Hugging Face
providers.

| Area | Current status |
|---|---|
| Frontend and API | Implemented; frontend production build succeeds locally |
| Retrieval and generation | Implemented; runtime behavior depends on available corpus, model, and provider credentials |
| Evaluation and governance | Tools and API endpoints implemented; no current benchmark result is claimed here |
| Persistence | Session and audit metadata stored in SQLite; active services, uploaded files/indexes, rate limits, and pending repair context are process-local |
| Production deployment | Vercel and Render configuration is in the repository; services are not provisioned and no public API URL exists yet |

The previously reported 18-query results are historical and are not evidence of
current performance after subsequent changes. No overall completion percentage
is published because there is no current, agreed project-wide scoring method.

### Deployment status

Deployment configuration is prepared but no cloud services have been created.
The frontend has a Vercel SPA configuration at `frontend/vercel.json`; the API
has a Dockerfile and Render Blueprint at the repository root. See the [Vercel
Vite guide](https://vercel.com/docs/frameworks/frontend/vite) and [Render
Blueprint reference](https://render.com/docs/blueprint-spec).

Deploy the API first, then deploy the frontend:

1. Create a Render Blueprint from this repository's `render.yaml`. The API uses
   one `1c-2g` instance and a 1 GB persistent disk because the local runtime and
   SQLite state require a single durable instance. Render requires a paid web
   service for an attached persistent disk; review the plan before creating it.
2. Set `BIOMEDRAG_API_TOKENS` to a JSON map containing a unique, random token of
   at least 32 characters. Set `COHERE_API_KEY` if using Cohere. Initially set
   `BIOMEDRAG_CORS_ORIGINS` to `http://localhost:5173`; replace this after the
   Vercel production domain is known. Do not put these values in Git.
3. In Vercel, import the same GitHub repository and set the project root to
   `frontend`. Set `VITE_API_URL` in the Production environment and in Preview
   too if preview deployments are enabled. Use the Render service's HTTPS
   origin, such as `https://your-service.onrender.com`.
   The production build fails if this variable is missing, local, or not an
   HTTPS origin.
4. After Vercel provides the production site domain, set
   `BIOMEDRAG_CORS_ORIGINS` on Render to that exact origin (no trailing slash),
   then redeploy the API. Add a separate preview origin only if preview builds
   should be allowed to access the production API.
5. Open the deployed site, enter the configured BiomedicalRag bearer token,
   connect a model whose API key is configured on Render, and check API health
   and a synthetic query.

The API remains single-instance and single-worker. The attached disk persists
SQLite state and the Hugging Face model cache, but uploaded documents and indexes
are still held in process memory and must be uploaded again after a restart.

---

## Quick Start

### React + FastAPI dashboard (recommended)

The React application is the new dashboard frontend. The biomedical RAG pipeline,
answer checks, and research/governance services remain in Python. Configure provider
credentials only on the API server; they are never sent to the browser.

```powershell
# Install Python dependencies in your active Python 3.11 environment
pip install -r requirements.txt
$env:COHERE_API_KEY = "your-key"
$env:BIOMEDRAG_API_TOKENS = '{"researcher":"replace-with-a-unique-random-token-of-at-least-32-characters"}'
uvicorn app.main:app --reload
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Local development defaults to
`http://127.0.0.1:8000`; set `VITE_API_URL` to override it. Production builds
require a public HTTPS `VITE_API_URL`. Configure `BIOMEDRAG_CORS_ORIGINS` on the
API server with a comma-separated allowlist when using another frontend origin.
`BIOMEDRAG_API_TOKENS` must be a JSON object mapping principal IDs to unique,
random bearer tokens of at least 32 ASCII characters. A principal may temporarily
have an array of old and new tokens during rotation; both still map to the same
principal. The standalone browser app uses loopback-only local access by default,
so it does not ask you for an API bearer token. Non-local API clients still need
one of the configured bearer tokens. Set `BIOMEDRAG_LOCAL_STANDALONE_ACCESS=false`
to require bearer authentication for local browser access too. RAGGuard
observation and repair use separate server-side credentials; do not put those
integration credentials in the browser.
The health endpoint is public; other `/api` endpoints require a bearer token
except for the restricted local standalone browser path described above.
Provider credentials remain server-side, and configuration requests cannot
override them. The local standalone exception is restricted to loopback clients
and loopback browser origins; it does not grant access to remote clients.

Generate API tokens with a cryptographically secure generator, for example
`python -c "import secrets; print(secrets.token_urlsafe(32))"`. Store tokens in
the API host's secret manager or environment, never in source control. To rotate
one user's API token without an authentication outage, first deploy both tokens
for that principal, have the user enter the new token, then remove the old token
from the secret and redeploy. Token values must remain unique across principals.
During the overlap, the JSON value for that principal is an array:

```json
{"researcher":["old-api-token-replace-with-32-plus-chars","new-api-token-replace-with-32-plus-chars"]}
```

Session metadata, query/audit events, evaluations, reviews, and governance records
are persisted in SQLite at `data/biomedrag_state.sqlite3` by default. Override
the path with `BIOMEDRAG_STATE_DB`. This does not persist the active RAG service,
provider clients, uploaded document contents/index, rate-limit counters, or
request-scoped repair contexts. After an API restart, provider clients must be
reconfigured and uploaded documents must be uploaded again. Run one API worker
until those runtime objects and cross-worker writes have shared storage. The default CORS origin is
`http://localhost:5173`.
If Vite runs on another port, add its exact origin to
`BIOMEDRAG_CORS_ORIGINS` (for example, `http://127.0.0.1:5174`).

The API limits each principal to 60 requests per minute and 10 generation or
fairness requests per minute by default. Override these with
`BIOMEDRAG_RATE_LIMIT_PER_MINUTE` and
`BIOMEDRAG_QUERY_RATE_LIMIT_PER_MINUTE`. These limits are process-local; for
multi-worker or multi-instance deployments, also enforce shared rate limits at
the gateway or load balancer. Failed API authentication attempts are limited to
20 per client IP per minute, and internal RAGGuard repair requests to 60 per
client IP per minute. Session ownership is tied to the configured principal,
not to the session ID.

### Multi-worker storage decision

Do not run multiple API workers against the current in-memory session and
repair stores. For a multi-worker deployment, use PostgreSQL as the source of
truth for sessions, audit state, and repair idempotency/context; keep uploaded
files in durable object storage and rebuild or share the session indexes from
those files. Use Redis for atomic shared rate-limit counters and any transient
observation queue. Protect stored biomedical query context with access controls,
encryption at rest, and short retention. A shared rate limiter by itself is not
enough: every worker must be able to restore the same session and repair context.

The API exposes `/api/health`, session configuration, document upload, query and
retrieval, answer/retrieval evaluation, audit export, human review, security scan,
fairness screening, and operator risk endpoints. Use OpenAI or Hugging Face by
setting `OPENAI_API_KEY` or `HUGGINGFACE_API_KEY` on the API server instead.

Uploaded documents and active indexes are held in API-process memory and must be
re-uploaded after restart. SQLite-backed session and audit metadata survives
restart, but this does not make the whole session runtime durable. PII and
prompt-attack checks are heuristic and do not constitute comprehensive protection,
enterprise security certification, or clinical validation.

### Prerequisites

- Python **3.11** (required — 3.14 has LangChain/Pydantic incompatibilities)
- A Cohere API key ([free tier](https://dashboard.cohere.com/api-keys) is sufficient)

### Installation

```bash
# 1. Clone
git clone https://github.com/emekaphilian/BiomedicalRag.git
cd BiomedicalRag

# 2. Create virtual environment with Python 3.11
py -3.11 -m venv venv311           # Windows
python3.11 -m venv venv311         # Linux/Mac

# Activate
venv311\Scripts\activate           # Windows
source venv311/bin/activate        # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set provider credentials in the environment
$env:COHERE_API_KEY = "your-key"
```

### Running locally

```bash
uvicorn app.main:app --reload
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### First-time setup in the app

1. Set the selected provider's API key in the API server environment (for example, `COHERE_API_KEY`).
2. In the app, select the provider and model, then click **Connect model**. The key is not entered in the browser.
3. Upload a PDF, DOCX, or TXT file if the API has no prepared corpus available.
4. Ask a biomedical question in the chat and review the displayed evidence and warnings.

---

For optional RAGGuard observation delivery, add these server-side secrets to
the deployment that runs queries (or set the matching environment variables on
another host):

| Secret | Purpose |
|---|---|
| `RAGGUARD_URL` | RAGGuard service base URL |
| `RAGGUARD_OBSERVATION_TOKEN` | Server-side bearer credential for observations |
| `RAGGUARD_APPLICATION_ID` | Source application ID (defaults to `biomedicalrag`) |
| `RAGGUARD_ENVIRONMENT` | Deployment environment (defaults to `development`) |

Observations are queued in process memory and delivered in the background. Each
delivery has a four-second budget, up to three attempts for transient failures,
and a bounded queue of 256; a full queue drops new telemetry. The observer sends
redacted queries and operational metadata only. Missing configuration, shutdown,
queue saturation, network errors, and rejected observations do not interrupt RAG
answers. This queue is best effort and is not durable across process restarts.

Observation and repair are separate capabilities. The observation token only
authorizes delivery to RAGGuard. The optional `RAGGUARD_REPAIR_TOKEN` belongs on
the FastAPI deployment that exposes `/internal/ragguard/repairs`; it must be a
dedicated credential matching the one configured in RAGGuard. Repair runs only
after that authenticated endpoint is called and never replaces the answer already
returned to the user. Keep RAGGuard tokens in deployment secrets and do not commit them.

Repair callbacks are accepted for up to five minutes after the query. Context
contains the original question and recent conversation only while a repair is
pending; expired entries are cleaned on later access or insertion, with at most
256 entries per service. Once a result is recorded, that query context is
cleared. A `promoted` repair result means that a validated candidate scored
better for that correlated request. It does not alter the answer already
returned, session settings, or retrieval behavior for future queries. It is a
request-scoped evaluation, not a persistent retrieval-policy change. Context
remains tied to the worker that handled the query, so repairs are supported only
in a single-worker deployment until session and repair state are shared.

API user tokens support a staged overlap rotation as described above. The
observation and repair credentials are each single configured secrets in this
integration. Rotate those with a coordinated cutover: update the corresponding
credential on both services, redeploy, and verify a synthetic observation and
an authorized repair before resuming automated repair. No live RAGGuard
credentials should be placed in this repository.

---

## Configuration

Playground questions and evidence retrieval are restricted to medical and
biomedical topics. When indexed evidence is absent or fails the retrieval
relevance threshold, the API can query PubMed through NCBI E-utilities for a
small number of matching abstracts. External articles are shown with their
PubMed links and labeled as research sources that BioMed RAG has not
independently verified. Set `BIOMED_RAG_EXTERNAL_SOURCES=false` on the API
server to disable this fallback; `NCBI_EMAIL` may be set for the NCBI request
contact field.

Responses distinguish verified answers, informational answers, validation
review required, insufficient evidence, and medical safety overrides. A
validation review means relevant evidence was retrieved but the generated draft
was withheld because it did not pass configured checks. Confidence percentages
are not displayed because this pipeline does not produce calibrated confidence.

The React + FastAPI application is the canonical deployment path. Provider defaults
and request controls are defined in `app/api.py`; the active `RAGService` pipeline
settings are defined in `app/services.py` and `rag/pipeline.py`. The legacy
`configs/config.yaml` is not loaded by that path and should not be treated as an
effective runtime configuration.

The following block is a historical example only; changing it does not configure
the canonical FastAPI service:

```yaml
retrieval:
  chunk_size: 900
  chunk_overlap: 150
  top_k: 5
  mode: hybrid          # hybrid | dense | sparse
  embed_model: all-MiniLM-L6-v2
  reranker: cross-encoder/ms-marco-MiniLM-L-6-v2

generation:
  provider: cohere
  model: command-r-plus
  temperature: 0.3
  max_tokens: 1024

safety:
  confidence_threshold: 0.45
  enable_refusal: true
  refusal_phrases:
    - "I cannot answer this from the available documents."
    - "The provided documents do not contain sufficient evidence."
```

---

## Evaluation Framework

`evaluation/pubmedqa_dataset.py` adapts the locally supplied official PubMedQA
test labels and contexts for biomedical evaluation. The adversarial suite also
covers personalized dosing, unsafe medication changes, urgent symptoms, false
cure claims, and prompt injection. The previously reported 18-query results are
historical and should not be presented as results for these expanded suites.
The checks in this application are screening signals; PubMedQA task accuracy
does not establish clinical accuracy or safety.

Each generated response reports separate retrieval relevance, citation-reference,
lexical claim-support screen, answer-quality, and medical-accuracy states. A
passing lexical screen is not reported as `CLAIM_SUPPORT_VALIDATED`; that state
remains `NOT ESTABLISHED`. Medical accuracy is always reported as
`NOT ESTABLISHED` unless externally assessed through a separate clinical
validation process.

The evaluation framework lives in `evaluation/` and implements:

### Retrieval metrics (Tier 1)

```bash
python evaluation/run_retrieval_eval.py \
    --test_set data/test_set.jsonl \
    --configs dense sparse hybrid
```

| Metric | Target | Current |
|---|---|---|
| Recall@5 | ≥ 0.75 | Not currently reported |
| Recall@10 | ≥ 0.85 | Not currently reported |
| Precision@5 | ≥ 0.60 | Not currently reported |
| MRR | ≥ 0.65 | Not currently reported |
| Latency p95 | < 300ms | Not currently reported |

### Generation metrics (Tier 2)

| Metric | Target | Current |
|---|---|---|
| Exact Match | ≥ 35% | Not currently reported |
| F1 Score | ≥ 0.55 | Not currently reported |
| Grounding Rate | ≥ 80% | Not currently reported |
| Hallucination Rate | < 10% | Not currently reported |
| Refusal Accuracy | ≥ 90% | Not currently reported |

### Test set integrity

The test set is SHA-256 locked to prevent data leakage. Always run `python build_locked_test_set.py` before any evaluation, and `python evaluation/verify_test_set.py` before each run.

---

## System Design Decisions

### Why hybrid retrieval?

Dense retrieval (FAISS) excels at semantic similarity but misses exact medical terminology. BM25 catches specific drug names, disease codes, and clinical terms that embeddings may not weight highly. Reciprocal Rank Fusion combines both rankings without requiring score normalisation.

### Why configurable providers?

The API supports Cohere, OpenAI, and Hugging Face generators so deployments can
choose a provider and model. Credentials are read by the backend from environment
variables; the browser does not send provider keys. Provider availability and
model naming depend on the configured account and installed integrations.

### Why cross-encoder reranking?

Bi-encoder retrieval (FAISS) optimises for recall at the cost of precision. The cross-encoder re-scores candidate chunks using the full query–passage interaction, significantly improving precision@3. The tradeoff is latency (~50–100ms additional), which is acceptable for this use case.

### Why curated biomedical sources?

The service can index prepared local biomedical source files and documents
uploaded through the API. When enabled, PubMed abstract retrieval is a best-effort
fallback and is clearly labeled as external research material. The repository
does not include the local corpus files, so a fresh clone needs those files or
user-uploaded documents to answer from an indexed corpus.

---

## Known Limitations

- **Corpus availability and coverage:** Prepared local corpus files are not included in the repository. Without them, users need to upload documents. Local and uploaded biomedical sources can be incomplete or outdated; an optional PubMed fallback can retrieve recent abstracts but is not a substitute for clinical guidelines or validation.
- **Evaluation coverage:** Evaluation adapters and screening tools exist, but this README does not report a current end-to-end benchmark or clinical validation result.
- **Runtime durability:** Uploaded documents, indexes, provider clients, and repair contexts are process-local. Restarts require reconfiguration and re-upload; multi-worker deployment is not supported for these runtime objects.
- **Heuristic safety checks:** Refusal, PII, citation, and claim-support checks are limited screening mechanisms and may miss unsafe or unsupported output.
- **Not a diagnostic tool:** This system must never be used for clinical decision making. See [Safety & Ethics](#safety--ethics).

---

## Roadmap

### Next work
- [ ] Run and publish reproducible retrieval and generation evaluations against the current code and datasets
- [ ] Validate answer quality, refusal behavior, and safety checks with independent biomedical reviewers
- [ ] Deploy the FastAPI backend with durable shared session, document, and rate-limit storage before scaling beyond one worker
- [ ] Deploy the Vite frontend with a production API URL, CORS allowlist, and managed secrets

### Completed implementation milestones
- [x] React + TypeScript dashboard and FastAPI application boundary
- [x] Session-scoped query, document ingestion, retrieval, evaluation, audit, and governance API features
- [x] Provider configuration for Cohere, OpenAI, and Hugging Face using server-side credentials
- [x] SQLite persistence for session and audit metadata

---

## Safety & Ethics

> **⚠️ Critical:** This system is a research prototype and **must not** be used for clinical diagnosis, treatment decisions, or any form of medical advice.

- Responses are AI-generated from indexed documents and may be incomplete, outdated, or incorrect; optional PubMed fallback results are external research sources
- The system implements refusal logic for queries requesting diagnoses or clinical recommendations
- Users are shown a disclaimer on every session
- Current hallucination and clinical accuracy rates have not been established
- The project follows the Pan-Africa Center for AI Ethics guidelines (PACFAIE, 2025)

---

## Development Challenges & Solutions

| Challenge | Solution |
|---|---|
| Cohere v2 API breaking change (`system=` kwarg removed) | Migrated to `messages=[{"role":"system",...}]` format |
| LangChain v0.2+ import restructuring | Updated all imports to `langchain-community` and `langchain-core` |
| Python 3.14 / Pydantic V1 incompatibility | Pinned `python-3.11` in `runtime.txt` |
| HuggingFace model deprecations | Curated working fallback model list |
| Hallucination on adversarial queries | Confidence thresholding + query classification + refusal logic |
| BM25 + FAISS score normalisation | Replaced normalisation with Reciprocal Rank Fusion |

---

## Citation

If you use this system or reference it in academic work, please cite:

```bibtex
@misc{ogbonna2025biomedrag,
  title   = {Biomedical Retrieval-Augmented Generation System for Medical Question Answering},
  author  = {Ogbonna, Emeka Philian},
  year    = {2025},
  url     = {https://github.com/emekaphilian/Biomedical-RAG},
  note    = {MSc Research Project, University of Aveiro}
}
```

---

## Author

**Emeka Philian Ogbonna** — ML/AI Engineer  
📍 Abuja, Nigeria · Remote  
🔗 [linkedin.com/in/emekaogbonna](https://linkedin.com/in/emekaogbonna) · 💻 [github.com/emekaphilian](https://github.com/emekaphilian)

---

*Built with 🧬 for the advancement of accessible biomedical AI.*
