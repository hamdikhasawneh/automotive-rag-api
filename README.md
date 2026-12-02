# Automotive RAG API

A local, context-aware retrieval-augmented generation (RAG) application that answers questions about five vehicle driver-assistance manuals. It exposes a FastAPI interface and a Gradio dashboard. Every answer is grounded in validated manual passages with PDF page citations. Three execution strategies are available, and each response reports which strategy and which inference backend actually produced it.

This is the final application of a four-repository project (see [Related projects](#related-projects)). It runs fully offline on a CPU-only Windows laptop once the documents and models are in place.

![Execution transparency in the dashboard](docs/images/execution_transparency.png)

*A Natural-mode request: the model-written draft was rejected by verification, so the grounded Fast answer is shown. The footer reports exactly that.*

---

## Contents

1. [Problem statement](#problem-statement)
2. [Technical objectives](#technical-objectives)
3. [Architecture](#architecture)
4. [Answer modes and inference backends](#answer-modes-and-inference-backends)
5. [Methodology: how a question is answered](#methodology-how-a-question-is-answered)
6. [Technologies](#technologies)
7. [Repository structure](#repository-structure)
8. [Installation](#installation)
9. [Usage](#usage)
10. [API reference](#api-reference)
11. [Example inputs and outputs](#example-inputs-and-outputs)
12. [Evaluation methodology and measured results](#evaluation-methodology-and-measured-results)
13. [Known limitations](#known-limitations)
14. [Development timeline](#development-timeline)
15. [Related projects](#related-projects)

---

## Problem statement

Owner's manuals and quick-reference guides describe driver-assistance features in dense, vehicle-specific language. They mix operating conditions, equipment qualifiers ("if equipped"), warnings and exceptions. A general-purpose chatbot answering from memory can attribute a feature to the wrong vehicle, drop a safety condition or invent a capability.

The goal was a local assistant that answers only from the supplied documents. It must cite the exact pages, keep conditions and negations intact, say when the documents do not establish an answer, and run on an ordinary CPU-only laptop without cloud services.

## Technical objectives

- Answer from five heterogeneous PDFs (an excerpt, quick-reference guides, a multi-model feature guide) with correct vehicle ownership of every statement.
- Prefer grounded, verifiable output over fluent but unverifiable prose; abstain when evidence is missing.
- Understand imperfect questions: misspelled feature names, unknown abbreviations, follow-ups such as "Can it work without cruise control?".
- Offer several execution strategies (deterministic, model-written, legacy) and report truthfully which one produced each answer.
- Provide an API that other applications can use, with isolated multi-turn sessions, and a dashboard that uses the same code path.
- Stay local: no external APIs, no cloud inference, CPU-only.

---

## Architecture

```mermaid
flowchart TB
    UI["Gradio dashboard (/ui/)"] -->|in-process call| H
    EXT["External API clients"] -->|"HTTP: POST /ask, /sessions, ..."| R["FastAPI routes"]
    R --> H["Shared request handler: ask(AskRequest)"]
    H --> S["RAGService: request validation, session store, execution metadata"]
    S --> P["Shared RAG engine (one Pipeline instance)"]
    subgraph ENGINE["Pipeline"]
        direction TB
        N["Query normalization"] --> C["Conversation context"]
        C --> V["Vehicle and feature routing"]
        V --> Q["Requirement identification"]
        Q --> HR["Hybrid retrieval: MiniLM + BM25 + RRF"]
        HR --> X["Cross-encoder reranking"]
        X --> E["Evidence validation and coverage"]
        E --> SR["Bounded semantic recovery"]
    end
    P --> ENGINE
    ENGINE --> M{"Execution strategy"}
    M -->|Fast| F["Controlled synthesis + deterministic presentation"]
    M -->|Natural| NA["Model-written draft + verification, fallback to Fast"]
    M -->|Original v4| O["v4 evidence selection + extractive answer"]
    F -.->|"planning, when needed"| B["Inference backend: Ollama or Hugging Face"]
    NA --> B
    O -->|Ollama only| B
    F --> OUT["Structured response: answer, sources, execution metadata"]
    NA --> OUT
    O --> OUT
```

Key properties, verified against the code:

- **One process, one engine.** `api.py` creates the FastAPI application, loads one `Pipeline` and mounts the Gradio interface into it with `gradio.mount_gradio_app`. The indexes, embedding model, reranker and NLI verifier are loaded once and shared by every request and every mode.
- **One request handler.** `POST /ask` and the dashboard call the same `ask(AskRequest)` function. The dashboard calls it in-process and never makes an HTTP request to its own server. That avoids self-calls, deadlocks and duplicate model loading.
- **One authoritative session store.** Conversation state lives only in `RAGService` (`service.py`). The dashboard keeps just the session id in `gr.State`.
- **Strategy is separate from backend.** The mode selects *how* an answer is composed. The backend selects *which local LLM runtime* executes the steps that need a language model.
- **Sequential inference.** The pipeline holds a lock, so requests run one at a time. Each session accepts one request at a time (HTTP 409 otherwise).

The interface is mounted at `/ui/` because the API's `GET /config` would otherwise collide with Gradio's own `/config` route. `http://127.0.0.1:7867/` redirects to `/ui/`.

---

## Answer modes and inference backends

### Fast (default, recommended)

- Controlled grounded answering: validated facts are taken from source-owned manual units and arranged by a deterministic, question-aware presenter (comparison tables, yes/no leads, conditions kept with their features).
- No LLM call for most questions. When a multi-group comparison needs ordering and the deterministic presenter does not apply, a small planning call orders fact IDs on the selected backend. The planner never writes answer text.

### Natural (experimental)

- Asks the LLM to write fluent prose from the validated facts. Every sentence must carry fact IDs.
- The draft is verified with rule-based checks (numbers, units, negations, qualifiers, vehicle ownership) and an NLI cross-encoder (entailment >= 0.90, contradiction <= 0.05).
- If verification rejects the draft, the grounded Fast answer is shown and the response reports `fallback: true` with the reason. In the final evaluation every Natural draft was rejected (see results). The mode is kept because the transparency is the point: it shows exactly when and why model-written prose was not trusted.
- Generation is skipped, and reported as skipped, for clarifications, abstentions and answers completed before the composition stage.

### Original v4 (compatibility)

- The earlier v4 pipeline: Qwen selects evidence passages by ID and the answer is built extractively from the selected source text, with citations.
- Ollama only. `original_v4` with `huggingface` is rejected with HTTP 422 instead of silently running on another backend.

### Supported combinations

| Mode | `ollama` | `huggingface` |
|---|:---:|:---:|
| `fast` | yes | yes (planning calls, when they occur) |
| `natural` | yes | yes |
| `original_v4` | yes | no (HTTP 422) |

| Backend | Model | Notes |
|---|---|---|
| Ollama | `qwen2.5:3b` (Q4_K_M, 3.1B parameters) | temperature 0, context 4096, 6 threads, batch 128 |
| Hugging Face Transformers | `Qwen/Qwen2.5-3B-Instruct` (revision `aa8e7253`), PyTorch CPU, `dtype="auto"` (bfloat16 weights) | greedy decoding; loaded lazily on first use and then reused (about 6 GB of additional memory) |

---

## Methodology: how a question is answered

| Stage | Module | What it does |
|---|---|---|
| Ingestion | `ingest.py`, `manuals.json` | PyMuPDF extraction with per-manual profiles: column detection from text geometry, heading grouping, table cells read from their PDF rectangles, equipment footnotes retained. Each unit records manual, vehicle, section, PDF page and source hash. 597 units from 135 pages. |
| Query normalization | `query_normalization.py` | Vocabulary is derived from the corpus: vehicle names, abbreviation/expansion pairs written in the manuals ("LTA (Lane Tracing Assist)") and feature-heading words. Damerau-Levenshtein distance proposes spelling candidates. When several candidates remain, the cross-encoder scores them against the rest of the question. Outcomes: confident correction, conditional answer ("You may be referring to ..."), clarification, or unchanged. |
| Conversation context | `conversation_context.py` | Session state holds active vehicles and features (assumed, confirmed or explicit), pending clarifications and rejected interpretations. Follow-ups ("its", "this system", "what happens if ...") are rewritten into self-contained questions. Explicit references in the current question override the context. |
| Routing | `routing.py` | Vehicle aliases, comparison detection, scoped search versus answer scope. |
| Requirement identification | `requirements_grounding.py` | Splits a question into per-vehicle requirements (feature, intent) and resolves feature ownership from section headings. |
| Hybrid retrieval | `retrieval.py` | `all-MiniLM-L6-v2` embeddings and BM25, fused with reciprocal rank fusion (k = 60), then `ms-marco-MiniLM-L-6-v2` cross-encoder reranking. |
| Evidence validation | `pipeline.py`, `grounding.py`, `answer_support.py` | Coverage per requirement, typed answer support (a price question needs a price), source ownership, universal-scope checks, negative evidence handling. |
| Semantic recovery | `evidence_recovery.py` | One bounded extra retrieval pass when a requirement has no validated evidence, still subject to the same validation. |
| Composition | `controlled_synthesis.py`, `answer_presentation.py`, `natural_composition.py`, `semantic_verification.py`, `hf_generation.py` | Fast, Natural or Original v4 as described above. |
| Service and API | `service.py`, `api.py`, `app.py` | Validation, sessions, execution metadata, routes and dashboard. |

Damerau-Levenshtein and the cross-encoder do different jobs. The edit distance finds *spelling* candidates: "LTS" is one edit from "LTA". The cross-encoder judges *semantic* fit with the rest of the question. It is only used when spelling alone cannot decide, for example when "LSA" is equally close to LTA, LCA and LDA.

---

## Technologies

Python 3.14 · FastAPI · Uvicorn · Pydantic · Gradio 6 · PyMuPDF · sentence-transformers (MiniLM embeddings, MS MARCO and NLI cross-encoders) · rank-bm25 · PyTorch (CPU) · Hugging Face Transformers · Ollama (Qwen2.5 3B).

---

## Repository structure

```text
automotive-rag-api/
├── api.py                    # FastAPI app, schemas, routes, Gradio mounting, launch
├── service.py                # RAGService: validation, sessions, execution metadata
├── app.py                    # Gradio dashboard (calls the API handler in-process)
├── pipeline.py               # the RAG engine and the three execution strategies
├── conversation_context.py   # structured multi-turn context
├── query_normalization.py    # spelling, abbreviation and clarification handling
├── requirements_grounding.py # requirement identification and feature ownership
├── retrieval.py              # hybrid retrieval and reranking
├── evidence_recovery.py      # bounded semantic recovery
├── controlled_synthesis.py   # Fast-mode synthesis and planning
├── answer_presentation.py    # deterministic, question-aware presentation
├── natural_composition.py    # Natural-mode prompt, schema and rendering
├── semantic_verification.py  # NLI verification (MiniLM2)
├── hf_generation.py          # lazy Hugging Face Transformers backend
├── ingest.py, manuals.json   # PDF ingestion and the manual registry
├── grounding.py, answer_support.py, routing.py, legacy_rules.py, ...
├── scripts/
│   ├── download_models.py    # pinned model snapshots into ./models
│   └── check_setup.py        # verifies manuals, models, corpus and Ollama
├── tests/                    # 39 offline regression tests
├── evaluation/               # frozen question sets and keys (no raw outputs)
└── docs/
    ├── API_USAGE.md
    ├── MANUALS.md
    ├── images/
    └── reports/
```

Some modules are historical diagnostic and evaluation drivers kept with the application (`freeze.py`, `holdout_run.py`, `nli_replay.py`, `run_live_questions.py`, `offline_regression_checks.py`). They are not needed to run the application.

---

## Installation

A fresh clone is **not immediately runnable**. The manuals and model weights are not redistributed. The steps below obtain them and build the local index.

**Requirements:** Windows 10/11 x64 (tested), Python 3.14 (tested; 3.11+ likely to work, not tested), about 3 GB free disk space, 8 GB RAM. Add 6 GB of disk space and 8 GB of RAM if you want the optional Hugging Face backend. [Ollama](https://ollama.com) must be installed.

```powershell
# 1. Clone
git clone https://github.com/hamdikhasawneh/automotive-rag-api.git
cd automotive-rag-api

# 2. Create a Python environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Obtain the five manuals (see docs/MANUALS.md) and place them in .\manuals\
#    (or set $env:RAG_MANUALS_DIR to the folder that contains them)

# 5. Obtain the models
python scripts\download_models.py          # embedder, reranker, NLI (pinned revisions)
python scripts\download_models.py --with-hf-llm   # optional: Qwen2.5-3B-Instruct for backend=huggingface
ollama pull qwen2.5:3b

# 6. Build the document corpus (the vector cache is built automatically on first start)
python ingest.py

# 7. Make sure Ollama is running (the pipeline checks for qwen2.5:3b at start-up)
ollama serve      # if it is not already running as a service

# 8. Verify the setup
python scripts\check_setup.py

# 9. Run the offline regression tests
python -m unittest discover -s tests -p "test_*.py"
```

Paths can be overridden with `RAG_MANUALS_DIR`, `RAG_MODEL_CACHE` and `RAG_HF_LLM_DIR` (see `environment.py`). At runtime the application is fully offline: it sets `HF_HUB_OFFLINE=1` and reads only local snapshots.

## Usage

```powershell
python -B -u api.py --port 7867 --planner ollama
```

| What | URL |
|---|---|
| Gradio dashboard | http://127.0.0.1:7867/ (redirects to `/ui/`) |
| Swagger UI | http://127.0.0.1:7867/docs |
| ReDoc | http://127.0.0.1:7867/redoc |
| OpenAPI schema | http://127.0.0.1:7867/openapi.json |

`--planner` sets the default backend; each request can choose another. The server binds to `127.0.0.1` only. In the dashboard, choose the mode and backend under **Answer mode and settings**. Every answer shows a compact execution summary and a collapsible *Execution details* section.

---

## API reference

Full details: [docs/API_USAGE.md](docs/API_USAGE.md). The OpenAPI schema at `/openapi.json` is generated from the Pydantic models in `api.py`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/ask` | Answer a question |
| GET | `/health` | Readiness, Ollama availability, whether the Hugging Face model is loaded, active sessions |
| GET | `/config` | Modes, backends, defaults, supported combinations, manuals, session limits |
| POST | `/sessions` | Create a session (201, returns `session_id`) |
| POST | `/sessions/{session_id}/reset` | Clear the session's conversation context |
| DELETE | `/sessions/{session_id}` | Remove the session |

**Request** (`AskRequest`, unknown fields rejected):

```json
{"question": "What is Lane Tracing Assist?", "mode": "natural", "backend": "ollama", "session_id": "…"}
```

`mode` is one of `fast` (default), `natural` or `original_v4`. `backend` is `ollama` or `huggingface`; it defaults to the launch default. Without `session_id` a new session is created and returned.

**Response** (`AskResponse`):

| Field | Meaning |
|---|---|
| `answer` | Displayed answer with inline citations |
| `status`, `response_type` | Pipeline status; `answer`, `abstention`, `clarification`, `conversation`, `invalid`, `cancelled` or `error` |
| `requested_mode`, `executed_mode` | What was asked for, and what produced the answer (`none` for clarifications) |
| `requested_backend`, `used_backends` | The selection, and the backends actually invoked (empty = no LLM call) |
| `llm_calls`, `llm_stages` | Number of model calls; each stage with backend and seconds |
| `generation_attempted`, `generation_accepted`, `generation_skipped` | Natural composition outcome (null outside Natural) |
| `fallback`, `fallback_reason` | Natural answer replaced by Fast, and why |
| `planning` | Planning backend and outcome, when planning ran |
| `model_initialization_seconds` | One-time Hugging Face load, when it happened in this request |
| `sources` | Document, vehicle and PDF pages taken from the answer's validated citations |
| `context` | Question as resolved, active features (with assumed or confirmed status), vehicles, pending clarification |
| `retrieval` | Manuals searched; evidence recovery |
| `timing`, `response_time_seconds` | Pipeline time and total service time |
| `error` | Sanitized error text (no local paths), when applicable |

**Errors:** 422 for empty or invalid input, unknown mode or backend, or an unsupported combination. 404 for an unknown or expired session. 409 when the session is already answering. 503 when Ollama is unreachable or the Hugging Face model cannot load. No backend is ever substituted silently.

**Sessions:** each session holds its own conversation context. Changing mode or backend does not clear it. Reset clears it, and delete removes the session. Sessions idle for 60 minutes are removed; at most 200 are kept. Sessions are stored in memory, so **restarting the application clears them**.

### Examples

PowerShell:

```powershell
$base = "http://127.0.0.1:7867"
$sid  = (Invoke-RestMethod -Method Post "$base/sessions").session_id
$body = @{ question = "What is the LTS feature?"; mode = "fast"; session_id = $sid } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post "$base/ask" -ContentType "application/json; charset=utf-8" -Body $body
$r.answer; $r.executed_mode; $r.used_backends
$body = @{ question = "Can it work without cruise control?"; mode = "natural"; session_id = $sid } | ConvertTo-Json
(Invoke-RestMethod -Method Post "$base/ask" -ContentType "application/json; charset=utf-8" -Body $body).context
Invoke-RestMethod -Method Post "$base/sessions/$sid/reset"
```

Python (`httpx`, installed with Gradio):

```python
import httpx

api = httpx.Client(base_url="http://127.0.0.1:7867", timeout=600, trust_env=False)
sid = api.post("/sessions").json()["session_id"]
r = api.post("/ask", json={"question": "How does BlueCruies work in the Mustang Mach-E?", "session_id": sid}).json()
print(r["answer"], r["executed_mode"], r["sources"])
r = api.post("/ask", json={"question": "Does it slow down?", "mode": "natural", "session_id": sid}).json()
print(r["context"]["resolved_question"], r["generation_attempted"], r["generation_accepted"], r["fallback_reason"])
```

Raw HTTP:

```http
POST /ask HTTP/1.1
Host: 127.0.0.1:7867
Content-Type: application/json

{"question": "What is the towing capacity of the Porsche Cayenne?", "mode": "fast"}
```

Swagger UI: open http://127.0.0.1:7867/docs, expand `POST /ask`, select *Try it out*, edit the example body and select *Execute*.

---

## Example inputs and outputs

The responses below are from the application. Answer text is shortened here; the application returns the full cited passages.

| Input (same session) | Resolved question | Outcome |
|---|---|---|
| "What is the LTS feature?" | "What is the LTA feature?" | Conditional answer: *"The supplied manuals do not identify a feature called "LTS". You may be referring to **LTA (Lane Tracing Assist)** — if so:"*, followed by cited Toyota passages (PDF pp. 14, 17) |
| "What are its operating conditions?" | "What are the LTA (Lane Tracing Assist) operating conditions in the Toyota Land Cruiser?" | Answer with the notice *"Still assuming "LTS" means LTA"* (the interpretation remains **assumed**, not confirmed) |
| "Can it work without cruise control?" | "Can LTA (Lane Tracing Assist) work without cruise control in the Toyota Land Cruiser?" | Includes *"If the dynamic radar cruise control is not operating, the function will not operate."* (PDF p. 14) |

Other documented behaviour:

- **Spelling:** "How does BlueCruies work in the Mustang Mach-E?" is corrected to BlueCruise ("Interpreting "BlueCruies" as "BlueCruise"") and answered from the Mach-E guide (PDF p. 23). The follow-up "Does it slow down?" resolves to "Does BlueCruise slow down in the Ford Mustang Mach-E?".
- **Ambiguity:** "What is LSA in Toyota?" asks *"Did you mean LTA (Lane Tracing Assist), LCA (Lane Change Assist) or LDA (Lane Departure Alert)?"*. A bare "Yes." asks the user to name one, and "LTA." answers about LTA. "How does LSA keep Toyota centered in its lane?" is resolved confidently to LTA, because the context words separate the candidates.
- **Safety gating:** operating instructions about an unconfirmed interpretation ("How do I turn off LTS in the Toyota?") ask for confirmation first.
- **Unsupported information:** "What is the towing capacity of the Porsche Cayenne?" returns *"I couldn't establish the requested information from the supplied manuals."*

---

## Evaluation methodology and measured results

All measurements were taken on one laptop: Windows 11 x64, Intel Core i7-1185G7 (4 cores, 8 threads), 31.7 GB RAM, CPU-only inference. Power state and background load were not controlled. Single requests are individual observations, not averages. Different evaluation sets are reported separately and are never combined into one accuracy figure. Answer quality was judged by comparing outputs with predefined keys and the source PDFs; this was not a blinded external review.

### Final API integration (measured)

| Check | Result |
|---|---|
| Offline regression tests | 39/39 passed |
| Negative controls (unsupported questions, fresh and mid-conversation) | 6/6 abstained |
| 40-question normalization regression set | 0 decision changes, 0 answer changes |
| Previous conditional-answer and context frozen sets | No changes |
| Live suites through the dashboard (four suites) | Identical displayed answers, apart from the new execution footer |
| API overhead (client wall time minus server pipeline time, 10 questions) | median 2.3 ms, maximum 3.5 ms |
| Repeated mode switching in one session (Fast → Natural → Original v4 → Fast) | Each request executed the selected strategy |
| Backend switching (Natural on Ollama and on Hugging Face) | Actual backend confirmed from the recorded inference stages |
| Session isolation (two interleaved sessions) | No shared context |
| Conversational continuity across mode changes | Feature and vehicle context preserved |
| Protected project files (integrity check) | 720 verified unchanged |

**Individual measured examples: "What is Lane Tracing Assist?"**

| Mode | Backend | LLM calls | Response time | Outcome |
|---|---|---:|---:|---|
| Fast | none | 0 | 0.13 s | Grounded answer |
| Natural | Ollama | 1 | 17.2 s | Draft rejected by verification ("Each factual sentence must carry its own fact IDs."); Fast answer shown |
| Original v4 | Ollama | 1 | 9.1 s | v4 extractive answer |

**Hugging Face backend (Natural, same question):**

| Measurement | Value |
|---|---|
| Model initialization (first use) | about 8 s (7.99 s) |
| Additional application memory after loading | about 6 GB (1,214 MB to 7,197 MB resident) |
| Warm CPU generation, end to end | 117 s to 309 s across the measured requests (124.8 s, 133.1 s, 308.7 s) |
| Natural drafts accepted | 0 of the attempted drafts |

One additional request recorded 75,933 s because the laptop went to sleep during generation. Windows logged the sleep and resume. That value is excluded from all statistics; the request was repeated and measured at 308.7 s.

### Query understanding and conversational context (frozen, independent sets)

| Evaluation | Result | Notes |
|---|---|---|
| 40-question normalization set | 21/21 corrections correct (precision 100%); 15/15 left unchanged where expected | Development and regression set |
| Conditional-answer frozen set (32 scenarios, 43 turn decisions) | 34/43 decisions as expected | 8 of the 9 mismatches were expectation errors ("TLA" is genuinely ambiguous); 1 unjustified assumption remains |
| Multi-turn context frozen set (12 conversations, 48 turns) | 43/48 context resolutions; 19/22 expected answer terms present | Mismatches concentrated in one conversation after an expectation error; one genuine gap remains (see limitations) |

The question sets are in [`evaluation/sets/`](evaluation/sets/).

### Earlier strategy evaluations

[`docs/reports/FINAL_V5_REPORT.md`](docs/reports/FINAL_V5_REPORT.md) documents the Natural-composition acceptance work. On five targeted live questions none of the drafts passed verification, and the 15-question independent acceptance set exposed missed answers and a safety-relevant omission. These findings are why controlled grounded synthesis (Fast) became the default. Older reports reference run records that are not published.

---

## Known limitations

- **Natural generation:** every attempted Natural draft in the final API evaluation was rejected by verification, so Natural mode usually returns the Fast answer. This is reported transparently, not hidden.
- **Hugging Face on CPU:** inference is slow (minutes per answer) and adds about 6 GB of memory until the application restarts.
- **Original v4** is Ollama-only.
- **Sequential processing:** requests are processed one at a time; Natural and Original v4 requests take tens of seconds.
- **In-memory sessions:** sessions are lost on restart (idle timeout 60 minutes, at most 200 sessions).
- **Imperfect evaluations:** the conditional-answer and context evaluations are imperfect. Examples: one unjustified assumption ("merge into the next lane" is assumed to mean LTA), and a pronoun asked right after an unanswered clarification still searches all manuals.
- **Document-bound answers:** answers are limited to the supplied documents. Several are quick-reference guides or excerpts, so a feature that is not described may still exist on the vehicle.
- **Retrieval completeness:** some answers are incomplete or have misleading yes/no leads (for example, a "No." lead where the manual describes a partial capability).
- **Demonstration only:** the application was evaluated for supervised local demonstration. It is **not** validated for production deployment or for safety-critical automotive use. Use the original manuals for operational and safety decisions.
- **No security layer:** no authentication, TLS or multi-user hardening. It binds to localhost only.

---

## Development timeline

```mermaid
timeline
    title From a notebook to an API (dates from project records, 2026)
    11-15 Nov : Toyota notebook RAG : PDF extraction, chunking, BM25 + embeddings + RRF, cross-encoder reranking (rag-retrieval-experiments)
    15-17 Nov : Local LLM evaluation : Granite 4.0 Micro vs Qwen2.5 3B, GPU/Vulkan and selector experiments (local-llm-benchmarks)
    18-25 Nov : Five-manual Qwen engine v0-v4 : layout-aware ingestion, vehicle routing, evidence selection, verification, repairs (advanced-rag-engine)
    26 Nov - 1 Dec : v5 intelligence : requirement grounding, controlled synthesis, semantic recovery, normalization, conversational context (advanced-rag-engine)
    1-2 Dec : API integration : FastAPI, shared handler, per-request backends, execution transparency (this repository)
```

---

## Related projects

| # | Repository | Role |
|---|---|---|
| 1 | [rag-retrieval-experiments](https://github.com/hamdikhasawneh/rag-retrieval-experiments) | Foundations: document processing, chunking, semantic and hybrid retrieval, reranking |
| 2 | [local-llm-benchmarks](https://github.com/hamdikhasawneh/local-llm-benchmarks) | Research and evaluation: Granite vs Qwen, Ollama vs Transformers, CPU latency and memory |
| 3 | [advanced-rag-engine](https://github.com/hamdikhasawneh/advanced-rag-engine) | Intelligence and optimization: grounding, verification, query understanding, conversation |
| 4 | **automotive-rag-api** (this repository) | Final integrated application |

## Documents, models and rights

- The five manuals are third-party publications from their manufacturers and are **not** included. [docs/MANUALS.md](docs/MANUALS.md) lists the exact titles, filenames and SHA-256 hashes. Raw evaluation outputs are not published because they contain long verbatim manual extracts.
- Model weights are not included. Each model is subject to its own license; see its model card.
- This repository is a personal portfolio project. It is not affiliated with or endorsed by any vehicle manufacturer or employer. No open-source license has been granted yet; all rights are reserved by the author.
