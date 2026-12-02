# Driver Assistance Manual Assistant — local API and interface

## Launch

From the repository root, after completing the setup in the [README](../README.md#installation):

```powershell
python -B -u api.py --port 7867 --planner ollama
```

`python app.py` starts the same unified application. `--planner` sets the **default** inference backend
(`ollama` or `huggingface`); each request may choose another. Ollama must be running (the pipeline checks
for the local `qwen2.5:3b` model at start-up). Everything binds to `127.0.0.1` only.

| What | URL |
|---|---|
| Interface (Gradio) | http://127.0.0.1:7867/ui/ (http://127.0.0.1:7867/ redirects there) |
| API base | http://127.0.0.1:7867 |
| Swagger UI | http://127.0.0.1:7867/docs |
| ReDoc | http://127.0.0.1:7867/redoc |
| OpenAPI schema | http://127.0.0.1:7867/openapi.json |

The interface is mounted at `/ui/` because the API's `GET /config` would otherwise collide with Gradio's own
`/config` route.

## Architecture

```
Browser (Gradio UI at /ui/)        Other local apps (HTTP)
          │  in-process call               │ POST /ask …
          ▼                                ▼
      ask(AskRequest)  ◄──── the single request handler (api.py) ────►  FastAPI routes
          │
      RAGService (service.py): validation · session store · execution metadata
          │
      Pipeline (pipeline.py, one instance): normalization → conversation context → routing →
          retrieval/reranking → validation/recovery → Fast | Natural | Original v4
          │                                          │
      shared indexes, embedder, reranker,       inference backend, per request:
      claim verifier (loaded once)              Ollama (HTTP)  |  Hugging Face (lazy, loaded once)
```

## Modes and backends

| mode | strategy | language-model use |
|---|---|---|
| `fast` | grounded answer composed from validated passages | none for most questions; comparison planning may call the backend |
| `natural` | Fast, plus model-written wording that is shown only if it passes verification; otherwise the Fast answer is shown and reported as a fallback | natural composition (and planning when applicable) |
| `original_v4` | the earlier v4 pipeline | grounded answer generation (Ollama only) |

| backend | notes |
|---|---|
| `ollama` | `qwen2.5:3b` via the local Ollama service |
| `huggingface` | local Transformers snapshot (Qwen2.5-3B-Instruct), loaded on first use and then reused |

Supported combinations: every mode with `ollama`; `fast` and `natural` with `huggingface`.
`original_v4` + `huggingface` is rejected with HTTP 422 (never silently substituted).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/ask` | Answer a question (see schemas) |
| GET | `/health` | Readiness, Ollama availability, whether the Hugging Face model is loaded, active sessions |
| GET | `/config` | Modes, backends, defaults, supported combinations, manuals, session limits |
| POST | `/sessions` | Create a session → `{"session_id": "…"}` (201) |
| POST | `/sessions/{id}/reset` | Clear the session's conversation context |
| DELETE | `/sessions/{id}` | Remove the session |

### `POST /ask` request

```json
{"question": "What is Lane Tracing Assist?", "mode": "natural", "backend": "ollama", "session_id": "…"}
```

`mode` defaults to `fast`; `backend` defaults to the launch default; without `session_id` a new session is
created and returned. Unknown fields are rejected.

### `POST /ask` response (fields)

| field | meaning |
|---|---|
| `answer` | the displayed answer (grounded; citations inline) |
| `session_id` | the session used |
| `status` / `response_type` | pipeline status; `answer`, `abstention`, `clarification`, `conversation`, `error` |
| `requested_mode` / `executed_mode` | what was asked / what produced the answer (`none` for clarifications) |
| `requested_backend` / `used_backends` | the selection / backends actually invoked (empty = no model call) |
| `llm_calls`, `llm_stages` | number of model calls and each stage with backend and seconds |
| `generation_attempted`, `generation_accepted`, `generation_skipped` | Natural composition outcome (null outside Natural) |
| `fallback`, `fallback_reason` | Natural answer replaced by Fast, and why (rejected by verification, or not applicable) |
| `planning` | comparison planning backend and outcome, when it ran |
| `model_initialization_seconds` | one-time Hugging Face load, if it happened in this request |
| `sources` | documents and PDF pages taken from the answer's validated citations |
| `context` | question as resolved, active features/vehicles (assumed vs confirmed), pending clarification |
| `retrieval` | manuals searched, evidence recovery |
| `timing`, `response_time_seconds` | pipeline time and total service time |

Errors: 422 (empty/invalid input, unknown mode/backend, unsupported combination), 404 (unknown or expired
session), 409 (the session is already answering), 503 (Ollama unreachable / Hugging Face cannot load).
If Ollama fails during generation the pipeline returns its own error answer (`response_type: "error"`).

## Sessions

* One session = one conversation. Conversation context (active vehicles/features, assumed vs confirmed
  interpretations, pending clarifications) is held only in the server's session store; the interface keeps
  just the session id.
* Changing mode or backend does not clear the context. `reset` clears it; `DELETE` removes the session.
* Sessions idle for 60 minutes are removed; at most 200 are kept (oldest idle first).
* Sessions are in memory: **restarting the application clears all sessions.**
* One request at a time per session (a concurrent one gets 409); requests from all sessions share one
  pipeline and run one at a time.

## Examples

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

Python (standard `httpx`, already installed with Gradio):

```python
import httpx
api = httpx.Client(base_url="http://127.0.0.1:7867", timeout=600, trust_env=False)
sid = api.post("/sessions").json()["session_id"]
r = api.post("/ask", json={"question": "How does BlueCruise work in the Mustang Mach-E?", "session_id": sid}).json()
print(r["answer"], r["executed_mode"], r["sources"])
r = api.post("/ask", json={"question": "Does it slow down?", "mode": "natural", "session_id": sid}).json()
print(r["context"]["resolved_question"], r["generation_attempted"], r["generation_accepted"], r["fallback_reason"])
```

Swagger UI: open http://127.0.0.1:7867/docs → `POST /ask` → *Try it out* → edit the example body → *Execute*.

## Local limitations

* Local, single-user-scale deployment: no authentication, no TLS, no remote access.
* Requests are processed one at a time; Natural and Original v4 requests take tens of seconds on CPU.
* The Hugging Face model needs several GB of RAM once loaded and stays loaded until the application stops.
