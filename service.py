"""Application service shared by the FastAPI routes and the Gradio interface.

One Pipeline (one copy of the indexes, embedder, reranker and verifier) serves
every request. Conversation state lives only here, in memory, keyed by session
id; restarting the application clears all sessions. Nothing in this module
changes retrieval, validation or answer composition - it dispatches requests
and reports, from the pipeline's own execution record, what actually ran.
"""
from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Any, Callable

import requests

MODES = {                      # mode id -> (enhanced pipeline, natural composition)
    "fast": (True, False),
    "natural": (True, True),
    "original_v4": (False, False),
}
MODE_LABELS = {"fast": "Fast", "natural": "Natural", "original_v4": "Original v4", "none": "None"}
BACKENDS = ("ollama", "huggingface")
BACKEND_LABELS = {"ollama": "Ollama", "huggingface": "Hugging Face"}
# Original v4 generation is implemented for Ollama only; it is rejected rather
# than silently run on another backend.
SUPPORTED = {("fast", "ollama"), ("fast", "huggingface"), ("natural", "ollama"),
             ("natural", "huggingface"), ("original_v4", "ollama")}
MAX_QUESTION_LENGTH = 1200
SESSION_IDLE_SECONDS = 60 * 60          # sessions idle for an hour are removed
MAX_SESSIONS = 200                      # bound on memory: oldest idle sessions are removed first
MAX_HISTORY_MESSAGES = 40               # 20 question/answer turns kept per session
NO_ANSWER = {"clarification": "clarification", "conversation": "conversation", "acknowledged": "conversation",
             "rejected": "conversation", "empty": "invalid", "invalid": "invalid", "cancelled": "cancelled"}


class ServiceError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class Session:
    def __init__(self, session_id: str):
        self.id = session_id
        self.created = self.last_used = time.time()
        self.history: list[dict[str, str]] = []      # conversation turns used for context resolution
        self.state: Any = None                        # conversation_context state (authoritative copy)
        self.mode: str | None = None
        self.backend: str | None = None
        self.turns = 0
        self.epoch = 0                                # incremented by reset; stale requests do not write back
        self.busy = threading.Lock()                  # one request at a time per session

    def clear(self):
        self.history, self.state, self.turns = [], None, 0
        self.epoch += 1


class SessionStore:
    def __init__(self):
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def _expire(self):
        now = time.time()
        for sid in [s.id for s in self.sessions.values()
                    if now - s.last_used > SESSION_IDLE_SECONDS and not s.busy.locked()]:
            del self.sessions[sid]
        while len(self.sessions) >= MAX_SESSIONS:
            idle = [s for s in self.sessions.values() if not s.busy.locked()]
            if not idle:
                raise ServiceError(503, "Too many active sessions; please retry shortly.")
            del self.sessions[min(idle, key=lambda s: s.last_used).id]

    def create(self) -> Session:
        with self.lock:
            self._expire()
            session = Session(uuid.uuid4().hex)
            self.sessions[session.id] = session
            return session

    def get(self, session_id: str) -> Session:
        with self.lock:
            self._expire()
            session = self.sessions.get(session_id)
            if session is None:
                raise ServiceError(404, f"Unknown or expired session: {session_id}")
            session.last_used = time.time()
            return session

    def delete(self, session_id: str) -> None:
        with self.lock:
            if self.sessions.pop(session_id, None) is None:
                raise ServiceError(404, f"Unknown or expired session: {session_id}")

    def count(self) -> int:
        with self.lock:
            return len(self.sessions)


def _backend_of(stage: str) -> str:
    return "huggingface" if stage.startswith("hf_") else "ollama"


def _clean_error(text: str) -> str:
    """Error text for API clients, without local file-system paths."""
    return re.sub(r"(?:[A-Za-z]:)?[\\/][^\s'\"]+", "<path>", str(text))[:300]


class RAGService:
    def __init__(self, pipeline, default_backend: str = "ollama"):
        self.pipeline = pipeline
        self.default_backend = default_backend
        self.sessions = SessionStore()
        self.started = time.time()

    # ------------------------------------------------------------------ info
    def config(self) -> dict[str, Any]:
        return {
            "modes": list(MODES), "default_mode": "fast",
            "backends": list(BACKENDS), "default_backend": self.default_backend,
            "supported_combinations": [{"mode": m, "backend": b} for m in MODES for b in BACKENDS if (m, b) in SUPPORTED],
            "manuals": [{"manual_id": m["manual_id"], "vehicle": m["vehicle"], "name": m["name"]}
                        for m in self.pipeline.manuals],
            "session_idle_timeout_seconds": SESSION_IDLE_SECONDS, "max_sessions": MAX_SESSIONS,
        }

    def health(self) -> dict[str, Any]:
        try:
            response = self.pipeline.http.get(self._ollama() + "/api/tags", timeout=(2, 5))
            ollama = "available" if response.ok else f"error {response.status_code}"
        except requests.RequestException:
            ollama = "unavailable"
        return {
            "status": "ready", "uptime_seconds": round(time.time() - self.started, 1),
            "index_units": len(self.pipeline.index.units), "manuals": len(self.pipeline.manuals),
            "ollama": ollama,
            "huggingface_model": "loaded" if self.pipeline.local_synthesis.loaded is not None else "not loaded (loads on first use)",
            "active_sessions": self.sessions.count(),
        }

    @staticmethod
    def _ollama():
        from pipeline import MODEL_ENDPOINT
        return MODEL_ENDPOINT

    # ------------------------------------------------------------------ ask
    def validate(self, question: str, mode: str, backend: str | None) -> tuple[str, str, str]:
        question = " ".join(str(question or "").split())
        if not question:
            raise ServiceError(422, "The question is empty.")
        if len(question) > MAX_QUESTION_LENGTH:
            raise ServiceError(422, f"The question exceeds {MAX_QUESTION_LENGTH} characters.")
        if mode not in MODES:
            raise ServiceError(422, f"Unknown mode {mode!r}; expected one of {list(MODES)}.")
        backend = backend or self.default_backend
        if backend not in BACKENDS:
            raise ServiceError(422, f"Unknown backend {backend!r}; expected one of {list(BACKENDS)}.")
        if (mode, backend) not in SUPPORTED:
            raise ServiceError(422, f"Mode {mode!r} is not supported with backend {backend!r}: "
                                    "Original v4 generation is implemented for Ollama only.")
        return question, mode, backend

    def ask(self, question: str, mode: str = "fast", backend: str | None = None,
            session_id: str | None = None, cancelled: Callable[[], bool] | None = None) -> dict[str, Any] | None:
        """Answer one question in a session. Returns None if the request was cancelled
        (the session is then left unchanged)."""
        received = time.perf_counter()
        question, mode, backend = self.validate(question, mode, backend)
        session = self.sessions.get(session_id) if session_id else self.sessions.create()
        if not session.busy.acquire(blocking=False):
            raise ServiceError(409, "This session is already answering a question; wait for it to finish.")
        try:
            enhanced, natural = MODES[mode]
            epoch = session.epoch
            started = time.perf_counter()
            try:
                record = self.pipeline.ask(question, history=list(session.history), cancelled=cancelled,
                                           enhanced=enhanced, natural=natural, state=session.state, backend=backend)
            except requests.RequestException as exc:
                raise ServiceError(503, "The local Ollama service could not be reached. Start Ollama and retry.") from exc
            except OSError as exc:
                raise ServiceError(503, f"The Hugging Face model could not be initialised: {_clean_error(exc)}") from exc
            pipeline_seconds = time.perf_counter() - started
            if (cancelled and cancelled()) or epoch != session.epoch:
                return None                                           # cancelled, or the session was reset meanwhile
            session.state = record.get("conversation_state", session.state)
            session.history = (session.history + [{"role": "user", "content": question},
                                                  {"role": "assistant", "content": record["answer"]}])[-MAX_HISTORY_MESSAGES:]
            session.mode, session.backend, session.turns = mode, backend, session.turns + 1
            session.last_used = time.time()
            response = self.describe(record, mode, backend, session.id)
            response["timing"] = {"pipeline_seconds": round(pipeline_seconds, 3),
                                  "response_time_seconds": round(time.perf_counter() - received, 3)}
            response["response_time_seconds"] = response["timing"]["response_time_seconds"]
            return response
        finally:
            session.busy.release()

    def reset(self, session_id: str) -> None:
        """Clear the session's conversation immediately; an answer still in
        progress for it is discarded instead of being written back."""
        self.sessions.get(session_id).clear()

    # ------------------------------------------------------------------ execution metadata
    def describe(self, record: dict[str, Any], mode: str, backend: str, session_id: str) -> dict[str, Any]:
        """Execution metadata derived from the pipeline's own record of this request."""
        calls = record.get("inference_calls", [])
        stages = [{"stage": c.get("stage", ""), "backend": _backend_of(c.get("stage", "")),
                   "seconds": round(c.get("seconds", 0.0), 3)} for c in calls]
        status = record.get("status", "")
        answer = record.get("answer", "")
        if status in NO_ANSWER:
            response_type = NO_ANSWER[status]
        elif status == "error":
            response_type = "error"
        elif status == "insufficient_evidence" or answer.startswith(("I couldn't establish", "The indexed manual passages do not")):
            response_type = "abstention"
        else:
            response_type = "answer"
        backend_used = record.get("answer_backend")
        if response_type in ("clarification", "conversation", "invalid", "cancelled"):
            executed = "none"                                         # no answer strategy ran
        elif mode == "original_v4":
            executed = "original_v4"
        elif backend_used == "verified_natural":
            executed = "natural"
        else:
            executed = "fast"
        attempted = any("natural_composition" in s["stage"] for s in stages)
        accepted = bool(record.get("natural_generation_accepted")) if attempted else None
        fallback, reason, skipped = False, None, None
        if mode == "natural":
            if attempted:
                fallback = not accepted
                reason = record.get("natural_fallback_reason") if not accepted else None
            else:
                skipped = True
                if response_type in ("clarification", "conversation", "invalid", "cancelled"):
                    reason = "No answer was composed: the reply is a clarification or conversational response."
                elif response_type in ("abstention", "error"):
                    reason = "No validated evidence to compose from: the reply is an abstention."
                elif record.get("natural_generation_enabled") is None:
                    reason = "The answer was completed from validated evidence before the composition stage."
                else:
                    reason = ("Natural composition applies to synthesized answers; this question was answered "
                              "directly from validated evidence.")
                fallback = response_type == "answer"
        planning = next((s for s in stages if "planning" in s["stage"]), None)
        citations = record.get("citations") or []
        sources: dict[str, dict[str, Any]] = {}
        for c in citations:
            entry = sources.setdefault(c["manual_id"], {
                "document": c.get("manual_name"),
                "vehicle": self.pipeline.manual_by_id.get(c["manual_id"], {}).get("vehicle"),
                "pages": set()})
            entry["pages"].update(c.get("pdf_pages") or [])
        context = record.get("context") or {}
        state = record.get("conversation_state") or {}
        recovery = record.get("recovery") or {}
        return {
            "answer": answer,
            "session_id": session_id,
            "status": status,
            "response_type": response_type,
            "requested_mode": mode,
            "executed_mode": executed,
            "requested_backend": backend,
            "used_backends": sorted({s["backend"] for s in stages}),
            "llm_calls": len(stages),
            "llm_stages": stages,
            "generation_attempted": attempted if mode == "natural" else None,
            "generation_accepted": accepted,
            "generation_skipped": skipped,
            "fallback": fallback,
            "fallback_reason": _clean_error(reason) if reason else None,
            "planning": None if planning is None else {
                "backend": planning["backend"], "succeeded": record.get("planning_succeeded"),
                "fallback_reason": _clean_error(record["planning_fallback_reason"]) if record.get("planning_fallback_reason") else None},
            "model_initialization_seconds": round(record["hf_load_seconds"], 2) if record.get("hf_load_seconds") else None,
            "sources": [dict(v, pages=sorted(v["pages"])) for v in sources.values()],
            "context": {
                "resolved_question": record.get("normalized_question", record.get("question")),
                "resolution": context.get("status"),
                "normalization": (record.get("normalization") or {}).get("status"),
                "active_features": [{"name": f["display"], "status": f["status"]} for f in state.get("active_features", [])],
                "active_vehicles": [v["name"] for v in state.get("active_vehicles", [])],
                "pending_clarification": bool(state.get("pending")),
            },
            "retrieval": {
                "manuals_searched": (record.get("route") or {}).get("manual_ids"),
                "recovery_triggered_for": recovery.get("triggered_for") or [],
            },
            "error": _clean_error(record["error"]) if record.get("error") else None,
        }
