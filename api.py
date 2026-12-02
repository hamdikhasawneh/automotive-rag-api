"""Unified local application: FastAPI routes + the Gradio interface in one process.

    python -B -u api.py --port 7867 --planner ollama

  http://127.0.0.1:7867/        -> redirects to the Gradio interface at /ui/
  http://127.0.0.1:7867/docs    -> Swagger UI      /redoc -> ReDoc      /openapi.json

One Pipeline (indexes, embedder, reranker, verifier) is loaded once and shared
by every route and by the Gradio callbacks, which call the same request handler
in-process (no HTTP self-calls). Bound to 127.0.0.1 only. Sessions are held in
memory and are cleared when the application restarts.
"""
from environment import configure
configure()

import argparse
from typing import Any, Literal

from fastapi import FastAPI, Path
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from service import BACKENDS, MAX_QUESTION_LENGTH, MODES, RAGService, ServiceError

Mode = Literal["fast", "natural", "original_v4"]
Backend = Literal["ollama", "huggingface"]


# ---------------------------------------------------------------------- schemas
class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"question": "What is Lane Tracing Assist?", "mode": "fast", "backend": "ollama", "session_id": None}]})
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH, description="The user's question.")
    mode: Mode = Field("fast", description="Answer strategy: fast, natural or original_v4.")
    backend: Backend | None = Field(None, description="Inference backend for steps that use a language model; "
                                                      "omitted = the launch default.")
    session_id: str | None = Field(None, description="Session from POST /sessions. Omitted = a new session is "
                                                     "created and returned (single question, no prior context).")


class Source(BaseModel):
    document: str | None
    vehicle: str | None
    pages: list[int]


class Stage(BaseModel):
    stage: str
    backend: Backend
    seconds: float


class Planning(BaseModel):
    backend: Backend
    succeeded: bool | None
    fallback_reason: str | None


class FeatureContext(BaseModel):
    name: str
    status: str


class Context(BaseModel):
    resolved_question: str | None
    resolution: str | None
    normalization: str | None
    active_features: list[FeatureContext]
    active_vehicles: list[str]
    pending_clarification: bool


class Retrieval(BaseModel):
    manuals_searched: list[str] | None
    recovery_triggered_for: list[str]


class Timing(BaseModel):
    pipeline_seconds: float
    response_time_seconds: float


class AskResponse(BaseModel):
    answer: str
    session_id: str
    status: str = Field(description="Pipeline status, e.g. grounded_answer, partial_answer, insufficient_evidence, clarification.")
    response_type: Literal["answer", "abstention", "clarification", "conversation", "invalid", "cancelled", "error"]
    requested_mode: Mode
    executed_mode: Literal["fast", "natural", "original_v4", "none"] = Field(
        description="Strategy that produced the displayed answer ('none' for clarifications/conversational replies).")
    requested_backend: Backend
    used_backends: list[Backend] = Field(description="Backends actually invoked for this request (empty = no LLM call).")
    llm_calls: int
    llm_stages: list[Stage]
    generation_attempted: bool | None = Field(description="Natural mode only: whether natural composition was invoked.")
    generation_accepted: bool | None = Field(description="Whether the natural composition passed verification.")
    generation_skipped: bool | None = Field(description="Natural mode only: composition was not attempted (see fallback_reason).")
    fallback: bool
    fallback_reason: str | None
    planning: Planning | None
    model_initialization_seconds: float | None = Field(description="One-time Hugging Face model load, when it happened in this request.")
    sources: list[Source]
    context: Context
    retrieval: Retrieval
    error: str | None
    timing: Timing
    response_time_seconds: float


class SessionCreated(BaseModel):
    session_id: str


class Message(BaseModel):
    detail: str


# ---------------------------------------------------------------------- application
def create_app(service: RAGService) -> FastAPI:
    app = FastAPI(
        title="Driver Assistance Manual Assistant API",
        version="1.0",
        description=("Local, offline question answering over five supplied vehicle manuals. Answers are grounded "
                     "in validated manual passages; execution metadata reports what actually ran. Sessions are "
                     "kept in memory and are cleared when the application restarts."),
    )

    @app.exception_handler(ServiceError)
    def service_error(_, exc: ServiceError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    def ask(request: AskRequest, cancelled=None) -> dict[str, Any] | None:
        """The single request handler, used by POST /ask and by the Gradio interface."""
        return service.ask(request.question, request.mode, request.backend, request.session_id, cancelled)

    app.state.ask = ask
    app.state.service = service
    errors = {404: {"model": Message}, 409: {"model": Message}, 422: {"model": Message}, 503: {"model": Message}}

    @app.post("/ask", response_model=AskResponse, responses=errors, tags=["answers"])
    def post_ask(request: AskRequest):
        """Answer a question. Invalid modes/backends, unsupported combinations (original_v4 with
        huggingface), unknown sessions and busy sessions return 422/404/409 instead of substituting."""
        return ask(request)

    @app.get("/health", tags=["service"])
    def health():
        return service.health()

    @app.get("/config", tags=["service"])
    def config():
        return service.config()

    @app.post("/sessions", response_model=SessionCreated, status_code=201, tags=["sessions"])
    def create_session():
        return {"session_id": service.sessions.create().id}

    @app.post("/sessions/{session_id}/reset", response_model=Message, responses=errors, tags=["sessions"])
    def reset_session(session_id: str = Path(min_length=1)):
        service.reset(session_id)
        return {"detail": "Session conversation cleared."}

    @app.delete("/sessions/{session_id}", response_model=Message, responses=errors, tags=["sessions"])
    def delete_session(session_id: str = Path(min_length=1)):
        service.sessions.delete(session_id)
        return {"detail": "Session deleted."}

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui/")

    return app


def main():
    import gradio as gr
    import uvicorn
    from app import CSS, build_ui
    from pipeline import Pipeline

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7867)
    parser.add_argument("--planner", choices=BACKENDS, default="ollama",
                        help="Default inference backend; requests may select another (see GET /config).")
    args = parser.parse_args()
    pipeline = Pipeline(planner=args.planner)
    service = RAGService(pipeline, default_backend=args.planner)
    app = create_app(service)
    ui = build_ui(service, app.state.ask, AskRequest, default_backend=args.planner)
    ui.queue(max_size=8, default_concurrency_limit=1)
    theme = gr.themes.Base(primary_hue="slate", neutral_hue="slate",
                           font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Consolas", "monospace"])
    app = gr.mount_gradio_app(app, ui, path="/ui", server_name="127.0.0.1", server_port=args.port,
                              enable_monitoring=False, css=CSS, theme=theme, footer_links=[])
    print(f"Interface: http://127.0.0.1:{args.port}/ui/   API docs: http://127.0.0.1:{args.port}/docs", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
