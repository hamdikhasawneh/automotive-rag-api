"""Driver Assistance Manual Assistant: Gradio interface for the five-manual v5 pipeline."""
from environment import configure, ROOT
configure()
import sys, threading, traceback
import gradio as gr
import requests
from service import BACKEND_LABELS, MODE_LABELS, ServiceError

# Interface labels -> API identifiers. The answer strategy (mode) and the
# inference backend are separate choices; both are sent with every question.
MODES = {
    'Fast — Grounded answer': 'fast',
    'Natural — Experimental': 'natural',
    'Original v4 — Compatibility': 'original_v4',
}
DEFAULT_MODE = 'Fast — Grounded answer'
BACKEND_CHOICES = {'Ollama (qwen2.5:3b)': 'ollama', 'Hugging Face (local Transformers)': 'huggingface'}
MODE_HELP = ("**Fast** (recommended): answers built from the manual passages, with page citations.  \n"
             "**Natural — Experimental**: also tries model-written wording, which is shown only if it passes "
             "verification; otherwise you get the Fast answer. Slower.  \n"
             "**Original v4**: the earlier pipeline, kept for comparison (Ollama only).")
BACKEND_HELP = ("<small>The backend is used only by steps that call a language model (Natural wording, "
                "comparison planning, Original v4). Fast answers often need no model call. Hugging Face loads "
                "on first use (about a minute) and uses several GB of memory.</small>")
EXAMPLES = [
    ('Explain a feature', 'How does adaptive cruise control work in the Porsche Cayenne?'),
    ('Compare vehicles', 'What is the difference between BMW and Ford Bronco driver assistance?'),
    ('Operating conditions', 'At what speeds is pedestrian and cyclist detection active on the Ford Mustang Mach-E?'),
    ('Safety limitations', 'What are the limitations of BMW Lane Keeping Assistant?'),
]
THINKING = '*Searching the manuals…*'

CSS = """
:root, .dark {
  --ink: #1d2433; --muted: #5b6475; --line: #e2e6ec; --panel: #ffffff; --ground: #f4f6f9; --accent: #1f3a5f;
}
body, gradio-app { background: var(--ground) !important; }
#actions-row { justify-content: flex-start; }
#new-chat { max-width: 180px; }
.gradio-container { background: var(--ground) !important; max-width: 1280px !important; margin: 0 auto !important;
  font-family: "Segoe UI", system-ui, -apple-system, sans-serif !important; color: var(--ink); }
#app-header { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  padding: 14px 4px 10px; border-bottom: 1px solid var(--line); margin-bottom: 6px; }
#app-header h1 { font-size: 1.25rem; font-weight: 650; margin: 0; color: var(--ink); letter-spacing: 0; }
#app-header p { margin: 2px 0 0; color: var(--muted); font-size: 0.9rem; }
.status-pill { display: inline-flex; align-items: center; gap: 6px; font-size: 0.8rem; color: #1e5b3a;
  background: #e8f4ec; border: 1px solid #c7e3d1; border-radius: 999px; padding: 4px 10px; white-space: nowrap; }
.status-pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: #2e8b57; }
.panel { background: var(--panel) !important; border: 1px solid var(--line) !important; border-radius: 10px !important; }
#chat { border: 1px solid var(--line) !important; border-radius: 10px !important; background: var(--panel) !important; }
#chat .message { font-size: 0.95rem; line-height: 1.55; }
#chat table { border-collapse: collapse; font-size: 0.85rem; margin: 8px 0; display: block; overflow-x: auto; max-width: 100%; }
#chat th, #chat td { border: 1px solid var(--line); padding: 6px 8px; vertical-align: top; text-align: left;
  min-width: 110px; word-break: normal; overflow-wrap: normal; hyphens: none; }
#chat th { background: #f0f3f7; font-weight: 600; }
#chat th:first-child, #chat td:first-child { white-space: nowrap; font-weight: 600; }
#chat em { color: var(--muted); }
#input-row { align-items: stretch; gap: 8px; }
#send-btn { background: var(--accent) !important; color: #fff !important; border: none !important; min-width: 92px; }
#side h3 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin: 4px 0 6px; }
.example-btn { justify-content: flex-start !important; text-align: left !important; font-weight: 400 !important;
  border: 1px solid var(--line) !important; background: var(--panel) !important; color: var(--ink) !important; }
.example-btn:hover { border-color: var(--accent) !important; }
#manuals-list ul { margin: 0; padding-left: 18px; font-size: 0.86rem; }
#manuals-list li { margin-bottom: 6px; }
#manuals-list small { color: var(--muted); }
footer { display: none !important; }
#chat .exec-meta { margin-top: 10px; padding-top: 6px; border-top: 1px solid var(--line); font-size: 0.78rem;
  color: var(--muted); line-height: 1.45; }
#chat .exec-details { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
#chat .exec-details summary { cursor: pointer; }
#chat .exec-details ul { margin: 4px 0 0; padding-left: 16px; }
"""


def _header():
    return gr.HTML(
        '<div id="app-header"><div><h1>Driver Assistance Manual Assistant</h1>'
        '<p>Ask about driver-assistance features in five supplied vehicle documents. '
        'Answers cite the manual pages they come from.</p></div>'
        '<span class="status-pill">Running locally · offline</span></div>')


def _manuals_markdown(manuals):
    lines = []
    for manual in manuals:
        scope = manual.get('scope') or ''
        lines.append(f"- **{manual['vehicle']}** — {manual['name']}" + (f"  \n  <small>{scope}</small>" if scope else ''))
    return ("The assistant answers only from these documents. Some are quick-reference guides or excerpts, "
            "so a feature that is not described may still exist on the vehicle.\n\n" + "\n".join(lines))


def _friendly_error(exc):
    if isinstance(exc, requests.RequestException):
        return ("The local language service (Ollama) could not be reached. Make sure Ollama is running, "
                "then ask again.")
    if isinstance(exc, (FileNotFoundError, RuntimeError)) and 'model' in str(exc).lower():
        return "A required local model is unavailable. Please check the local model installation."
    return "Something went wrong while answering this question. Please try again or rephrase it."


def _seconds(value):
    return f"{value:.2f} s"


def execution_footer(r):
    """Compact execution summary under an answer, from the API response (measured values only)."""
    mode, executed = MODE_LABELS[r['requested_mode']], MODE_LABELS[r['executed_mode']]
    used = ", ".join(BACKEND_LABELS[b] for b in r['used_backends'])
    lines = [f"Requested mode: {mode}"]
    if r['executed_mode'] == 'none':
        lines.append(f"Reply: {r['response_type'].capitalize()} (no answer strategy ran)")
    else:
        lines.append(f"Answer produced by: {executed}" + (" (fallback)" if r['fallback'] else ""))
    if r['requested_mode'] == 'natural':
        if r['generation_attempted']:
            lines.append("Inference backend" + ("" if r['generation_accepted'] else " attempted") + f": {used}")
            lines.append("Natural generation: " + ("passed verification" if r['generation_accepted']
                                                   else "rejected by verification"))
        else:
            lines.append("Natural generation: not attempted" + (f" ({used} used for planning)" if used else ""))
    elif used:
        lines.append(f"Inference backend: {used}")
    if not r['used_backends']:
        lines.append("LLM usage: none")
    if r.get('model_initialization_seconds'):
        lines.append(f"Model initialisation: {_seconds(r['model_initialization_seconds'])}")
    lines.append(f"Response time: {_seconds(r['response_time_seconds'])}")
    stages = "; ".join(f"{s['stage']} ({BACKEND_LABELS[s['backend']]}, {_seconds(s['seconds'])})" for s in r['llm_stages'])
    planning = r.get('planning')
    ctx = r['context']
    details = [
        f"Requested mode: {mode} · executed strategy: {executed}",
        f"Requested backend: {BACKEND_LABELS[r['requested_backend']]} · backends used: {used or 'none'}",
        f"LLM calls: {r['llm_calls']}" + (f" — {stages}" if stages else ""),
    ]
    if r['requested_mode'] == 'natural':
        state = ("accepted" if r['generation_accepted'] else "rejected") if r['generation_attempted'] else "skipped"
        details.append(f"Natural generation: {state}")
    if r.get('fallback_reason'):
        details.append(f"Fallback reason: {r['fallback_reason']}")
    if planning:
        details.append(f"Planning: {BACKEND_LABELS[planning['backend']]}, "
                       + ("succeeded" if planning['succeeded'] else f"fell back ({planning['fallback_reason']})"))
    if ctx.get('resolved_question'):
        details.append(f"Question as resolved: {ctx['resolved_question']}")
    if ctx['active_features'] or ctx['active_vehicles']:
        features = ", ".join(f"{f['name']} ({f['status']})" for f in ctx['active_features']) or "none"
        details.append(f"Conversation context: {features}; vehicles: {', '.join(ctx['active_vehicles']) or 'none'}")
    searched = r['retrieval']['manuals_searched']
    if searched:
        details.append(f"Manuals searched: {len(searched)} · evidence recovery: "
                       + (", ".join(r['retrieval']['recovery_triggered_for']) or "not needed"))
    details.append(f"Pipeline time: {_seconds(r['timing']['pipeline_seconds'])} · total: {_seconds(r['response_time_seconds'])}")
    return ('\n\n<div class="exec-meta">' + " · ".join(lines) + '</div>\n\n'
            '<details class="exec-details"><summary>Execution details</summary>\n\n'
            + "\n".join(f"- {d}" for d in details) + "\n\n</details>")


def build_ui(service, ask, AskRequest, default_backend='ollama'):
    """`ask` is the API's request handler (the same function POST /ask uses) and
    `AskRequest` its validated request schema."""
    active = {}
    lock = threading.Lock()
    default_backend_label = next(k for k, v in BACKEND_CHOICES.items() if v == default_backend)

    def respond(message, history, mode, backend, session_id, request: gr.Request):
        # The settings are read here, at submission, and travel with this request:
        # a later change in the panel cannot relabel an answer already in progress.
        text = str(message or '').strip()
        history = list(history or [])
        if not text:
            yield '', history, gr.update(interactive=True), session_id
            return
        mode_id = MODES.get(mode, 'fast')
        backend_id = BACKEND_CHOICES.get(backend, default_backend)
        if not session_id:
            session_id = service.sessions.create().id               # one API session per browser conversation
        token = threading.Event()
        with lock:
            old = active.get(session_id)
            if old:
                old.set()
            active[session_id] = token
        history.append({'role': 'user', 'content': text})
        history.append({'role': 'assistant', 'content': THINKING})
        yield '', history, gr.update(interactive=False), session_id
        try:
            try:
                try:
                    result = ask(AskRequest(question=text, mode=mode_id, backend=backend_id, session_id=session_id),
                                 token.is_set)
                except ServiceError as exc:
                    if exc.status_code != 404:
                        raise
                    session_id = service.sessions.create().id       # the session expired: start a new one
                    result = ask(AskRequest(question=text, mode=mode_id, backend=backend_id, session_id=session_id),
                                 token.is_set)
                if result is None or token.is_set():
                    return
                content = result['answer'] + execution_footer(result)
            except ServiceError as exc:
                content = exc.message
            except Exception as exc:                                # shown to the user without internals
                traceback.print_exc(file=sys.stderr)
                content = _friendly_error(exc)
            history[-1] = {'role': 'assistant', 'content': content}
            yield '', history, gr.update(interactive=True), session_id
        finally:
            with lock:
                if active.get(session_id) is token:
                    active.pop(session_id, None)

    def reset(session_id):
        if session_id:
            with lock:
                token = active.pop(session_id, None)
                if token:
                    token.set()
            try:
                service.reset(session_id)                           # same operation as POST /sessions/{id}/reset
            except ServiceError:
                session_id = None
        return '', [], gr.update(interactive=True), session_id

    with gr.Blocks(title='Driver Assistance Manual Assistant', analytics_enabled=False) as ui:
        _header()
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=420):
                chat = gr.Chatbot(value=[], elem_id='chat', show_label=False, height='64vh',
                                  placeholder='Ask a question about the supplied manuals to get started.',
                                  buttons=['copy'])
                with gr.Row(elem_id='input-row'):
                    question = gr.Textbox(placeholder='Ask about a feature, a comparison, operating conditions or limitations…',
                                          show_label=False, container=False, scale=8, lines=1, max_lines=4,
                                          elem_id='question-box')
                    send = gr.Button('Send', elem_id='send-btn', scale=1)
                with gr.Row(elem_id='actions-row'):
                    clear = gr.Button('↺ New conversation', size='sm', variant='secondary', elem_id='new-chat',
                                      scale=0, min_width=170)
            with gr.Column(scale=1, min_width=260, elem_id='side'):
                gr.HTML('<h3>Try asking</h3>')
                example_buttons = [(gr.Button(q, size='sm', elem_classes=['example-btn']), q) for _, q in EXAMPLES]
                with gr.Accordion('Supported documents (5)', open=False, elem_id='manuals-acc'):
                    gr.Markdown(_manuals_markdown(service.pipeline.manuals), elem_id='manuals-list')
                with gr.Accordion('Answer mode and settings', open=False, elem_id='settings-acc'):
                    mode = gr.Radio(list(MODES), value=DEFAULT_MODE, show_label=False, elem_id='mode-radio')
                    gr.Markdown(MODE_HELP)
                    backend = gr.Radio(list(BACKEND_CHOICES), value=default_backend_label, label='Inference backend',
                                       elem_id='backend-radio')
                    gr.Markdown(BACKEND_HELP)
        session_id = gr.State(None)                                  # this conversation's API session id
        outputs = [question, chat, send, session_id]
        inputs = [question, chat, mode, backend, session_id]
        common = dict(outputs=outputs, concurrency_id='five-manual-qwen', concurrency_limit=1,
                      show_progress='hidden', trigger_mode='once')
        events = [send.click(respond, inputs=inputs, **common),
                  question.submit(respond, inputs=inputs, **common)]
        for button, text in example_buttons:
            events.append(button.click(lambda t=text: t, outputs=question, queue=False)
                          .then(respond, inputs=inputs, **common))
        clear.click(reset, inputs=[session_id], outputs=outputs, cancels=events, queue=False)
    return ui


if __name__ == '__main__':
    # The interface now runs inside the unified FastAPI application.
    from api import main
    main()
