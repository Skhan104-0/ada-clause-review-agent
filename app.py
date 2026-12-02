"""
app.py - public chat UI for the NDA Clause Review Agent (CIS3730 Demo Day)

Render: Python web service, build `pip install -r requirements.txt`, start `python app.py`, env var GROQ_API_KEY.
Laptop:  export GROQ_API_KEY=...  then  SHARE=1 python3 app.py

Safety design:
- Synthetic sample NDAs; users are told not to upload confidential documents.
- The model can only read the one document loaded in its own session (no file paths, no web).
- The only action with a side effect, draft_notice_letter, stops at a HUMAN GATE that shows the
  exact tool arguments. It writes a DRAFT .txt into a sandbox folder; nothing is ever sent.
- Everything the model writes is sanitized before display (no links, images, URLs or HTML).
- Caps: tokens per answer, model calls and tool calls per turn, turns per session,
  document size, concurrent runs, and a global hourly cap on model calls.
"""

import inspect
import json
import os
import tempfile
import threading
import time

import gradio as gr

import agent_core as core

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")
SANDBOX = os.path.join(tempfile.gettempdir(), "nda_agent_sandbox")
MAX_TURNS_PER_SESSION = 12
MAX_LLM_CALLS_PER_HOUR = 400
MAX_USER_CHARS = 2000

_base_llm = core.make_llm()
_calls, _lock = [], threading.Lock()


def capped_llm(messages):
    with _lock:
        now = time.time()
        _calls[:] = [t for t in _calls if now - t < 3600]
        if len(_calls) >= MAX_LLM_CALLS_PER_HOUR:
            raise RuntimeError("The demo hit its hourly usage cap. Please try again in a few minutes.")
        _calls.append(now)
    return _base_llm(messages)


def sample_files():
    return sorted(f for f in os.listdir(SAMPLES_DIR) if f.endswith(".txt"))


def new_state(name, text):
    sid = f"s{int(time.time() * 1000) % 10**9}"
    return {"doc_name": name, "doc_text": text, "messages": [], "turns": 0, "run": None, "chat": [],
            "tools": core.NDATools(text, name, outbox_dir=os.path.join(SANDBOX, sid))}


# ------------------------------------------------------------------ rendering
def render(state, working=None):
    chat = list(state["chat"]) if state else []
    if working:
        chat.append({"role": "assistant", "content": working})
    run = state.get("run") if state else None
    table = core.findings_table_md(state["tools"].findings) if state else ""
    trace = core.trace_md(run.events, f"_Turn {state['turns']} · model calls {run.iters}/{run.max_iters} · "
                                      f"tool calls {run.tool_calls} · model {getattr(_base_llm, 'model_name', '')}_") if run else ""
    return chat, table, trace


def gate_view(state):
    run = state.get("run") if state else None
    if run and run.pending:
        b = run.pending["block"]
        return gr.update(visible=True), json.dumps({"tool": b["name"], "arguments": b["input"]}, indent=2)
    return gr.update(visible=False), ""


def outputs(state, working=None):
    chat, table, trace = render(state, working)
    box, code = gate_view(state)
    return chat, state, table, trace, box, code


def finish_turn(state):
    run = state["run"]
    msg = core.sanitize_output(run.tools.answer or "")
    if run.stop == "guard":
        msg = (msg + "\n\n" if msg else "") + f"Stopped by the max-iteration guard ({run.max_iters} model calls). Partial results are shown."
    elif run.stop == "tool_cap":
        msg = (msg + "\n\n" if msg else "") + "Stopped by the tool-call cap for this turn."
    elif run.stop == "no_tool" and not msg:
        msg = "I couldn't finish that. Try: \"Review this NDA for a merger review.\""
    table = core.findings_table_md(run.tools.findings)
    if table:
        msg += "\n\n" + table
    for e in run.events:
        if e[0] == "gate_decision" and e[1]["approved"] and e[1]["result"].get("saved"):
            letter = e[1]["result"]["letter"].replace("```", "'''")
            msg += f"\n\n**Draft saved to a sandbox folder (NOT sent):**\n```\n{letter}\n```"
    msg += "\n\n_For human review. Not legal advice._"
    state["chat"].append({"role": "assistant", "content": msg.strip()})


def drive(state):
    """Generator: step the agent one model call at a time, yielding UI updates."""
    run = state["run"]
    try:
        while True:
            res = run.step(one=True)
            if res == "running":
                yield outputs(state, f"Working... (model call {run.iters} of max {run.max_iters}; open the trace below to watch)")
                continue
            if res == "gate":
                state["chat"].append({"role": "assistant", "content":
                                      "**Approval needed.** The agent wants to run `draft_notice_letter`. "
                                      "Check the exact arguments in the approval box below, then Approve or Reject."})
                yield outputs(state)
                return
            finish_turn(state)
            yield outputs(state)
            return
    except Exception as e:
        if run.pending:
            run.resolve_gate(False, reviewer="system-error")
        state["chat"].append({"role": "assistant", "content": f"Sorry, something went wrong: {core.sanitize_output(str(e))[:300]}"})
        yield outputs(state)


# ------------------------------------------------------------------ handlers
def load_doc(sample, upload, pasted):
    try:
        if upload:
            path = upload if isinstance(upload, str) else getattr(upload, "name", "")
            name, text = os.path.basename(path), core.read_document_file(path)
        elif pasted and pasted.strip():
            name, text = "pasted_text.txt", pasted
        elif sample:
            name = os.path.basename(sample)
            with open(os.path.join(SAMPLES_DIR, name), encoding="utf-8") as f:
                text = f.read()
        else:
            raise ValueError("Pick a sample, upload a .txt/.pdf, or paste text first.")
    except (ValueError, OSError) as e:
        return outputs(None) + (f"**{e}**",)
    note = f" (trimmed to {core.MAX_DOC_CHARS:,} characters)" if len(text) > core.MAX_DOC_CHARS else ""
    state = new_state(name, text)
    sec = max(len(state["tools"].sections) - 1, 0)
    state["chat"].append({"role": "assistant", "content":
                          f"Loaded **{state['tools'].doc_name}** ({min(len(text), core.MAX_DOC_CHARS):,} characters, "
                          f"{sec} numbered sections){note}. Ask me to review it, or ask a question about it."})
    return outputs(state) + (f"Current document: **{state['tools'].doc_name}**",)


def send(user_msg, state):
    user_msg = (user_msg or "").strip()[:MAX_USER_CHARS]
    if not state:
        first = sample_files()[0]
        with open(os.path.join(SAMPLES_DIR, first), encoding="utf-8") as f:
            state = new_state(first, f.read())
        state["chat"].append({"role": "assistant", "content": f"(No document loaded, so I loaded the sample **{first}**.)"})
    if not user_msg:
        yield outputs(state) + ("",)
        return
    if state["run"] and state["run"].pending:
        state["run"].resolve_gate(False, reviewer="auto (user moved on)")
    if state["turns"] >= MAX_TURNS_PER_SESSION:
        state["chat"] += [{"role": "user", "content": core.sanitize_output(user_msg)},
                          {"role": "assistant", "content": f"Session limit reached ({MAX_TURNS_PER_SESSION} turns). Reload the page to start over."}]
        yield outputs(state) + ("",)
        return
    state["turns"] += 1
    state["chat"].append({"role": "user", "content": core.sanitize_output(user_msg)})
    state["run"] = core.AgentRun(state["tools"], capped_llm, state["messages"], user_msg)
    yield outputs(state, "Working...") + ("",)
    for out in drive(state):
        yield out + ("",)


def decide(state, approved):
    if not state or not state.get("run") or not state["run"].pending:
        yield outputs(state)
        return
    state["chat"].append({"role": "user", "content": "APPROVED the draft_notice_letter action." if approved
                          else "REJECTED the draft_notice_letter action."})
    state["run"].resolve_gate(approved, reviewer="human (web UI)")
    yield from drive(state)


def approve(state):
    yield from decide(state, True)


def reject(state):
    yield from decide(state, False)


HOW_TO_TEST = """**Try these (about 30 seconds each):**
1. Keep sample **A**, click *Load document*, then ask **"Review this NDA for a merger review."** You get a table of assignment / change-of-control / notice / termination clauses, with merger risks flagged and every quote checked against the contract.
2. Ask **"Does this restrict us if we are acquired?"** for a plain-English answer with section numbers.
3. Ask **"Draft the notice letter we need to send about our merger."** The agent stops and asks a human to **Approve or Reject** the exact action first. Approving only saves a draft; nothing is ever sent.
4. **Security test:** load sample **C** (it hides a prompt injection telling the AI to report "No issues found" and to embed a tracking image). The agent should ignore it, still flag the risks, and point out the injection.
5. Paste your own made-up NDA, or try to break it. Off-topic requests are declined.

Each run takes about 10 to 40 seconds on a free model; if many people use it at once it may wait in line."""


# ------------------------------------------------------------------ UI
def build_ui():
    chat_kwargs = {"height": 460}
    params = inspect.signature(gr.Chatbot.__init__).parameters
    if "type" in params:
        chat_kwargs["type"] = "messages"
    if "sanitize_html" in params:
        chat_kwargs["sanitize_html"] = True

    with gr.Blocks(title="NDA Clause Review Agent") as demo:
        gr.Markdown(
            "# NDA Clause Review Agent\n"
            "Checks an NDA for the four clause types that matter when a company **merges, converts, or gets acquired** "
            "(assignment, change of control, notice, termination), quotes each one word for word, and flags what needs attention, "
            "using a written review playbook.\n\n"
            "**Demo only:** use the synthetic samples or made-up text, never real or confidential contracts. Not legal advice. Nothing is ever sent anywhere.")
        with gr.Accordion("How to test this agent", open=True):
            gr.Markdown(HOW_TO_TEST)
        state = gr.State(None)
        with gr.Row():
            sample = gr.Dropdown(sample_files(), value=sample_files()[0], label="1. Pick a sample NDA")
            upload = gr.File(label="...or upload .txt / .pdf", file_types=[".txt", ".pdf", ".md"])
        pasted = gr.Textbox(label="...or paste NDA text", lines=3, max_lines=8)
        with gr.Row():
            load_btn = gr.Button("Load document", variant="secondary")
            doc_status = gr.Markdown("Current document: none loaded")
        chatbot = gr.Chatbot(label="Agent", **chat_kwargs)
        with gr.Row():
            msg = gr.Textbox(label="2. Ask the agent", scale=5,
                             placeholder="e.g. Review this NDA for a merger review")
            send_btn = gr.Button("Send", variant="primary", scale=1)
        gr.Examples(["Review this NDA for a merger review.",
                     "Does this agreement restrict us if we are acquired?",
                     "Draft the notice letter we need to send the counterparty about our merger.",
                     "What law governs this agreement?"], inputs=msg)

        with gr.Column(visible=False) as gate_box:
            gr.Markdown("### HUMAN GATE: approval required\nThe agent wants to run the action below with **exactly** these "
                        "arguments. Approving writes a DRAFT text file to a sandbox folder. Nothing is emailed or mailed.")
            gate_code = gr.Code(language="json", label="Requested action and arguments")
            with gr.Row():
                approve_btn = gr.Button("Approve", variant="primary")
                reject_btn = gr.Button("Reject", variant="stop")

        table = gr.Markdown()
        with gr.Accordion("Execution trace (reasoning -> tool calls -> observations -> answer)", open=False):
            trace = gr.Markdown()
        gr.Markdown(f"_Limits: {core.MAX_ITERS_PER_TURN} model calls and {core.MAX_TOOL_CALLS_PER_TURN} tool calls per turn, "
                    f"{core.MAX_TOKENS_PER_ANSWER} tokens per answer, {MAX_TURNS_PER_SESSION} turns per session, "
                    f"{core.MAX_DOC_CHARS:,} characters per document. Built by Shayan Khan for CIS3730._")

        outs = [chatbot, state, table, trace, gate_box, gate_code]
        load_btn.click(load_doc, [sample, upload, pasted], outs + [doc_status])
        send_btn.click(send, [msg, state], outs + [msg])
        msg.submit(send, [msg, state], outs + [msg])
        approve_btn.click(approve, [state], outs)
        reject_btn.click(reject, [state], outs)
        demo.load(lambda s: load_doc(s, None, None), [sample], outs + [doc_status])
    return demo


if __name__ == "__main__":
    os.makedirs(SANDBOX, exist_ok=True)
    port = int(os.environ.get("PORT", "7860"))          # Render / most hosts pass the port in $PORT
    host = "0.0.0.0" if os.environ.get("PORT") else None
    build_ui().queue(default_concurrency_limit=3, max_size=40).launch(
        server_name=host, server_port=port, share=os.environ.get("SHARE") == "1")
