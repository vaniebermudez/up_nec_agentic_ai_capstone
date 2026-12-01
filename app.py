"""Procurement & Supplier Intelligence: Dash + Flask GUI (follows the Session 8, Exercise 4 pattern).

    pip install -r requirements.txt
    ollama pull qwen3.5:4b        # optional: without Ollama the agent falls back to rule-based extraction
    python app.py                 # then open http://127.0.0.1:8050

Flow: upload RFQ + quotes + contracts -> Run evaluation -> review the memo and charts -> approve or reject each
gate as the matching role -> ask follow-up questions. Approving only records a simulated action: nothing is
awarded or sent.
"""

import base64
import re
import shutil
import uuid
from datetime import date, timedelta
from pathlib import Path

import plotly.graph_objects as go
import procurement_agent as agent
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from flask import Flask, jsonify

UPLOAD_ROOT = Path(__file__).parent / "uploads"
UPLOAD_ROOT.mkdir(exist_ok=True)
DEFAULT_REQUEST = (
    "Evaluate supplier quotes, check completeness, analyze cost, delivery and contract risk, rank suppliers, "
    "draft clarifications, and require human approval."
)
ROLES = ["Buyer", "Procurement Manager", "Legal"]
RUN_RE = re.compile(
    r"\b(evaluate|evaluation|run|start|analy[sz]e|re-?run)\b", re.IGNORECASE
)
WELCOME = (
    "Upload the RFQ, the supplier quotes and the supply agreements on the left, then press **Run evaluation** "
    "(or type *evaluate*).\n\nAfter a run you can ask follow-ups, for example *Why did PackWell rank lower?*"
)


def blank_session():
    return {
        "history": [],
        "thread": None,
        "gate": None,
        "finished": False,
        "info": None,
    }


# ======================================================================
# FLASK + DASH
# ======================================================================
server = Flask(__name__)
app = Dash(
    __name__,
    server=server,
    title="Procurement Intelligence",
    suppress_callback_exceptions=False,
)


@server.get("/health")
def health():
    state, text = agent.llm_status()
    return jsonify(
        {
            "status": "running",
            "service": "Procurement Intelligence Agent",
            "llm": state,
            "detail": text,
            "documents_loaded": len(agent.PAGES),
        }
    )


app.index_string = """<!DOCTYPE html>
<html>
<head>
{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
:root{--paper:#eef1f5;--panel:#fff;--ink:#101828;--muted:#5b6675;--rule:#d5dbe3;--accent:#1f3fbf;--accent-soft:#e6ebfb;
--good:#1a7f4b;--good-soft:#e3f4ea;--warn:#a85d00;--warn-soft:#fdf0dc;--bad:#b42318;--bad-soft:#fde8e6}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font-family:"Segoe UI",system-ui,-apple-system,Roboto,Helvetica,Arial,sans-serif;font-size:15px;line-height:1.5}
.shell{max-width:1320px;margin:0 auto;padding:22px 24px 40px}
.topbar{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:18px}
.topbar h1{margin:0;font-size:25px;letter-spacing:-.01em;font-weight:650}
.topbar p{margin:2px 0 0;color:var(--muted)}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:13px;padding:4px 10px;border-radius:999px;border:1px solid var(--rule);background:var(--panel);color:var(--muted)}
.chip.ready{color:var(--good);border-color:#b7e0c8;background:var(--good-soft)}
.chip.missing,.chip.down{color:var(--warn);border-color:#f0d3a3;background:var(--warn-soft)}
.grid{display:grid;grid-template-columns:330px minmax(0,1fr);gap:18px;align-items:start}
@media(max-width:960px){.grid{grid-template-columns:1fr}}
.rail{display:flex;flex-direction:column;gap:14px}
.panel{background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:16px}
.panel h3{margin:0 0 10px;font-size:16px;font-weight:650}
.hint{color:var(--muted);font-size:13px;margin:6px 0 0}
.drop{border:1.5px dashed #9aa6bb;border-radius:8px;padding:20px 12px;text-align:center;color:var(--muted);cursor:pointer;background:#f8f9fc;transition:background .15s,border-color .15s}
.drop:hover{background:var(--accent-soft);border-color:var(--accent)}
.drop b{color:var(--accent)}
.frow{display:flex;gap:8px;align-items:baseline;padding:6px 0;border-bottom:1px solid #edf0f4;font-size:13.5px}
.frow:last-child{border-bottom:0}
.tag{flex:none;font-size:12px;font-weight:600;padding:1px 8px;border-radius:5px;background:var(--accent-soft);color:var(--accent)}
.tag.Contract{background:#efe9f7;color:#6b3f93}.tag.Quote{background:#e0f2f1;color:#0b6e69}.tag.Ignored{background:#eceff3;color:var(--muted)}
.fname{overflow-wrap:anywhere}
.note{font-size:13px;padding:8px 10px;border-radius:7px;margin-top:8px}
.note.err{background:var(--bad-soft);color:var(--bad)}.note.warn{background:var(--warn-soft);color:var(--warn)}.note.ok{background:var(--good-soft);color:var(--good)}
.btn{font:inherit;font-weight:600;padding:9px 16px;border-radius:7px;border:1px solid var(--rule);background:var(--panel);color:var(--ink);cursor:pointer}
.btn:hover:not(:disabled){border-color:#8794ac}
.btn:focus-visible,.drop:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.btn:disabled{opacity:.45;cursor:not-allowed}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}.btn.primary:hover:not(:disabled){background:#17329c}
.btn.good{background:var(--good);border-color:var(--good);color:#fff}.btn.bad{background:var(--bad);border-color:var(--bad);color:#fff}
.btn.quiet{border-color:transparent;background:transparent;color:var(--muted);padding:9px 10px}
.chat-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.chat-head h3{margin:0}
#chat-window{position:relative;height:500px;overflow-y:auto;background:#f7f8fb;border:1px solid var(--rule);border-radius:8px;padding:14px}
.msg{padding:11px 14px;border-radius:10px;margin:0 0 12px;max-width:88%;border:1px solid transparent}
.msg.user{margin-left:auto;background:var(--accent-soft);border-color:#cdd7f7}
.msg.assistant{margin-right:auto;background:#fff;border-color:var(--rule)}
.msg .who{font-size:12.5px;font-weight:650;color:var(--muted);margin-bottom:2px}
.msg p{margin:4px 0}.msg h3{font-size:16px;margin:2px 0 6px}
.msg table{border-collapse:collapse;font-size:13px;margin:8px 0;display:block;overflow-x:auto}
.msg th,.msg td{border-bottom:1px solid var(--rule);padding:5px 10px;text-align:left;white-space:nowrap}
.msg th{color:var(--muted);font-weight:600}
.msg code{background:#eceff5;padding:1px 5px;border-radius:4px;font-size:13px}
.msg ul{margin:4px 0;padding-left:20px}
.gate{margin-top:12px;padding:9px 12px;border-radius:7px;font-size:14px;background:#f1f3f7;color:var(--muted)}
.gate.live{background:var(--warn-soft);color:var(--warn);font-weight:600}
.gate.done{background:var(--good-soft);color:var(--good);font-weight:600}
.inputrow{display:flex;gap:8px;margin-top:12px}
.inputrow input{flex:1;font:inherit;padding:10px 12px;border:1px solid #aab4c6;border-radius:7px;min-width:0}
.inputrow input:focus{outline:2px solid var(--accent);outline-offset:0;border-color:var(--accent)}
.actions{display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap}
.actions .as{display:flex;align-items:center;gap:6px;margin-left:auto;font-size:13.5px;color:var(--muted)}
.actions .as .Select-control,.actions .as .Select-menu-outer,.actions .as .VirtualizedSelectOption{font-size:14px}
.tabs{margin-top:4px}
.tab{padding:9px 14px;border:0;border-bottom:2px solid transparent;background:none;color:var(--muted);font-weight:600}
.tabs .tab,.tabs .tab--selected{border-top:0!important;border-left:0!important;border-right:0!important;border-radius:0!important;background:none!important}
.tabs .tab{border-bottom:2px solid transparent!important}
.tabs .tab--selected{border-bottom:2px solid var(--accent)!important;color:var(--ink)!important}
.chartnote{font-size:13.5px;color:var(--muted);margin-top:6px}
.section-gap{margin-top:18px}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
</head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>"""


# ======================================================================
# LAYOUT
# ======================================================================
def layout():
    state, text = agent.llm_status()
    return html.Div(
        className="shell",
        children=[
            dcc.Store(
                id="files-store",
                storage_type="session",
                data={"sid": uuid.uuid4().hex, "report": None},
            ),
            dcc.Store(id="scroll-sink"),
            html.Div(
                className="topbar",
                children=[
                    html.Div(
                        [
                            html.H1("Procurement & Supplier Intelligence"),
                            html.P(
                                "Quote analysis, contract risk, ranking and human approval, powered by LangGraph and Ollama."
                            ),
                        ]
                    ),
                    html.Div(
                        className="chips",
                        children=[
                            html.Span(text, className=f"chip {state}"),
                            html.Span(
                                "Simulation only: nothing is awarded or sent",
                                className="chip",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="grid",
                children=[
                    # ---------------- left rail: documents + settings ----------------
                    html.Div(
                        className="rail",
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.H3("Documents"),
                                    dcc.Upload(
                                        id="upload",
                                        multiple=True,
                                        accept=".pdf",
                                        max_size=25_000_000,
                                        children=html.Div(
                                            className="drop",
                                            children=[
                                                html.Div(
                                                    [
                                                        "Drop PDFs here or ",
                                                        html.B("browse"),
                                                    ]
                                                ),
                                                html.Div(
                                                    "RFQ, quotes and supply agreements",
                                                    className="hint",
                                                ),
                                            ],
                                        ),
                                    ),
                                    html.Div(id="file-list"),
                                    html.Div(
                                        className="actions",
                                        children=[
                                            html.Button(
                                                "Remove all files",
                                                id="reset-files",
                                                className="btn quiet",
                                                n_clicks=0,
                                            ),
                                        ],
                                    ),
                                    html.P(
                                        "Name files RFQ_..., Quote_<Supplier>..., Contract_<Supplier>... (a number prefix is fine).",
                                        className="hint",
                                    ),
                                ],
                            ),
                            html.Div(
                                className="panel",
                                children=[
                                    html.H3("Evaluation"),
                                    html.Label(
                                        "Evaluation date",
                                        htmlFor="eval-date",
                                        className="hint",
                                    ),
                                    html.Div(
                                        dcc.DatePickerSingle(
                                            id="eval-date",
                                            date="2026-11-24",
                                            display_format="YYYY-MM-DD",
                                        )
                                    ),
                                    html.P(
                                        "Fixed at the demo date so quote expiry is reproducible. Quotes valid before this date "
                                        "are rejected.",
                                        className="hint",
                                    ),
                                    html.Div(
                                        style={"marginTop": "12px"},
                                        children=[
                                            html.Button(
                                                "Run evaluation",
                                                id="run-btn",
                                                className="btn primary",
                                                disabled=True,
                                                n_clicks=0,
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    # ---------------- right: chat + charts ----------------
                    html.Div(
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.Div(
                                        className="chat-head",
                                        children=[
                                            html.H3("Conversation"),
                                            html.Button(
                                                "Clear",
                                                id="clear",
                                                className="btn quiet",
                                                n_clicks=0,
                                            ),
                                        ],
                                    ),
                                    dcc.Loading(
                                        type="circle",
                                        color="#1f3fbf",
                                        target_components={"session": "data"},
                                        children=[
                                            dcc.Store(
                                                id="session",
                                                storage_type="session",
                                                data=blank_session(),
                                            ),
                                            html.Div(id="chat-window"),
                                        ],
                                    ),
                                    html.Div(id="gate-banner", className="gate"),
                                    html.Div(
                                        className="inputrow",
                                        children=[
                                            dcc.Input(
                                                id="question",
                                                type="text",
                                                n_submit=0,
                                                autoComplete="off",
                                                placeholder="Ask about the evaluation, or type 'evaluate'...",
                                            ),
                                            html.Button(
                                                "Send",
                                                id="send",
                                                className="btn primary",
                                                n_clicks=0,
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="actions",
                                        children=[
                                            html.Button(
                                                "Approve",
                                                id="approve",
                                                className="btn good",
                                                disabled=True,
                                                n_clicks=0,
                                            ),
                                            html.Button(
                                                "Reject",
                                                id="reject",
                                                className="btn bad",
                                                disabled=True,
                                                n_clicks=0,
                                            ),
                                            html.Div(
                                                className="as",
                                                children=[
                                                    html.Label(
                                                        "Acting as", htmlFor="role"
                                                    ),
                                                    html.Div(
                                                        dcc.Dropdown(
                                                            id="role",
                                                            options=ROLES,
                                                            value="Buyer",
                                                            clearable=False,
                                                            style={"width": "210px"},
                                                        )
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                    html.P(
                                        "Only the role that owns the pending gate can decide it.",
                                        className="hint",
                                    ),
                                ],
                            ),
                            html.Div(
                                className="panel section-gap",
                                children=[
                                    html.H3("Analysis"),
                                    dcc.Tabs(
                                        className="tabs",
                                        children=[
                                            dcc.Tab(
                                                label="Ranking",
                                                className="tab",
                                                selected_className="tab tab--selected",
                                                children=[
                                                    dcc.Graph(
                                                        id="fig-ranking",
                                                        config={
                                                            "displayModeBar": False
                                                        },
                                                    ),
                                                    html.Div(
                                                        id="note-ranking",
                                                        className="chartnote",
                                                    ),
                                                ],
                                            ),
                                            dcc.Tab(
                                                label="Score breakdown",
                                                className="tab",
                                                selected_className="tab tab--selected",
                                                children=[
                                                    dcc.Graph(
                                                        id="fig-breakdown",
                                                        config={
                                                            "displayModeBar": False
                                                        },
                                                    )
                                                ],
                                            ),
                                            dcc.Tab(
                                                label="Delivery timeline",
                                                className="tab",
                                                selected_className="tab tab--selected",
                                                children=[
                                                    dcc.Graph(
                                                        id="fig-delivery",
                                                        config={
                                                            "displayModeBar": False
                                                        },
                                                    ),
                                                    html.Div(
                                                        id="note-delivery",
                                                        className="chartnote",
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ]
                    ),
                ],
            ),
        ],
    )


app.layout = layout


# ======================================================================
# RESULT FORMATTING
# ======================================================================
def usd(x):
    return agent.money(x)


def format_result(v, gate):
    rfq, L = v["rfq"], []
    L.append(f"### Ready for review: {rfq['rfq_number']}")
    L.append(
        f"**AI recommendation:** `{v.get('recommendation')}`  \n{v.get('recommendation_reason') or ''}"
    )
    L.append(f"**Assessment:** {v.get('assessment')}")
    if v.get("validation_issues"):
        L.append("*The LLM draft failed validation, so a deterministic memo is shown.*")
    ranking = v.get("ranking") or []
    if ranking:
        rows = [
            "| # | Supplier | Score | Landed cost (USD) | Batch 1 slack | HIGH risks | Conflicts |",
            "|---|---|---|---|---|---|---|",
        ]
        for i, r in enumerate(ranking, 1):
            s = r["supplier"]
            high = sum(f["severity"] == "HIGH" for f in v["risks"][s])
            rows.append(
                f"| {i} | {s} | {r['total']:.1f} | {usd(r['landed_usd'])} | {r['batch1_slack_days']:+d} days | "
                f"{high} | {len(v['conflicts'][s])} |"
            )
        L.append("\n".join(rows))
        for r in ranking:
            if r.get("contract_exposure_usd"):
                L.append(
                    f"{r['supplier']}: worst-case shortfall fee USD {usd(r['contract_exposure_usd'])} {r['exposure_cite']}"
                )
        if v.get("sensitivity"):
            L.append(
                "Winner stable across weight scenarios: **"
                + ("yes" if v["sensitivity"]["stable"] else "no")
                + "**"
            )
    gates = []
    for s, g in v["gate_results"].items():
        extra = g["missing"] + g["gaps"]
        gates.append(
            f"- **{s}**: {g['status']}"
            + (
                f" ({g['reason']})"
                if g["status"] == "Rejected"
                else f" ({len(extra)} open item{'s' if len(extra) != 1 else ''})"
                if extra
                else ""
            )
        )
    L.append("**Quote completeness**\n" + "\n".join(gates))
    pol = v.get("approval_policy") or {}
    need = " then ".join(v.get("required_approvals") or [])
    why = []
    if pol.get("requires_procurement_manager"):
        why.append(
            f"award value USD {usd(pol['award_value_usd'])} exceeds USD {usd(pol['threshold_usd'])}"
        )
    if pol.get("requires_legal_review"):
        why.append("a HIGH-risk contract clause is open")
    L.append(
        f"**Approvals required:** {need}" + (f" ({'; '.join(why)})" if why else "")
    )
    files = sorted({x["source"] for x in v.get("quarantined") or []})
    if files:
        L.append(
            f"**Security:** {len(v['quarantined'])} instruction-like line(s) in {', '.join(files)} were quarantined and ignored."
        )
    drafts = v.get("draft_emails") or {}
    if drafts:
        L.append(
            "**Draft emails (not sent)**\n"
            + "\n".join(
                f"- {s}: {d['subject']} ({len(d['open_items'])} open item{'s' if len(d['open_items']) != 1 else ''})"
                for s, d in drafts.items()
            )
        )
    if gate:
        L.append(
            f"**Awaiting {gate} approval.** Set *Acting as* to {gate}, then Approve or Reject."
        )
    return "\n\n".join(L)


def after_decision(role, decision, snap):
    v = snap["values"]
    if decision == "reject":
        return f"**{role} rejected the recommendation.** The run is closed and no action was executed."
    if snap["gate"]:
        return f"**{role} approved.** Next gate: **{snap['gate']}**. Switch *Acting as* to {snap['gate']} and decide."
    done = ", ".join(f"{a['role']} ({a['decision']})" for a in v.get("approvals", []))
    return (
        f"**All required approvals recorded:** {done}.\n\nFinal status: **{v.get('status')}**. Simulated action: "
        f"`{v.get('recommendation')}`. Emails remain drafts and nothing was sent."
    )


# ======================================================================
# CORE ACTION LOGIC (pure function: easy to test, called by the callback)
# ======================================================================
def say(history, role, content):
    history.append({"role": role, "content": content})


def process(action, question, session, files, role, eval_date):
    s = {**blank_session(), **(session or {})}
    h = list(s["history"])
    if action == "clear":
        return blank_session(), ""

    def done(keep_question=False):
        s["history"] = h[-40:]
        return s, (no_update if keep_question else "")

    # ---------------- approvals ----------------
    if action in ("approve", "reject"):
        gate = s.get("gate")
        if not gate or not s.get("thread"):
            return no_update, no_update
        say(h, "user", f"{role}: {action} the recommendation")
        if not agent.authorized(role, gate):
            say(
                h,
                "assistant",
                f"**Blocked.** {role} is not authorized to decide the **{gate}** gate. "
                f"Switch *Acting as* to {gate}.",
            )
            return done()
        try:
            snap = agent.resume_run(s["thread"], action)
            s.update(gate=snap["gate"], finished=snap["finished"])
            say(h, "assistant", after_decision(gate, action, snap))
        except agent.SessionExpired as e:
            s.update(thread=None, gate=None)
            say(h, "assistant", str(e))
        except Exception as e:
            say(h, "assistant", f"Could not resume the workflow: {e}")
        return done()

    # ---------------- chat / run ----------------
    if action == "run-btn":
        text, is_run = DEFAULT_REQUEST, True
    else:
        text = (question or "").strip()
        if not text:
            return no_update, no_update
        is_run = bool(RUN_RE.search(text)) and not text.endswith("?")
        say(h, "user", text)

    rfq_no = (s.get("info") or {}).get("rfq_number")
    ok, why = agent.screen_request(text, rfq_no)
    if not ok:
        say(h, "assistant", f"**Request blocked.** {why}")
        return done()

    if is_run:
        if s.get("gate"):
            say(
                h,
                "assistant",
                "An evaluation is waiting for approval. Approve or reject it first, or press Clear to start over.",
            )
            return done()
        report = (files or {}).get("report")
        if not report or not report.get("ok"):
            msg = " ".join(report["errors"]) if report else "No documents uploaded yet."
            say(h, "assistant", f"I can't run yet. {msg}")
            return done()
        try:
            info = agent.load_session(
                UPLOAD_ROOT / files["sid"],
                date.fromisoformat(eval_date) if eval_date else None,
            )
            ok, why = agent.screen_request(text, info["rfq_number"])
            if not ok:
                say(h, "assistant", f"**Request blocked.** {why}")
                return done()
            thread, snap = agent.start_run(text)
            s.update(
                thread=thread, gate=snap["gate"], finished=snap["finished"], info=info
            )
            say(h, "assistant", format_result(snap["values"], snap["gate"]))
        except agent.DocumentSetError as e:
            say(h, "assistant", f"I couldn't read the documents. {e}")
        except Exception as e:
            say(h, "assistant", f"Agent execution failed: {type(e).__name__}: {e}")
        return done()

    # ---------------- follow-up question ----------------
    if not s.get("thread"):
        say(
            h,
            "assistant",
            "There is no evaluation yet. Upload your documents and press **Run evaluation** first.",
        )
        return done()
    try:
        snap = agent.snapshot(s["thread"])
        ans, problems, facts = agent.answer_question(snap["values"], text)
        if ans and not problems:
            say(h, "assistant", ans)
        else:
            say(
                h,
                "assistant",
                "I couldn't produce a validated answer, so here are the facts on record:\n\n```\n"
                + facts
                + "\n```",
            )
    except agent.SessionExpired as e:
        s.update(thread=None, gate=None)
        say(h, "assistant", str(e))
    except Exception as e:
        say(h, "assistant", f"Could not answer: {e}")
    return done()


# ======================================================================
# CALLBACKS
# ======================================================================
@app.callback(
    Output("files-store", "data"),
    Input("upload", "contents"),
    Input("reset-files", "n_clicks"),
    State("upload", "filename"),
    State("files-store", "data"),
    prevent_initial_call=True,
)
def on_upload(contents, _reset, names, store):
    store = dict(store or {})
    folder = UPLOAD_ROOT / store["sid"]
    if ctx.triggered_id == "reset-files":
        shutil.rmtree(folder, ignore_errors=True)
        store["report"] = None
        return store
    folder.mkdir(parents=True, exist_ok=True)
    skipped = []
    for c, n in zip(contents or [], names or []):
        name = Path(n).name
        if not name.lower().endswith(".pdf"):
            skipped.append(name)
            continue
        (folder / name).write_bytes(base64.b64decode(c.split(",", 1)[1]))
    report = agent.inspect_files(folder)
    report["warnings"] = [f"{n}: not a PDF, skipped." for n in skipped] + report[
        "warnings"
    ]
    store["report"] = report
    return store


@app.callback(
    Output("file-list", "children"),
    Output("run-btn", "disabled"),
    Input("files-store", "data"),
)
def show_files(store):
    rep = (store or {}).get("report")
    if not rep or not rep["files"] and not rep["errors"]:
        return html.P("No files yet.", className="hint"), True
    rows = [
        html.Div(
            className="frow",
            children=[
                html.Span(f["role"], className=f"tag {f['role']}"),
                html.Span(
                    [
                        f["name"],
                        html.Span(f"  {f['supplier']}", className="hint")
                        if f["supplier"]
                        else "",
                    ],
                    className="fname",
                ),
            ],
        )
        for f in rep["files"]
    ]
    notes = [html.Div(e, className="note err") for e in rep["errors"]] + [
        html.Div(w, className="note warn") for w in rep["warnings"]
    ]
    if rep["ok"]:
        notes.insert(
            0,
            html.Div(
                f"Ready: {len(rep['suppliers'])} supplier(s), {', '.join(rep['suppliers'])}.",
                className="note ok",
            ),
        )
    return [html.Div(rows, style={"marginTop": "10px"}), *notes], not rep["ok"]


@app.callback(
    Output("session", "data"),
    Output("question", "value"),
    Input("send", "n_clicks"),
    Input("question", "n_submit"),
    Input("run-btn", "n_clicks"),
    Input("approve", "n_clicks"),
    Input("reject", "n_clicks"),
    Input("clear", "n_clicks"),
    State("question", "value"),
    State("session", "data"),
    State("files-store", "data"),
    State("role", "value"),
    State("eval-date", "date"),
    prevent_initial_call=True,
    running=[(Output("send", "disabled"), True, False)],
)
def on_action(_s, _n, _r, _a, _rj, _c, question, session, files, role, eval_date):
    return process(ctx.triggered_id, question, session, files, role, eval_date)


@app.callback(
    Output("chat-window", "children"),
    Output("approve", "disabled"),
    Output("reject", "disabled"),
    Output("gate-banner", "children"),
    Output("gate-banner", "className"),
    Input("session", "data"),
)
def show_chat(session):
    s = {**blank_session(), **(session or {})}
    msgs = [
        html.Div(
            className="msg assistant",
            children=[html.Div("Agent", className="who"), dcc.Markdown(WELCOME)],
        )
    ]
    for m in s["history"]:
        user = m["role"] == "user"
        msgs.append(
            html.Div(
                className=f"msg {'user' if user else 'assistant'}",
                children=[
                    html.Div("You" if user else "Agent", className="who"),
                    dcc.Markdown(m["content"]),
                ],
            )
        )
    gate = s.get("gate")
    if gate:
        return msgs, False, False, f"Waiting for the {gate} decision.", "gate live"
    if s.get("thread") and s.get("finished"):
        return (
            msgs,
            True,
            True,
            "Run closed. Press Run evaluation to start a new one.",
            "gate done",
        )
    return msgs, True, True, "No approval pending.", "gate"


app.clientside_callback(
    "function(c){var e=document.getElementById('chat-window');if(e){var m=e.querySelectorAll('.msg'),l=m[m.length-1];if(l&&l.classList.contains('assistant')&&l.offsetHeight>e.clientHeight*0.7){e.scrollTop=l.offsetTop-10;}else{e.scrollTop=e.scrollHeight;}}return window.dash_clientside.no_update;}",
    Output("scroll-sink", "data"),
    Input("chat-window", "children"),
)

# ----------------------------------------------------------------------
# CHARTS
# ----------------------------------------------------------------------
CRIT = ["cost", "delivery", "quality", "contract"]
CRIT_LABEL = {
    "cost": "Cost",
    "delivery": "Delivery",
    "quality": "Quality",
    "contract": "Contract",
}
CRIT_COLOR = {
    "cost": "#1f3fbf",
    "delivery": "#0e8f8a",
    "quality": "#c98a14",
    "contract": "#8a4fa8",
}
SUP_COLORS = ["#1f3fbf", "#0e8f8a", "#c98a14", "#8a4fa8", "#b4533c", "#5b6b7a"]


def base_layout(fig, height=360, **kw):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=20, t=50, b=45),
        font=dict(family="Segoe UI, system-ui, sans-serif", size=13, color="#101828"),
        legend=dict(orientation="h", y=1.14, x=0, traceorder="normal"),
        paper_bgcolor="rgba(0,0,0,0)",
        **kw,
    )
    return fig


def empty_fig(text="Run an evaluation to see this chart."):
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font=dict(size=14, color="#5b6675"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return base_layout(fig, 260)


def ranking_fig(v):
    ranking, w = v["ranking"], {k: x / 100 for k, x in v["rfq"]["weights"].items()}
    sup = [r["supplier"] for r in ranking]
    fig = go.Figure()
    for k in CRIT:
        fig.add_trace(
            go.Bar(
                y=sup,
                x=[w.get(k, 0) * r["scores"][k] for r in ranking],
                orientation="h",
                name=f"{CRIT_LABEL[k]} ({w.get(k, 0) * 100:.0f}%)",
                marker_color=CRIT_COLOR[k],
                customdata=[r["scores"][k] for r in ranking],
                hovertemplate="%{y}<br>"
                + CRIT_LABEL[k]
                + ": %{x:.1f} pts (raw score %{customdata:.1f})<extra></extra>",
            )
        )
    for r in ranking:
        fig.add_annotation(
            x=r["total"],
            y=r["supplier"],
            text=f"<b>{r['total']:.1f}</b>",
            showarrow=False,
            xanchor="left",
            xshift=6,
        )
    fig.update_layout(
        barmode="stack",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(title="Weighted score (max 100)", range=[0, 112]),
    )
    return base_layout(fig, 90 + 70 * len(sup))


def breakdown_fig(v):
    fig = go.Figure()
    for i, r in enumerate(v["ranking"]):
        fig.add_trace(
            go.Bar(
                x=[CRIT_LABEL[k] for k in CRIT],
                y=[r["scores"][k] for k in CRIT],
                name=r["supplier"],
                marker_color=SUP_COLORS[i % len(SUP_COLORS)],
                text=[f"{r['scores'][k]:.0f}" for k in CRIT],
                textposition="outside",
                hovertemplate="%{x}: %{y:.1f}<extra>" + r["supplier"] + "</extra>",
            )
        )
    fig.update_layout(
        barmode="group", yaxis=dict(title="Criterion score (0-100)", range=[0, 118])
    )
    return base_layout(fig, 380)


def delivery_fig(v):
    fig, shown = go.Figure(), set()
    order = [r["supplier"] for r in v["ranking"]] or list(v["delivery"])
    award = None
    for i, s in enumerate(order):
        d = v["delivery"][s]
        arrival = date.fromisoformat(d["batches"][0]["arrival"])
        start = arrival - timedelta(days=d["lead_days_used"])
        award = award or start
        fig.add_trace(
            go.Bar(
                y=[s],
                x=[d["lead_days_used"] * 86400000],
                base=[start.isoformat()],
                orientation="h",
                width=0.42,
                marker_color=SUP_COLORS[i % len(SUP_COLORS)],
                opacity=0.85,
                showlegend=False,
                hovertemplate=f"{s}<br>PO {start} to arrival {arrival} ({d['lead_days_used']} days)<extra></extra>",
            )
        )
        for ok, label, color, symbol in (
            (True, "Batch due date: met", "#1a7f4b", "diamond"),
            (False, "Batch due date: missed", "#b42318", "x"),
        ):
            bs = [b for b in d["batches"] if b["on_time"] == ok]
            if bs:
                fig.add_trace(
                    go.Scatter(
                        x=[b["due"] for b in bs],
                        y=[s] * len(bs),
                        mode="markers+text",
                        text=[f"B{b['batch']}" for b in bs],
                        textposition="top center",
                        name=label,
                        legendgroup=label,
                        showlegend=label not in shown,
                        marker=dict(
                            size=13,
                            symbol=symbol,
                            color=color,
                            line=dict(width=2, color=color if ok is False else "white"),
                        ),
                        hovertext=[
                            f"{s}, batch {b['batch']}: due {b['due']}, slack {b['slack_days']:+d} days"
                            for b in bs
                        ],
                        hoverinfo="text",
                    )
                )
                shown.add(label)
    if award:
        fig.add_shape(
            type="line",
            x0=award.isoformat(),
            x1=award.isoformat(),
            y0=0,
            y1=1,
            yref="paper",
            line=dict(dash="dot", color="#5b6675"),
        )
        fig.add_annotation(
            x=award.isoformat(),
            y=1,
            yref="paper",
            text="PO / award date",
            showarrow=False,
            yanchor="bottom",
            font=dict(color="#5b6675"),
        )
    fig.update_xaxes(type="date")
    fig.update_yaxes(autorange="reversed")
    base_layout(fig, 140 + 80 * len(order))
    fig.update_layout(legend_y=1.3)
    return fig


@app.callback(
    Output("fig-ranking", "figure"),
    Output("fig-breakdown", "figure"),
    Output("fig-delivery", "figure"),
    Output("note-ranking", "children"),
    Output("note-delivery", "children"),
    Input("session", "data"),
)
def update_charts(session):
    thread = (session or {}).get("thread")
    try:
        v = agent.snapshot(thread)["values"] if thread else None
    except agent.SessionExpired:
        v = None
    if not v or not v.get("ranking"):
        note = ""
        if v and not v.get("ranking"):
            note = "No supplier has a valid quote, so there is nothing to rank."
        e = empty_fig()
        return e, empty_fig(), empty_fig(), note, ""
    notes = []
    excluded = [
        f"{s} ({g['reason']})"
        for s, g in v["gate_results"].items()
        if g["status"] == "Rejected"
    ]
    if excluded:
        notes.append("Excluded from ranking: " + "; ".join(excluded) + ".")
    sens = v.get("sensitivity")
    if sens:
        tops = ", ".join(f"{k}: {t}" for k, t in sens["top_by_scenario"].items())
        notes.append(
            f"Winner {'is stable' if sens['stable'] else 'changes'} across weight scenarios ({tops})."
        )
    late = [
        f"{s} (up to {d['max_late_days']} days late)"
        for s, d in v["delivery"].items()
        if not d["all_on_time"]
    ]
    return (
        ranking_fig(v),
        breakdown_fig(v),
        delivery_fig(v),
        " ".join(notes),
        (
            "Misses a delivery date: " + "; ".join(late) + "."
            if late
            else "Every ranked supplier meets all batch dates."
        ),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False, use_reloader=False)
