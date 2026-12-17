"""
Adaptive MedRAG demo app.

    python app.py                live answers (GPU if available, otherwise CPU)
    python app.py --saved-only   precomputed example answers; no model, no download
    python app.py --cpu          force the CPU
"""

import argparse
import json
import os
import traceback


MODES = {"Short explanation (experimental)": "explain", "Yes / No / Maybe (evaluated)": "label"}
CHUNKINGS = {"Adaptive chunks": "adaptive", "Fixed-size chunks": "fixed", "Whole abstracts (baseline)": "whole"}
RETRIEVALS = {"Hybrid (BM25 + dense)": "hybrid", "BM25": "bm25", "Dense": "dense"}

TIPS = {
    "settings": "Options for how evidence is found and how the model answers. They apply to the next question.",
    "mode": "Short explanation: 2-4 sentences citing the retrieved abstracts (experimental). "
            "Yes / No / Maybe: the one-word answer evaluated on PubMedQA, with a short reason.",
    "chunking": "How abstracts are split before retrieval. Adaptive: sentence- and section-aware chunks. "
                "Fixed-size: 256-token windows. Whole abstracts: no splitting (evaluated baseline).",
    "retrieval": "Hybrid merges BM25 keyword search with dense semantic search (MiniLM). "
                 "BM25: keywords only. Dense: meaning only.",
    "rerank": "Re-scores the top candidates with a cross-encoder for a more accurate order, "
              "and flags questions without enough evidence.",
    "compare": "Yes / No / Maybe mode only: also shows what the model answers with no abstracts.",
    "top_k": "How many top-ranked abstracts are given to the model (1-5).",
}

SEND_ICON = ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
             "stroke='white' stroke-width='2' stroke-linejoin='round'%3E%3Cpath d='M22 2 11 13M22 2l-7 20-4-9-9-4 "
             "20-7Z'/%3E%3C/svg%3E\")")

CSS = """
:root { --navy: #293865; --navy-dark: #222f57; --burgundy: #843054; --mint: #8BCCB9; --mint-light: #C4FFE6;
        --nav-h: 64px; --side-w: 300px; }
body, .gradio-container { background: var(--navy) !important; }
.gradio-container { max-width: 100% !important; padding: 0 !important; margin: 0 !important; }
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain { padding: 0 !important; gap: 0 !important; }

#nav-block { position: fixed !important; top: 0; left: 0; right: 0; height: var(--nav-h); z-index: 50; padding: 0 !important;
             margin: 0 !important; border: none !important; background: var(--navy) !important; }
.mr-nav { height: var(--nav-h); display: flex;
          align-items: center; gap: 12px; padding: 0 24px; background: var(--navy); color: #fff; }
.mr-nav svg { width: 38px; height: 38px; flex: none; }
.mr-nav h1 { font-size: 1.35rem; font-weight: 700; margin: 0; color: #fff; letter-spacing: -0.01em; }
.mr-nav p { margin: 2px 0 0; color: #c9d0e6; font-size: 0.85rem; }
.mr-pill { margin-left: auto; font-size: 0.8rem; padding: 4px 12px; border-radius: 999px;
           background: var(--mint-light); color: var(--navy); font-weight: 600; }

#layout { margin-top: var(--nav-h); gap: 0 !important; flex-wrap: nowrap; }
#sidebar { position: fixed !important; top: var(--nav-h); left: 8px; bottom: 8px; width: var(--side-w) !important;
           min-width: 0 !important; background: var(--navy-dark); border: 1px solid #34437a; border-radius: 16px;
           padding: 0 20px 14px !important; gap: 0 !important; display: flex; flex-direction: column; z-index: 20;
           flex-wrap: nowrap !important;
           box-sizing: border-box; }
#sidebar .block, #sidebar .form { background: transparent !important; border: none !important; box-shadow: none !important; }
#side-head { margin: 0 -20px 4px !important; width: auto !important; padding: 0 !important; }
#side-head .html-container { padding: 0 !important; }
.mr-side-head svg, .mr-side-head svg * { stroke: #8BCCB9 !important; }
.mr-side-head { display: flex; align-items: center; gap: 10px; padding: 14px 20px;
                background: #1d2850; border-radius: 16px 16px 0 0; color: #fff; font-weight: 700; font-size: 1rem; }
.mr-side-head .mr-info { margin-left: auto; }
.mr-label { display: flex; align-items: center; gap: 8px; color: #fff; font-weight: 600; font-size: 0.9rem;
            margin: 12px 0 6px; position: relative; }
.mr-info { display: inline-flex; width: 17px; height: 17px; border-radius: 50%; border: 1.5px solid #c9d0e6;
           color: #c9d0e6; font-size: 11px; font-weight: 700; align-items: center; justify-content: center;
           cursor: help; position: relative; font-style: normal; flex: none; }
.mr-tip { display: none; pointer-events: none; position: absolute; left: 28px; top: -10px; width: 230px; z-index: 100;
          background: #3a4874; color: #fff; font-weight: 400; font-size: 0.82rem; line-height: 1.45;
          padding: 10px 12px; border-radius: 8px; box-shadow: 0 8px 24px rgba(0,0,0,.3); text-align: left; }
.mr-tip::before { content: ""; position: absolute; left: -6px; top: 14px; border: 6px solid transparent;
                  border-left: 0; border-right-color: #3a4874; }
.mr-info:hover .mr-tip { display: block; }
#sidebar input:not([type=checkbox]):not([type=range]), #sidebar .wrap-inner, #sidebar .secondary-wrap { background: #2f3d6c !important; color: #fff !important;
                                                                 border-radius: 10px; }
#sidebar .wrap { background: transparent !important; }
#sidebar input:not([type=checkbox]):not([type=range]) { font-size: 0.85rem; text-overflow: ellipsis; }
#sidebar .wrap:has(.wrap-inner) { background: #2f3d6c !important; border: 1px solid #3f4e84 !important; border-radius: 10px !important; }
#sidebar .reset-button { display: none !important; }
#sidebar .head { justify-content: flex-end; margin-bottom: 16px; }
#topk { margin-top: -34px !important; position: relative; z-index: 2; pointer-events: none; }
#topk input { pointer-events: auto; }
#sidebar .head input { width: 42px !important; height: 32px !important; padding: 0 !important; line-height: 30px !important;
                       box-sizing: border-box; text-align: center; font-weight: 600;
                       border: 1px solid #3f4e84 !important; border-radius: 8px !important; }
#sidebar .min_value, #sidebar .max_value { color: #c9d0e6; font-size: 0.8rem; }
#sidebar .dropdown-arrow { color: #fff; fill: #fff; }
#sidebar input:disabled { color: #c9d0e6 !important; -webkit-text-fill-color: #c9d0e6; opacity: 1; }
#sidebar ul.options { background: #fff !important; }
#sidebar ul.options li { color: #1f2a4d !important; }
#sidebar ul.options li.selected, #sidebar ul.options li:hover { background: var(--mint-light) !important; }
.mr-check { align-items: center !important; gap: 8px !important; margin-top: 12px !important; flex-wrap: nowrap !important; }
.mr-check > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
#sidebar label, #sidebar label span { color: #fff !important; font-weight: 500; }
#sidebar input[type=checkbox] { width: 20px; height: 20px; border-radius: 5px; border: 1.5px solid #8d98bf !important;
                                background-color: transparent; }
#sidebar input[type=checkbox]:checked { background-color: var(--mint) !important; border-color: var(--mint) !important; }
.mr-check label { padding: 0 !important; background: transparent !important; }
.mr-check > .block, .mr-check .html-container { margin: 0 !important; padding: 0 !important; }
#sidebar input[type=number] { width: 58px; text-align: center; border: 1px solid #3f4e84 !important; }
#results-btn { flex: none !important; margin-top: auto !important; background: transparent !important; color: #c9d0e6 !important;
               border: 1px solid #3f4e84 !important; box-shadow: none !important; }
#new-chat { margin-top: 10px !important; background: var(--mint-light) !important; color: var(--navy) !important;
            font-weight: 700; font-size: 1rem; border: none !important; border-radius: 10px !important; padding: 11px !important;
            flex: none !important; }
#new-chat:hover { background: var(--mint) !important; }

#main { margin-left: calc(var(--side-w) + 16px) !important; margin-right: 8px; height: calc(100vh - var(--nav-h) - 8px);
        background: #f6f7fb; border-radius: 16px; display: flex; flex-direction: column; gap: 0 !important;
        overflow: hidden; min-width: 0; }
#chat { flex: 1 1 0 !important; min-height: 0 !important; overflow-y: auto !important; padding: 18px 26px 8px !important; background: transparent !important;
        border: none !important; }
#results { flex: 1 1 0 !important; min-height: 0 !important; overflow-y: auto !important; padding: 8px 32px 24px !important; }
#composer { flex: 0 0 auto !important; padding: 10px 26px 12px !important; gap: 8px !important; background: #f6f7fb; }
#input-row { gap: 14px !important; align-items: stretch; flex-wrap: nowrap !important; }
#question textarea { color: #1f2a37 !important; -webkit-text-fill-color: #1f2a37;
                     background: #fff !important; border: 1.5px solid #cfd4e3 !important; border-radius: 14px !important;
                     padding: 10px 16px !important; font-size: 0.97rem; box-shadow: none !important; }
#question textarea:focus { border-color: var(--mint) !important; }
#question, #question .block { background: transparent !important; border: none !important; box-shadow: none !important; }
#ask-btn { min-width: 100px !important; border-radius: 12px !important; font-weight: 700; font-size: 0.97rem; gap: 8px; }
#ask-btn::before { content: ""; width: 18px; height: 18px; background: SEND_ICON no-repeat center / contain; }
#examples-acc { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
#examples-acc > button { display: inline-flex !important; width: auto !important; background: #f3e1e8; color: var(--burgundy);
                         border-radius: 999px; padding: 5px 14px !important; font-weight: 600; gap: 8px; font-size: 0.9rem; }
#examples-acc > button span { color: var(--burgundy) !important; }
#examples { flex-wrap: wrap; gap: 6px !important; padding-top: 8px; max-height: 26vh; overflow-y: auto; }
#examples button { flex: 0 1 auto !important; min-width: 0 !important; width: auto !important; border-radius: 999px;
                   font-weight: 400; font-size: 0.82rem; background: #fff !important; border: 1px solid #e3c9d4 !important; color: #3b2230 !important; }
#examples button:hover { background: #fbf0f4 !important; }

.mr-chat { max-width: 1080px; margin: 0 auto; }
.mr-turn { margin-bottom: 20px; }
.mr-row { display: flex; gap: 12px; align-items: flex-start; margin-bottom: 10px; }
.mr-avatar { flex: none; width: 36px; height: 36px; border-radius: 50%; background: #e4e7f2; color: var(--navy);
             display: flex; align-items: center; justify-content: center; }
.mr-question { flex: 1; background: #e4e7f2; border-radius: 12px; padding: 8px 16px; font-weight: 700; color: #1f2a4d;
               font-size: 0.97rem; line-height: 1.5; }
.mr-cards { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 10px; }
.mr-card { border-radius: 12px; padding: 10px 18px 12px; }
.mr-card-head { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 0.97rem; margin-bottom: 4px; }
.mr-answer-card { background: #dcf9ec; border: 1px solid #bfeedb; }
.mr-answer-card .mr-card-head { color: #1f5c47; }
.mr-answer-card .mr-card-head svg { color: #3f9c7f; }
.mr-sources-card { background: #f7e6ed; border: 1px solid #ecd0dc; }
.mr-sources-card .mr-card-head { color: var(--burgundy); }
.mr, .mr p, .mr li, .mr summary, .mr td, .mr th, .mr-question { color: #1f2a37 !important; }
.mr { line-height: 1.6; }
.mr-answer { font-size: 0.95rem; margin: 0 0 4px; }
.mr-muted, .mr .mr-muted { font-size: 0.84rem; margin: 4px 0; color: #5b6478 !important; }
.mr .mr-cite { color: var(--burgundy) !important; font-weight: 600; font-size: 0.9em; }
.mr-sources details { padding: 3px 0; }
.mr-sources summary { cursor: pointer; font-size: 0.9rem; list-style: none; padding-left: 20px; position: relative; }
.mr-sources summary::-webkit-details-marker { display: none; }
.mr-sources summary::before { content: "\\25B6"; position: absolute; left: 0; top: 4px; font-size: 0.7rem; color: #6b4a5a;
                              transition: transform .15s; }
.mr-sources details[open] summary::before { transform: rotate(90deg); }
.mr-sources details > p { font-size: 0.88rem; margin: 6px 0 8px 20px; }
.mr .mr-num { color: var(--burgundy) !important; font-weight: 600; margin-right: 4px; }
.mr-meta a { color: var(--burgundy); }
.mr mark { background: rgba(196, 255, 230, 0.9); color: inherit; padding: 0 1px; }
.mr-footer { margin-top: 8px !important; }

.mr-empty { text-align: center; color: #5b6478; padding-top: 16vh; }
.mr-empty h2 { color: var(--navy); font-size: 1.35rem; margin: 12px 0 6px; }
.mr-overlay { position: fixed; inset: 0; z-index: 200; display: flex; align-items: center; justify-content: center;
              background: rgba(41, 56, 101, 0.18); }
.mr-popup { display: flex; align-items: center; gap: 12px; background: #fff; border-radius: 12px; padding: 14px 22px;
            box-shadow: 0 10px 30px rgba(0,0,0,.15); color: var(--navy); font-weight: 600; }
.mr-spinner { width: 20px; height: 20px; border-radius: 50%; border: 2.5px solid #d9ece6; border-top-color: #3f9c7f;
              animation: mr-spin .8s linear infinite; }
@keyframes mr-spin { to { transform: rotate(360deg); } }

.mr h3 { font-size: 1rem; font-weight: 700; color: var(--navy); margin: 22px 0 2px; }
.mr-table { width: 100%; border-collapse: collapse; font-size: 0.9rem; margin-top: 6px; border: none !important; }
.mr-table tr, .mr-table thead, .mr-table tbody { border: none !important; }
.mr-table th, .mr-table td { text-align: left; padding: 6px 8px; border: none !important;
                             border-bottom: 1px solid #e2e5ee !important; }

@media (max-height: 760px) and (min-width: 901px) {
  :root { --nav-h: 54px; --side-w: 260px; }
  .mr-nav svg { width: 30px; height: 30px; } .mr-nav h1 { font-size: 1.12rem; } .mr-nav p { font-size: 0.76rem; margin: 0; }
  .mr-side-head { padding: 10px 18px; font-size: 0.93rem; }
  #sidebar { padding: 0 18px 10px !important; } #side-head { margin: 0 -18px 2px !important; }
  .mr-label { margin: 8px 0 4px; font-size: 0.84rem; }
  #sidebar input:not([type=checkbox]):not([type=range]) { font-size: 0.8rem; }
  #sidebar .wrap-inner { padding-top: 2px !important; padding-bottom: 2px !important; }
  .mr-check { margin-top: 8px !important; } #sidebar label span { font-size: 0.84rem; }
  #sidebar .head input { height: 26px !important; line-height: 24px !important; width: 40px !important; }
  #sidebar .head { margin-bottom: 10px; } #topk { margin-top: -28px !important; }
  #results-btn { padding: 4px !important; } #new-chat { padding: 8px !important; font-size: 0.93rem; margin-top: 8px !important; }
  #chat { padding: 12px 20px 6px !important; } #composer { padding: 8px 20px 10px !important; gap: 6px !important; }
  #question textarea { padding: 8px 14px !important; font-size: 0.93rem; }
  .mr-answer, .mr-question { font-size: 0.92rem; } .mr-card { padding: 8px 16px 10px; }
}
@media (max-height: 540px) and (min-width: 901px) { #sidebar { overflow-y: auto; } }

@media (max-width: 900px) {
  :root { --nav-h: 68px; }
  .mr-nav { padding: 0 16px; } .mr-nav p { display: none; }
  #layout { flex-direction: column; }
  #sidebar { position: static !important; width: auto !important; margin: 8px; }
  #main { margin: 8px !important; height: 85vh !important; flex: none !important; }
  #results-btn { margin-top: 18px !important; }
  #chat, #composer { padding-left: 14px !important; padding-right: 14px !important; }
}
""".replace("SEND_ICON", SEND_ICON)

# keeps the light theme: Gradio follows the browser's dark mode by adding a "dark" class, which this removes
LIGHT_THEME_HEAD = """<script>
(() => {
  const keepLight = () => document.querySelectorAll(".dark").forEach((el) => el.classList.remove("dark"));
  new MutationObserver(keepLight).observe(document.documentElement,
    { attributes: true, attributeFilter: ["class"], subtree: true });
})();
</script>"""

# keeps the newest question in view whenever the conversation changes
SCROLL_JS = """
() => {
  let lastKey = "";
  new MutationObserver(() => {
    const chat = document.querySelector("#chat");
    const turns = chat ? chat.querySelectorAll(".mr-turn") : [];
    if (!turns.length) { lastKey = ""; return; }
    const last = turns[turns.length - 1];
    const key = turns.length + (last.classList.contains("pending") ? "p" : "d");
    if (key === lastKey) return;
    lastKey = key;
    chat.scrollTop += last.getBoundingClientRect().top - chat.getBoundingClientRect().top - 16;
  }).observe(document.body, { childList: true, subtree: true });
}
"""


def read_arguments():
    parser = argparse.ArgumentParser(description="Adaptive MedRAG demo app")
    parser.add_argument("--saved-only", action="store_true", help="show precomputed example answers only")
    parser.add_argument("--cpu", action="store_true", help="run the model on the CPU")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    return parser.parse_args()


def load_pipeline(arguments):
    if arguments.saved_only:
        return None
    if arguments.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # "" would be dropped on Windows

    from src.demo_app.pipeline import LivePipeline

    pipeline = LivePipeline()
    try:
        pipeline.load()
        return pipeline
    except Exception:
        traceback.print_exc()
        print("Live model unavailable; continuing with precomputed examples.")
        return None


def label(text, tip):
    return '<div class="mr-label">' + text + ' <i class="mr-info">i<span class="mr-tip">' + tip + "</span></i></div>"


def build_app(pipeline, saved, tables):
    import gradio as gr

    from src.demo_app.pipeline import DEFAULTS, EXAMPLES
    from src.demo_app.render import LOGO, render_conversation, render_tables
    from src.demo_app.saved import find_saved_example

    live = pipeline is not None
    label_of = lambda choices, value: next(k for k, v in choices.items() if v == value)

    def answer_entry(question, mode, chunking, retrieval, rerank, top_k, compare):
        entry = {"question": question, "result": None, "message": None, "show_no_rag": bool(compare)}
        if live:
            try:
                entry["result"] = pipeline.run(question, mode=MODES[mode], chunking=CHUNKINGS[chunking],
                                               retrieval=RETRIEVALS[retrieval], rerank=bool(rerank),
                                               top_k=int(top_k), compare_no_rag=bool(compare))
            except Exception:
                traceback.print_exc()
                entry["message"] = "Something went wrong while answering. Details are in the terminal."
        else:
            example = find_saved_example(saved, question)
            if example is None:
                entry["message"] = ("The offline preview only answers the example questions. "
                                    "Run <code>python app.py</code> for live answers.")
            else:
                entry["result"] = example["results"][MODES[mode]]
        return entry

    # two steps: show the question at once (unqueued), then answer it (queued, one at a time)
    def start(question, history):
        question = (question or "").strip()
        if not question:
            return gr.update(), "", gr.update(), gr.update()
        return (render_conversation(history, pending_question=question), question,
                gr.update(value="", interactive=False), gr.update(interactive=False))

    def finish(pending, history, *settings):
        if pending:
            history = history + [answer_entry(pending, *settings)]
        return render_conversation(history), history, gr.update(interactive=True), gr.update(interactive=True)

    def new_chat():
        return gr.update(value=render_conversation([]), visible=True), [], False, gr.update(visible=False), \
            gr.update(visible=True), gr.update(value="Evaluation results")

    def toggle_results(showing):
        showing = not showing
        return showing, gr.update(visible=not showing), gr.update(visible=showing), gr.update(visible=not showing), \
            gr.update(value="Back to chat" if showing else "Evaluation results")

    nav = ('<div class="mr-nav">' + LOGO + '<div><h1>Adaptive MedRAG</h1>'
           "<p>Biomedical RAG with adaptive chunking, hybrid retrieval and reranking</p></div>"
           + ("" if live else '<span class="mr-pill">Offline preview · precomputed answers</span>') + "</div>")

    with gr.Blocks(title="Adaptive MedRAG") as app:
        history = gr.State([])
        pending = gr.State("")
        showing_results = gr.State(False)
        gr.HTML(nav, elem_id="nav-block")
        with gr.Row(elem_id="layout"):
            with gr.Column(elem_id="sidebar", scale=0, min_width=0):
                gr.HTML(elem_id="side-head", value='<div class="mr-side-head"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
                        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h10M18 6h2M4 12h4'
                        'M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/>'
                        '<circle cx="18" cy="18" r="2"/></svg>Advanced Settings <i class="mr-info">i<span class="mr-tip">'
                        + TIPS["settings"] + "</span></i></div>")
                gr.HTML(label("Answer Mode", TIPS["mode"]))
                mode = gr.Dropdown(list(MODES), value=label_of(MODES, DEFAULTS["mode"]), show_label=False,
                                   container=False)
                gr.HTML(label("Chunking", TIPS["chunking"]))
                chunking = gr.Dropdown(list(CHUNKINGS), value=label_of(CHUNKINGS, DEFAULTS["chunking"]),
                                       show_label=False, container=False, interactive=live)
                gr.HTML(label("Retrieval", TIPS["retrieval"]))
                retrieval = gr.Dropdown(list(RETRIEVALS), value=label_of(RETRIEVALS, DEFAULTS["retrieval"]),
                                        show_label=False, container=False, interactive=live)
                with gr.Row(elem_classes="mr-check"):
                    rerank = gr.Checkbox(value=DEFAULTS["rerank"], label="Cross-encoder reranking", container=False,
                                         interactive=live)
                    gr.HTML('<i class="mr-info">i<span class="mr-tip">' + TIPS["rerank"] + "</span></i>")
                with gr.Row(elem_classes="mr-check"):
                    compare = gr.Checkbox(value=not live, label="Also answer without retrieval", container=False)
                    gr.HTML('<i class="mr-info">i<span class="mr-tip">' + TIPS["compare"] + "</span></i>")
                gr.HTML(label("Abstracts to the model", TIPS["top_k"]))
                top_k = gr.Slider(1, 5, value=DEFAULTS["top_k"], step=1, show_label=False, container=False, elem_id="topk",
                                  interactive=live)
                results_button = gr.Button("Evaluation results", elem_id="results-btn", size="sm")
                new_chat_button = gr.Button("+  New Chat", elem_id="new-chat")

            with gr.Column(elem_id="main"):
                chat = gr.HTML(render_conversation([]), elem_id="chat")
                results = gr.HTML('<div class="mr">' + render_tables(tables) + "</div>", elem_id="results",
                                  visible=False)
                with gr.Column(elem_id="composer") as composer:
                    with gr.Row(elem_id="input-row"):
                        question = gr.Textbox(show_label=False, container=False, lines=1, max_lines=4, scale=1,
                                              placeholder="Ask a biomedical research question...", elem_id="question")
                        ask_button = gr.Button("Ask", variant="primary", elem_id="ask-btn", scale=0)
                    with gr.Accordion("Example questions to ask", open=False, elem_id="examples-acc"):
                        with gr.Row(elem_id="examples"):
                            example_buttons = [gr.Button(e["question"], size="sm", scale=0) for e in EXAMPLES]

        settings = [mode, chunking, retrieval, rerank, top_k, compare]
        for trigger in (ask_button.click, question.submit):
            trigger(start, [question, history], [chat, pending, question, ask_button], queue=False,
                    show_progress="hidden").then(finish, [pending, history] + settings,
                                                 [chat, history, question, ask_button], concurrency_limit=1,
                                                 show_progress="hidden")
        for button in example_buttons:
            # runs in the browser: fills the input instantly and closes the examples panel
            button.click(None, None, question, queue=False,
                         js="() => { document.querySelector('#examples-acc > button')?.click(); return "
                            + json.dumps(button.value) + "; }")
        new_chat_button.click(new_chat, None, [chat, history, showing_results, results, composer, results_button],
                              api_name="new_chat")
        results_button.click(toggle_results, showing_results, [showing_results, chat, results, composer, results_button])
    return app


def main():
    arguments = read_arguments()

    from src.demo_app.saved import load_results_tables, load_saved_examples

    pipeline = load_pipeline(arguments)
    app = build_app(pipeline, load_saved_examples(), load_results_tables())

    import gradio as gr

    theme = gr.themes.Base(font=[gr.themes.Font(f) for f in ["Segoe UI", "system-ui", "sans-serif"]]).set(
        button_primary_background_fill="#843054", button_primary_background_fill_hover="#6d2645",
        button_primary_text_color="#ffffff", checkbox_background_color_selected="#8BCCB9",
        checkbox_border_color_selected="#8BCCB9", slider_color="#8BCCB9", color_accent="#8BCCB9",
        color_accent_soft="#C4FFE6", loader_color="#8BCCB9")
    app.launch(server_name=arguments.host, server_port=arguments.port, share=arguments.share,
               theme=theme, css=CSS, js=SCROLL_JS, head=LIGHT_THEME_HEAD, footer_links=[])


if __name__ == "__main__":
    main()
