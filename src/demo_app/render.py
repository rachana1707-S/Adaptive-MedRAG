"""HTML for the conversation, answers and sources. All model and dataset text is escaped."""

import html
import re

from src.demo_app.pipeline import MODE_EXPLAIN


PREVIEW_WORDS = 28
PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/"
NOT_ENOUGH_EVIDENCE = ("The indexed abstracts don't contain enough evidence to answer this question, "
                       "so no answer was generated.")
CLOSEST_MATCHES = "Closest matches"
CLOSEST_MATCHES_NOTE = ("These were the nearest abstracts, but none answers your question. "
                        "They were not used to generate an answer.")
SETTING_NAMES = {"adaptive": "Adaptive chunks", "fixed": "Fixed-size chunks", "whole": "Whole abstracts",
                 "hybrid": "hybrid search", "bm25": "BM25 search", "dense": "dense search"}


# Escaping text so it is shown as plain text, not HTML
def escape(text):
    return html.escape(str(text))


# Showing a time in seconds if it is over 1000 ms
def format_ms(ms):
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms} ms"


def no_answer(result):
    """True when the explanation mode declined to answer for lack of evidence."""
    return result["settings"]["mode"] == MODE_EXPLAIN and result["answer"].get("text") is None


# Building the HTML for the answer
def render_answer(result, show_no_rag=True):
    answer = result["answer"]
    reference = result.get("reference")
    parts = []

    if result["settings"]["mode"] == MODE_EXPLAIN:
        if no_answer(result):
            parts.append('<p class="mr-answer">' + NOT_ENOUGH_EVIDENCE + "</p>")
            parts.append('<p class="mr-muted">Only 1,000 PubMedQA research abstracts are searchable. '
                         "The closest matches are listed below.</p>")
        else:
            text = re.sub(r"\[(\d+(?:,\s*\d+)*)\]", r'<span class="mr-cite">[\1]</span>', escape(answer["text"]))
            parts.append('<p class="mr-answer">' + text + "</p>")
    else:
        parts.append('<p class="mr-answer"><strong>' + escape(answer["label"].capitalize()) + "</strong>"
                     + (" — " + escape(answer["reason"]) if answer.get("reason") else "") + "</p>")
        if result.get("weak_evidence"):
            parts.append('<p class="mr-muted">The retrieved evidence is weak for this question; '
                         "treat this answer with caution.</p>")
        no_rag = result.get("no_rag")
        if show_no_rag and no_rag:
            parts.append('<p class="mr-muted">Without retrieval: <strong>' + escape(no_rag["label"].capitalize())
                         + "</strong>" + (" — " + escape(no_rag["reason"]) if no_rag.get("reason") else "") + "</p>")

    if reference:
        parts.append('<p class="mr-muted">PubMedQA expert answer: ' + escape(reference["gold_answer"].capitalize()) + "</p>")

    return '<div class="mr">' + "".join(parts) + "</div>"


# Highlighting the matched passage inside the abstract
def highlight_passage(text, passage):
    start = text.find(passage) if passage and passage != text else -1
    if start == -1:
        return escape(text)
    end = start + len(passage)
    return escape(text[:start]) + "<mark>" + escape(passage) + "</mark>" + escape(text[end:])


# Building the HTML list of sources
def render_sources(result):
    sources = result.get("sources") or []
    if not sources:
        return '<div class="mr"><p class="mr-muted">No sources were retrieved.</p></div>'

    cited = set(result["answer"].get("cited_ranks") or [])
    parts = ['<div class="mr mr-sources">']
    if no_answer(result):
        parts.append('<p class="mr-muted">' + CLOSEST_MATCHES_NOTE + "</p>")
    for source in sources:
        words = source["passage"].split()
        preview = " ".join(words[:PREVIEW_WORDS]) + (" …" if len(words) > PREVIEW_WORDS else "")
        marker = " ·&nbsp;cited" if source["rank"] in cited else ""
        parts.append(
            "<details><summary><span class=\"mr-num\">[" + escape(source["rank"]) + "]</span> "
            + escape(preview) + "</summary>"
            + '<p class="mr-meta"><a href="' + PUBMED_URL + escape(source["doc_id"]) + '/" target="_blank" '
            + 'rel="noopener">PubMed ' + escape(source["doc_id"]) + "</a>" + marker + "</p>"
            + "<p>" + highlight_passage(source["text"], source["passage"]) + "</p></details>"
        )

    settings, timing = result["settings"], result.get("timing", {})
    method = (SETTING_NAMES[settings["chunking"]] + ", " + SETTING_NAMES[settings["retrieval"]]
              + (", reranked" if settings["rerank"] else ""))
    footer = method
    if timing.get("total_ms") is not None:
        footer += " · retrieval " + format_ms(timing["retrieval_ms"]) + " · total " + format_ms(timing["total_ms"])
    parts.append('<p class="mr-muted mr-footer">Matched passage highlighted · ' + footer + "</p>")
    parts.append("</div>")
    return "".join(parts)


# Wrapping an SVG path in an icon of the given size
def _icon(path, size=20):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{path}</svg>')


USER_ICON = _icon('<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 3.6-7 8-7s8 3 8 7"/>')
BOT_ICON = _icon('<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 4v4M9 13h.01M15 13h.01M9 17h6"/>'
                 '<circle cx="12" cy="3" r="1"/>')
ANSWER_ICON = _icon('<rect x="3" y="4" width="18" height="14" rx="2"/><path d="M7 9h10M7 13h6"/>', 18)
SOURCES_ICON = _icon('<path d="M12 3 2 8l10 5 10-5-10-5Z"/><path d="m2 13 10 5 10-5"/><path d="m2 17 10 5 10-5"/>', 18)
LOGO = ('<svg width="44" height="44" viewBox="0 0 48 48"><path d="M24 4c8 6 16 7 18 7 0 18-8 28-18 33C14 39 6 29 6 11'
        'c2 0 10-1 18-7Z" fill="#8BCCB9"/><path d="M24 10c5 4 10 5 12 5-1 12-6 19-12 23-6-4-11-11-12-23 2 0 7-1 12-5Z" '
        'fill="#C4FFE6" opacity=".55"/><path d="M21 17h6v6h6v6h-6v6h-6v-6h-6v-6h6z" fill="#293865"/></svg>')
GENERATING = ('<div class="mr-overlay"><div class="mr-popup"><div class="mr-spinner"></div>'
              "<span>Generating answer...</span></div></div>")


# Building the HTML for one question and answer in the chat
def _turn(question, answer_html, sources_html=None, pending=False, sources_title="Sources"):
    parts = ['<div class="mr-turn' + (" pending" if pending else "") + '">',
             '<div class="mr-row"><span class="mr-avatar">' + USER_ICON + "</span>"
             '<div class="mr-question">' + escape(question) + "</div></div>"]
    if not pending:
        parts.append('<div class="mr-row"><span class="mr-avatar">' + BOT_ICON + '</span><div class="mr-cards">'
                     '<div class="mr-card mr-answer-card"><div class="mr-card-head">' + ANSWER_ICON + "Answer</div>"
                     + answer_html + "</div>")
        if sources_html:
            parts.append('<div class="mr-card mr-sources-card"><div class="mr-card-head">' + SOURCES_ICON
                         + sources_title + "</div>" + sources_html + "</div>")
        parts.append("</div></div>")
    parts.append("</div>")
    return "".join(parts)


def render_conversation(history, pending_question=None):
    """history: list of {"question", "result" or None, "message" or None, "show_no_rag"}."""
    if not history and pending_question is None:
        return ('<div class="mr-empty">' + LOGO + "<h2>Ask a biomedical research question</h2>"
                "<p>Answers are drawn only from 1,000 PubMed abstracts, with the supporting sources shown.</p></div>")

    parts = ['<div class="mr-chat">']
    for entry in history:
        if entry.get("result"):
            result = entry["result"]
            parts.append(_turn(entry["question"], render_answer(result, entry.get("show_no_rag", True)),
                               render_sources(result),
                               sources_title=CLOSEST_MATCHES if no_answer(result) else "Sources"))
        else:
            parts.append(_turn(entry["question"], '<div class="mr"><p class="mr-answer">' + entry["message"] + "</p></div>"))
    if pending_question is not None:
        parts.append(_turn(pending_question, "", pending=True) + GENERATING)
    parts.append("</div>")
    return "".join(parts)
