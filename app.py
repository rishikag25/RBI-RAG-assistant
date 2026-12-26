import json
from pathlib import Path

import streamlit as st

import ask_rbi
import build_index
import fetch_rbi

st.set_page_config(
    page_title="RBI Press Release Assistant",
    page_icon="🏦",
    layout="centered",
)

RELEASES_FILE = Path("data/rbi_releases.json")
STARTER_QUESTIONS = [
    "How did the RBI MPC's repo rate decision, stance, and 2026-27 GDP growth projection change between October 2026 and December 2026?",
    "What are the four articles in the December 2026 RBI Bulletin?",
    "Summarize the key inflation risks flagged in the December 2026 MPC Minutes.",
]


@st.cache_resource
def load_client():
    return ask_rbi.get_client()


@st.cache_data
def load_index():
    return ask_rbi.load_index()


def load_releases():
    if not RELEASES_FILE.exists():
        return []
    return json.loads(RELEASES_FILE.read_text(encoding="utf-8"))


def make_snippet(text: str, max_chars: int = 280) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[:max_chars].rsplit(" ", 1)[0] + "..."


def render_sources(sources: list[dict]):
    with st.expander("Sources retrieved"):
        for src in sources:
            st.markdown(
                f"**[{src['rank']}]** score `{src['score']:.3f}` · "
                f"{src['date']} · [{src['title']}]({src['url']})"
            )
            if src.get("snippet"):
                st.caption(f"“{src['snippet']}”")


# --- Sidebar: Binder stats + live RSS sync ---
with st.sidebar:
    st.header("RBI Binder")
    releases = load_releases()
    chunks, matrix = load_index()

    col1, col2 = st.columns(2)
    col1.metric("Releases", len(releases))
    col2.metric("Chunks", len(chunks))

    if releases:
        st.caption(
            f"Latest saved: **{releases[0]['date']}** (PRID {releases[0]['prid']})"
        )

    if notice := st.session_state.pop("sync_notice", None):
        st.success(notice)

    if st.button("Sync Latest Releases", type="primary", width="stretch"):
        before = len(releases)
        with st.spinner("Checking RBI RSS feed and updating index..."):
            try:
                fetch_rbi.main()
                build_index.main()
                load_index.clear()
                added = len(load_releases()) - before
                st.session_state.sync_notice = (
                    f"Added {added} new release(s)!"
                    if added > 0
                    else "Already up to date."
                )
                st.rerun()
            except Exception as err:
                st.error(f"Sync failed: {err}")

    if st.button("Clear Chat", width="stretch"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    if releases:
        with st.expander(f"View saved releases ({len(releases)})"):
            for r in releases:
                st.markdown(f"- **{r['date']}** — [{r['title']}]({r['url']})")


# --- Main Chat UI ---
st.title("RBI Press Release Assistant")
st.caption(
    "Answers are generated strictly from your saved official RBI HTML press releases."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

if not st.session_state.messages and not st.session_state.pending_prompt:
    st.caption("Try a starter question:")
    cols = st.columns(len(STARTER_QUESTIONS))
    for col, sq in zip(cols, STARTER_QUESTIONS):
        if col.button(sq, width="stretch"):
            st.session_state.pending_prompt = sq
            st.rerun()

typed_question = st.chat_input("Ask about the saved RBI press releases...")
question = typed_question or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching RBI releases and writing answer..."):
            try:
                client = load_client()
                retrieved = ask_rbi.retrieve_chunks(client, question, chunks, matrix)
                answer = ask_rbi.answer_question(client, question, retrieved)
                sources = [
                    {
                        "rank": rank,
                        "score": score,
                        "date": chunk["date"],
                        "title": chunk["title"],
                        "url": chunk["url"],
                        "snippet": make_snippet(chunk["text"]),
                    }
                    for rank, (score, chunk) in enumerate(retrieved, 1)
                ]
            except Exception as err:
                answer = f"Error while answering: {err}"
                sources = []

        st.markdown(answer)
        if sources:
            render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )