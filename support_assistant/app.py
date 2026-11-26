"""Streamlit front end for the AI Customer Support Assistant."""
import streamlit as st

from rag import config
from rag.embeddings import get_pinecone
from rag.generator import (
    NO_ANSWER,
    cited_hits,
    is_refusal,
    rewrite_query,
    sanitize_citations,
    smalltalk_reply,
    stream_answer,
)
from rag.retriever import Retriever

st.set_page_config(page_title=f"{config.COMPANY} Help", page_icon="💬", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Figtree', sans-serif; }
.block-container { max-width: 780px; padding-top: 2rem; }
.hero h1 { font-size: 1.9rem; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 .25rem 0; color: #16222E; }
.hero p { color: #5B6B79; margin: 0 0 1.25rem 0; font-size: 1.02rem; }
[data-testid="stChatMessage"] { background: #FFFFFF; border: 1px solid #D8E0E6; border-radius: 14px; padding: .9rem 1rem; }
.src { border-left: 3px solid #0E7C66; background: #F2F5F7; padding: .55rem .8rem; margin: .45rem 0; border-radius: 0 8px 8px 0; }
.src b { color: #16222E; }
.src span.meta { color: #5B6B79; font-size: .82rem; }
.src p { margin: .3rem 0 0 0; color: #3A4956; font-size: .9rem; line-height: 1.45; }
.escalate { color: #8A4B08; font-size: .88rem; margin-top: .4rem; }
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = [
    "What is your refund policy?",
    "My order is delayed. What can I do?",
    "I can't log in to my account",
    "How do I cancel an order?",
]


@st.cache_resource(show_spinner=False)
def get_retriever() -> Retriever:
    return Retriever(get_pinecone())


def snippet(text: str, limit: int = 240) -> str:
    body = text.split("\n", 1)[-1].replace("\n", " ")
    return body if len(body) <= limit else body[:limit].rsplit(" ", 1)[0] + "..."


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(
                f"<div class='src'><b>[{s['n']}] {s['title']}</b> "
                f"<span class='meta'>{s['section']} &middot; {s['score']:.0%} match</span>"
                f"<p>{s['snippet']}</p></div>",
                unsafe_allow_html=True,
            )


# ---------- Guard rails: keys and index ----------
missing = [k for k, v in {"PINECONE_API_KEY": config.PINECONE_API_KEY, "GROQ_API_KEY": config.GROQ_API_KEY}.items() if not v]
if missing:
    st.error(f"Missing {', '.join(missing)}. Copy `.env.example` to `.env` and add your keys, then restart.")
    st.stop()

pc = get_pinecone()
index_ready = config.INDEX_NAME in [i["name"] for i in pc.list_indexes()]

# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("Settings")
    top_k = st.slider("Passages to retrieve", 1, 8, config.TOP_K)
    min_score = st.slider("Minimum match score", 0.50, 0.95, config.MIN_SCORE, 0.01,
                          help="Passages scoring below this are ignored. Raise it to be stricter.")
    model = st.selectbox("Groq model", [config.GROQ_MODEL, "llama-3.1-8b-instant"], index=0)

    st.subheader("Knowledge base")
    if index_ready:
        try:
            stats = pc.Index(config.INDEX_NAME).describe_index_stats()
            count = stats["namespaces"].get(config.NAMESPACE, {}).get("vector_count", 0)
            st.caption(f"{count} passages indexed")
        except Exception:
            pass
    if st.button("Rebuild index from data/knowledge_base", use_container_width=True):
        from ingest import ingest

        with st.spinner("Embedding and uploading..."):
            n = ingest(reset=True)
        st.cache_resource.clear()
        st.success(f"Indexed {n} passages.")
        st.rerun()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not index_ready:
    st.warning("The knowledge base hasn't been indexed yet. Use **Rebuild index** in the sidebar, or run `python ingest.py`.")
    st.stop()

retriever = get_retriever()

# ---------- Header ----------
st.markdown(
    f"<div class='hero'><h1>{config.COMPANY} Help</h1>"
    "<p>Ask about refunds, delivery or your account. Every answer comes from our help center, with sources.</p></div>",
    unsafe_allow_html=True,
)

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)

if not st.session_state.messages:
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = q
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("escalate"):
            st.markdown(f"<div class='escalate'>Need a person? {config.SUPPORT_EMAIL} &middot; {config.SUPPORT_PHONE}</div>", unsafe_allow_html=True)
        render_sources(m.get("sources", []))

prompt = st.chat_input("Ask about refunds, delivery or your account")
if st.session_state.pending:
    prompt, st.session_state.pending = st.session_state.pending, None

# ---------- Answer a new question ----------
if prompt:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources: list[dict] = []
        escalate = False

        quick = smalltalk_reply(prompt)
        if quick:
            answer = quick
            st.markdown(answer)
        else:
            try:
                with st.spinner("Searching the help center..."):
                    query = rewrite_query(prompt, history)
                    hits = retriever.search(query, top_k=top_k, min_score=min_score)

                if not hits:  # nothing relevant: skip the LLM entirely
                    answer, escalate = NO_ANSWER, True
                    st.markdown(answer)
                else:
                    placeholder, raw = st.empty(), ""
                    for token in stream_answer(prompt, hits, history, model):
                        raw += token
                        placeholder.markdown(raw + "▌")
                    answer = sanitize_citations(raw, len(hits))
                    placeholder.markdown(answer)

                    if is_refusal(answer):
                        escalate = True
                    else:
                        sources = [
                            {"n": n, "title": h.title, "section": h.section, "score": h.score, "snippet": snippet(h.text)}
                            for n, h in cited_hits(answer, hits)
                        ]
                        if not sources:
                            st.caption("This answer didn't cite a source. Please double-check with support.")
                            escalate = True
            except Exception as exc:
                answer = "Something went wrong while contacting the AI service. Please try again in a moment."
                st.error(f"{answer}\n\n`{exc}`")
                escalate = True

        if escalate:
            st.markdown(f"<div class='escalate'>Need a person? {config.SUPPORT_EMAIL} &middot; {config.SUPPORT_PHONE}</div>", unsafe_allow_html=True)
        render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources, "escalate": escalate})
