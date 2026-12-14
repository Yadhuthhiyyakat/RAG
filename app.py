"""Streamlit web UI for chatting with indexed study documents."""

import streamlit as st

from agent import StudyAgent
from ask import LOCAL_SYSTEM_PROMPT
import config
from ingest import ingest_all
from llm import generate
from retrieval import EmptyDatabaseError, RetrievedChunk, format_context, list_documents, retrieve


def render_chunks_expander(chunks: list[RetrievedChunk]) -> None:
    """Display retrieved source chunks inside a collapsible Streamlit expander."""
    if not chunks:
        return
    with st.expander(f"Retrieved chunks ({len(chunks)})"):
        for chunk in chunks:
            dist = f" — cosine distance `{chunk.distance:.4f}`" if chunk.distance > 0 else ""
            st.markdown(f"**[{chunk.source} p{chunk.page}]**{dist}")
            st.text(chunk.text)


def init_state() -> None:
    """Initialize Streamlit session state for chat messages and the Gemini agent."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "agent" not in st.session_state:
        st.session_state.agent = None


def render_sidebar() -> str:
    """Render backend selector, ingestion trigger, and indexed docs list; return backend."""
    with st.sidebar:
        st.header("Settings")
        backend = st.selectbox("LLM Backend", ["gemini", "local"], index=0)

        col1, col2 = st.columns(2)
        if col1.button("Re-run Ingestion", use_container_width=True):
            with st.spinner("Indexing docs/..."):
                try:
                    indexed, skipped, new_chunks = ingest_all()
                    st.success(f"{indexed} indexed, {skipped} skipped, {new_chunks} chunks.")
                except RuntimeError as err:
                    st.error(str(err))

        if col2.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.agent = None
            st.rerun()

        st.divider()
        st.subheader("Indexed Documents")
        try:
            docs = list_documents()
            for name, count in docs.items():
                st.markdown(f"- `{name}` ({count} chunks)")
        except EmptyDatabaseError:
            st.info("No documents indexed yet. Add files to `docs/` and click Re-run Ingestion.")
        except RuntimeError as err:
            st.error(str(err))

    return backend


def main() -> None:
    """Run the Streamlit Chat with My Documents application."""
    st.set_page_config(page_title="Chat with My Documents", layout="centered")
    st.title("Chat with My Documents")
    init_state()
    backend = render_sidebar()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_chunks_expander(msg.get("chunks", []))

    if prompt := st.chat_input("Ask a question about your study documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt, "chunks": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                if backend == "gemini":
                    if st.session_state.agent is None:
                        st.session_state.agent = StudyAgent()
                    with st.spinner("Thinking..."):
                        answer, chunks = st.session_state.agent.ask(prompt)
                    st.markdown(answer)
                else:
                    chunks = retrieve(prompt, top_k=config.TOP_K)
                    full_prompt = f"Context:\n{format_context(chunks)}\n\nQuestion: {prompt}"
                    answer = st.write_stream(
                        generate(prompt=full_prompt, system=LOCAL_SYSTEM_PROMPT, backend="local", stream=True)
                    )

                render_chunks_expander(chunks)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "chunks": chunks}
                )
            except (EmptyDatabaseError, RuntimeError) as err:
                st.error(str(err))


if __name__ == "__main__":
    main()
