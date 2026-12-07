"""Streamlit chat UI. Start the API first, then run:
    streamlit run ui/streamlit_app.py
Set API_URL if the API is not at http://localhost:8000."""

import os

import streamlit as st
from api_client import ApiClient, ApiError

API_URL = os.getenv("API_URL", "http://localhost:8000")

REASON_TEXT = {
    "no_relevant_context": "No passage in the documents was similar enough to your question.",
    "model_declined": "The most relevant passages do not contain the answer.",
    "no_valid_citations": "An answer could not be backed by a source passage, so it was withheld.",
    "invalid_model_output": "The AI returned an unusable response, so nothing was answered.",
}

st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide")
client = ApiClient(API_URL)

if "messages" not in st.session_state:
    st.session_state.messages = []


def where(item: dict) -> str:
    """'page 4' for PDFs, or the section / line range for DOCX and TXT."""
    if item.get("page") is not None:
        return f"page {item['page']}"
    return item.get("section") or ""


def render_result(result: dict, show_debug: bool) -> None:
    if result["answerable"]:
        st.markdown(result["answer"])
        with st.expander(f"Sources ({len(result['citations'])})"):
            for c in result["citations"]:
                st.markdown(f"**{c['source']}** ({where(c)}) · relevance {c['score']:.2f}")
                st.markdown(f"> {c['passage']}")
    else:
        st.warning("Not found in the uploaded documents.")
        st.caption(REASON_TEXT.get(result["reason"], result["reason"]))
    if show_debug:
        with st.expander(f"Retrieved chunks (top score: {result['top_score']})"):
            for row in result["retrieved"]:
                st.markdown(f"`{row['score']:.3f}` **{row['source']}** ({where(row)})")
                st.text(row["text"][:400])


# ---------------- sidebar: documents ----------------
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )
    if uploads and st.button("Index uploaded files", type="primary"):
        for f in uploads:
            try:
                with st.spinner(f"Indexing {f.name}..."):
                    result = client.upload(f.name, f.getvalue(), f.type)
                if result["status"] == "duplicate":
                    st.info(f"{f.name}: already indexed, skipped.")
                else:
                    st.success(f"{f.name}: indexed ({result['chunks']} chunks).")
            except ApiError as exc:
                st.error(f"{f.name}: {exc.detail}")

    try:
        documents = client.list_documents()
    except ApiError as exc:
        st.error(exc.detail)
        documents = []

    st.subheader(f"Indexed ({len(documents)})")
    if not documents:
        st.caption("No documents yet. Upload one to get started.")
    for doc in documents:
        name_col, delete_col = st.columns([4, 1])
        name_col.markdown(f"**{doc['source']}**  \n{doc['chunks']} chunks")
        if delete_col.button("Delete", key=f"delete_{doc['doc_id']}"):
            try:
                client.delete_document(doc["doc_id"])
            except ApiError as exc:
                st.error(exc.detail)
            st.rerun()

    st.divider()
    names = {d["doc_id"]: d["source"] for d in documents}
    selected = st.multiselect(
        "Limit search to", options=list(names), format_func=lambda doc_id: names[doc_id]
    )
    show_debug = st.toggle("Show retrieved chunks", help="See what the search found and its scores.")

# ---------------- main area: chat ----------------
st.title("Enterprise Knowledge Assistant")
st.caption("Ask questions about your uploaded documents. Answers cite their sources and refuse when the documents don't cover it.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_result(message["result"], show_debug)

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents..."):
                # Always fetch debug info; the toggle only decides whether to display it.
                result = client.ask(question, doc_ids=selected or None, include_debug=True)
            st.session_state.messages.append({"role": "assistant", "result": result})
            render_result(result, show_debug)
        except ApiError as exc:
            st.error(exc.detail)
