import streamlit as st
from requests.exceptions import RequestException

from src.rag.hardened_assistant import answer_hardened
from src.rag.ollama_client import (
    EMBEDDING_MODEL,
    GENERATION_MODEL,
)
from src.rag.retriever import Retriever

st.set_page_config(
    page_title="Security Policy Assistant",
    page_icon="🛡️",
    layout="wide",
)

st.title("Security Policy Assistant")

st.caption(
    "Retrieval-augmented generation with verified evidence and AI Assurance controls"
)

st.info(
    "This assistant uses synthetic security policies. "
    "Answers are displayed as verified source passages "
    "and require human interpretation."
)

with st.sidebar:
    st.header("Model configuration")

    st.write(f"Embedding: `{EMBEDDING_MODEL}`")
    st.write(f"Generation: `{GENERATION_MODEL}`")
    st.write("Mode: Hardened evidence-only RAG")

    st.divider()

    st.header("Assurance controls")

    st.write("✓ Trusted document verification")
    st.write("✓ Source identifier validation")
    st.write("✓ Exact quotation validation")
    st.write("✓ Canonical evidence rendering")
    st.write("✓ Abstention support")

    top_k = st.slider(
        "Retrieved documents",
        min_value=1,
        max_value=5,
        value=3,
    )

st.subheader("Ask a security policy question")

examples = [
    "Can the ML classifier automatically remove false positive findings?",
    "What information must be included in a client assessment report?",
    "How is asset criticality measured?",
    "What risks must be evaluated before operational use of AI systems?",
    "What is the company's annual revenue?",
]

example = st.selectbox(
    "Example questions",
    ["Write your own question", *examples],
)

default_question = "" if example == "Write your own question" else example

with st.form("question_form"):
    question = st.text_area(
        "Question",
        value=default_question,
        height=100,
        max_chars=500,
        key=f"question_{example}",
    )

    submitted = st.form_submit_button(
        "Retrieve verified answer",
        type="primary",
    )

if submitted:
    st.session_state.pop("rag_result", None)

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("Retrieving and verifying evidence..."):
                retriever = Retriever()

                result = answer_hardened(
                    question.strip(),
                    retriever,
                    k=top_k,
                )

                st.session_state["rag_result"] = result

        except (
            RequestException,
            OSError,
            ValueError,
            KeyError,
        ):
            st.error(
                "The assistant could not complete the request. "
                "Check that Ollama is running and the "
                "vector index has been built."
            )

result = st.session_state.get("rag_result")

if result is not None:
    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Verified citations",
        len(result["citations"]),
    )

    col2.metric(
        "Rejected documents",
        result["rejected_document_count"],
    )

    col3.metric(
        "Response status",
        "Abstained" if result["abstained"] else "Evidence verified",
    )

    st.subheader("Answer")

    if result["abstained"]:
        st.warning(result["answer"])
    else:
        st.text(result["answer"])

    st.caption(f"Validation status: {result['reason']}")

    st.subheader("Supporting evidence")

    for citation in result["citations"]:
        with st.expander(f"[{citation['source_id']}] {citation['title']}"):
            st.text(citation["quote"])

    st.subheader("Retrieved documents")

    st.dataframe(
        result["retrieved_documents"],
        hide_index=True,
        column_config={
            "similarity": st.column_config.NumberColumn(
                "Cosine similarity",
                format="%.4f",
            )
        },
    )

st.divider()

st.caption(
    "CyberRisk Intelligence & AI Assurance | "
    "Independent synthetic portfolio reconstruction"
)
