"""Interactive web chatbot for the car-review RAG pipeline.

Run from the project root:
    streamlit run app.py
"""

import streamlit as st

from src.rag import RAGPipeline
from src.utils import load_clean_data


st.set_page_config(page_title="Car Review Chatbot", page_icon="🚗", layout="wide")


@st.cache_resource(show_spinner="Loading the review dataset and retrieval models...")
def load_rag_pipeline() -> RAGPipeline:
    """Load once per running web server, rather than on every message."""
    return RAGPipeline(load_clean_data("clean_car_reviews.csv"))


def show_sources(sources) -> None:
    """Render the retrieved reviews that support one chatbot answer."""
    if sources.empty:
        return

    with st.expander(f"View {len(sources)} retrieved review sources"):
        for _, source in sources.iterrows():
            st.markdown(
                f"**#{source['rank']} — {source['car_brand']} {source['car_model']}**  "
                f"Rating: {source['rating']}/5 · Sentiment: {source['sentiment']}  "
                f"· Relevance: {source['score']:.2f}"
            )
            st.caption(source["review_snippet"])


st.title("🚗 Car Review Assistant")
st.caption("Ask questions grounded in the car-review dataset. Answers are generated from retrieved reviews.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Reviews to use per answer", min_value=3, max_value=20, value=10)
    st.divider()
    st.markdown("**Try a question**")
    suggestions = [
        "Which Toyota is reliable and fuel efficient?",
        "What are the pros and cons of Mazda cars?",
        "Compare Toyota and Honda for reliability.",
        "Give me a summary of Subaru reviews.",
    ]
    for i, suggestion in enumerate(suggestions):
        if st.button(suggestion, key=f"suggestion_{i}", use_container_width=True):
            st.session_state.pending_question = suggestion
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

rag = load_rag_pipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message["sources"])

question = st.chat_input("Ask about reliability, price, comfort, safety, or a car brand...")
if question is None:
    question = st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching relevant reviews..."):
            answer = rag.ask_with_evidence(question, top_k=top_k)
        st.markdown(answer["response"])
        show_sources(answer["sources"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer["response"],
        "sources": answer["sources"],
    })
