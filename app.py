import streamlit as st
from src.search import RAGSearch

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="centered")
st.title("📚 RAG Document Chat")
st.caption("Ask questions about your documents.")

@st.cache_resource(show_spinner="Loading RAG pipeline...")
def get_rag():
    return RAGSearch()

rag = get_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            answer = rag.search_and_summarize(query, top_k=5)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
