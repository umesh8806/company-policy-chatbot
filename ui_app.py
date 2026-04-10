import streamlit as st

from app.ingestion import ensure_vectorstore
from app.rag_pipeline import load_vectorstore, load_llm, get_answer


st.set_page_config(page_title="Company Policy Chatbot")

st.title("📄 Company Policy Chatbot")
st.write("Ask questions from your policy document")

# =========================
# LOAD SYSTEM (CACHE)
# =========================
@st.cache_resource
def initialize_system():
    ensure_vectorstore()
    vectorstore = load_vectorstore()
    llm = load_llm()
    return vectorstore, llm


vectorstore, llm = initialize_system()

# =========================
# USER INPUT
# =========================
query = st.text_input("Enter your question:")

if query:
    with st.spinner("Generating answer..."):
        answer = get_answer(query, vectorstore, llm)

    st.subheader("Answer")
    st.write(answer)