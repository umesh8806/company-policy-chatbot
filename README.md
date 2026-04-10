# company-policy-chatbot

# Company Policy Chatbot (RAG)

A local Retrieval-Augmented Generation (RAG) chatbot that answers questions from company policy documents.

## Features
- Local embeddings (no API key)
- FAISS vector database
- HuggingFace LLM (FLAN-T5)
- Fully offline

## Tech Stack
- LangChain
- FAISS
- HuggingFace Transformers

## Setup

```bash
git clone <repo-url>
cd company-policy-chatbot
pip install -r requirements.txt
python test_rag.py
