import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from app.utils import split_documents

VECTORSTORE_PATH = "vectorstore"
PDF_PATH = "data/policy.pdf"


def ingest_documents():
    print("[STEP 1] Loading PDF...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    print(f"[INFO] Loaded {len(documents)} pages")

    print("[STEP 2] Splitting...")
    chunks = split_documents(documents)

    print(f"[INFO] Created {len(chunks)} chunks")

    print("[STEP 3] Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("[STEP 4] Creating FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(VECTORSTORE_PATH)

    print("[SUCCESS] Ingestion complete.")


def ensure_vectorstore():
    if not os.path.exists(VECTORSTORE_PATH):
        print("[INIT] No vectorstore found. Running ingestion...")
        ingest_documents()
    else:
        print("[INIT] Vectorstore already exists. Skipping ingestion.")