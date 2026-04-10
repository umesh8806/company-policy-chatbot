from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

VECTORSTORE_PATH = "vectorstore"


# =========================
# LOAD VECTORSTORE
# =========================
def load_vectorstore():
    print("[STEP 5] Loading vectorstore...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("[SUCCESS] Vectorstore loaded.")
    return vectorstore


# =========================
# LOAD LLM (STABLE WAY)
# =========================
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def load_llm():
    print("[STEP 6] Loading FAST model (FLAN-T5)...")

    model_name = "google/flan-t5-base"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    print("[SUCCESS] LLM ready.")
    return tokenizer, model


# =========================
# GET ANSWER
# =========================
def get_answer(query, vectorstore, llm):
    tokenizer, model = llm

    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    docs = retriever.invoke(query)

    if not docs:
        return "I don't know"

    context = "\n\n".join([doc.page_content for doc in docs])
    context = context[:1500]

    prompt = f"""
Answer ONLY from the context.
If not found, say: I don't know.

Context:
{context}

Question:
{query}

Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    outputs = model.generate(
        **inputs,
        max_new_tokens=50
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return response.split("\n")[0]