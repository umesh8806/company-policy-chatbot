from app.ingestion import ensure_vectorstore
from app.rag_pipeline import load_vectorstore, load_llm, get_answer


def main():
    print("=== STARTING RAG SYSTEM ===")

    ensure_vectorstore()

    vectorstore = load_vectorstore()
    llm = load_llm()

    print("\n[SYSTEM READY]\n")

    while True:
        query = input("Enter your question (or 'exit'): ")

        if query.lower() == "exit":
            break

        answer = get_answer(query, vectorstore, llm)

        print("\n=== ANSWER ===")
        print(answer)
        print()


if __name__ == "__main__":
    main()