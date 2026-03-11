from src.search import RAGSearch


def main():
    print("=" * 50)
    print("  RAG Chat - Ask questions about your documents")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 50)

    rag = RAGSearch()

    while True:
        query = input("\nYou: ").strip()
        if not query:
            continue
        if query.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        answer = rag.search_and_summarize(query, top_k=5)
        print(f"\nAssistant: {answer}")


if __name__ == "__main__":
    main()
