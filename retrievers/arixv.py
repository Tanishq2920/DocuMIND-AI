from langchain_community.retrievers import ArxivRetriever

# Create the retriever
retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

# Search arXiv
docs = retriever.invoke("large language models")

# Print results
for i, doc in enumerate(docs):

    print(f"\nResult {i+1}")

    print("Title:", doc.metadata.get("Title"))
    print("Authors:", doc.metadata.get("Authors"))

    print("\nSummary:")
    print(doc.page_content[:500])
