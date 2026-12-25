from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

texts = [
    "What is deep learning?",
    "What is machine learning?",
    "Explain neural networks.",
    "What is artificial intelligence?"
]

result = embeddings.embed_documents(texts)

print("Embedding successful!")
print("Total embeddings:", len(result))
print("Vector dimensions:", len(result[0]))
