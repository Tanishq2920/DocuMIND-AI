from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# 1. Local Embedding Model
embedding_model = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

# 2. Load Existing ChromaDB
vectorstore = Chroma(
    collection_name="deep_learning",
    persist_directory="chroma-db-new",
    embedding_function=embedding_model
)

# 3. Create MMR Retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# 4. Local LLM
llm = ChatOllama(
    model="qwen2.5:0.5b",
    temperature=0,
    base_url="http://localhost:11434"
)

# 5. Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("Local RAG system created successfully!")
print("LLM: Qwen 2.5 (0.5B)")
print("Embeddings: Nomic Embed Text")
print("Press 0 to exit.")

# 6. Question Answering Loop
while True:

    query = input("\nYou: ")

    if query == "0":
        print("Exiting RAG system...")
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Generate answer using local LLM
    response = llm.invoke(final_prompt)

    print(f"\nAI: {response.content}")
