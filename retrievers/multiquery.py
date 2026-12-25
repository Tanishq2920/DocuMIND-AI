
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
import logging

# Documents
docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]

logging.basicConfig()
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

# Local embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Create vectorstore from docs array
vectorstore = Chroma.from_documents(docs, embeddings)

# Retriever
retriever = vectorstore.as_retriever()

# Local LLM
llm = ChatOllama(
    model="qwen2.5:0.5b",
    temperature=0
)

# MultiQueryRetriever
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)

# Query
query = "What is gradient descent?"

docs = multi_query_retriever.invoke(query)

print("\nRetrieved Documents:\n")

for doc in docs:
    print(doc.page_content)



print(multi_query_retriever.invoke(query.page_content if hasattr(query, "page_content") else query))