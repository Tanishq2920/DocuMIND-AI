
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# 1. Load PDF
data = PyPDFLoader("document_loaders/deeplearning.pdf")
docs = data.load()

print("Total pages:", len(docs))

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))

# 3. Initialize embedding model
embedding_model = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

# 4. Create vector database
vectorstore = Chroma(
    collection_name="deep_learning",
    embedding_function=embedding_model,
    persist_directory="chroma-db-new"
)

# 5. Add chunks in batches of 4
batch_size = 4

for i in range(0, len(chunks), batch_size):

    batch = chunks[i:i + batch_size]

    vectorstore.add_documents(batch)

    print(f"Processed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

print("Vector database created successfully!")
