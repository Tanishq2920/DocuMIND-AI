# DocuMind AI – Setup Guide

A local, document-based AI assistant that allows users to upload PDF, DOCX, and TXT files and ask questions about their content.

## Features

- Upload multiple PDF, DOCX, and TXT documents.
- Extract and process document content.
- Split documents into manageable text chunks.
- Generate embeddings using Nomic Embed Text.
- Store embeddings in persistent ChromaDB.
- MultiQueryRetriever for improved document retrieval.
- MMR (Maximum Marginal Relevance) retrieval.
- FlashRank for document chunk reranking.
- Qwen 2.5 for local answer generation.
- Streaming AI responses.
- Document preview and individual document deletion.
- Persistent document collections.
- Persistent chat history.
- Workspace-based document management.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python |
| LLM | Qwen 2.5 0.5B |
| Embedding Model | Nomic Embed Text |
| Vector Database | ChromaDB |
| RAG Framework | LangChain |
| Retrieval | MultiQueryRetriever + MMR |
| Reranking | FlashRank |
| Local Model Runtime | Ollama |

## Prerequisites

Install the following:

1. Python 3.10 or higher.
2. Ollama.
3. Git.

Download Ollama:

https://ollama.com/download

Download Python:

https://www.python.org/downloads/

## 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project:

```bash
cd YOUR_PROJECT_NAME
```

## 2. Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Install Local AI Models

Make sure Ollama is installed and running.

Pull the Qwen model:

```bash
ollama pull qwen2.5:0.5b
```

Pull the embedding model:

```bash
ollama pull nomic-embed-text
```

Verify installed models:

```bash
ollama list
```

Expected models:

```text
qwen2.5:0.5b
nomic-embed-text
```

Ollama runs locally at:

```text
http://localhost:11434
```

## 5. Run the Application

From the project directory:

```bash
streamlit run app.py
```

Open the application:

```text
http://localhost:8501
```

## 6. How to Use

1. Open DocuMind AI.
2. Enter a workspace name.
3. Upload one or multiple PDF, DOCX, or TXT documents.
4. Click Process Documents.
5. Wait for document processing to finish.
6. Ask questions about your uploaded documents.
7. View answers and their document sources.
8. Preview or individually remove uploaded documents.

## RAG Pipeline

### Document Ingestion

```text
Document Upload
      |
      v
Document Loader
      |
      v
Text Extraction
      |
      v
Text Chunking
      |
      v
Nomic Embeddings
      |
      v
ChromaDB
      |
      v
Persistent Storage
```

### Retrieval and Generation

```text
User Question
      |
      v
MultiQueryRetriever
      |
      v
Generate Alternative Queries
      |
      v
MMR Retrieval
      |
      v
ChromaDB
      |
      v
Retrieved Chunks
      |
      v
FlashRank Reranking
      |
      v
Top Relevant Chunks
      |
      v
Qwen 2.5
      |
      v
Streaming Answer + Sources
```

## 7. Data Persistence

The application automatically creates a `user_data` directory.

```text
user_data/
    |
    ├── my_documents/
    |       |
    |       ├── chroma_db/
    |       ├── manifest.json
    |       └── chat_history.json
    |
    └── ranker_cache/
```

- `chroma_db/`: Stores document embeddings and text.
- `manifest.json`: Stores document information and extracted previews.
- `chat_history.json`: Stores workspace conversations.
- `ranker_cache/`: Stores the downloaded FlashRank model.

Documents and chat history persist after restarting the application.

**Important:** Do not delete the `user_data` directory if you want to retain your stored documents and conversations.

## 8. Important Notes

- Qwen 2.5 and Nomic Embed Text run locally through Ollama.
- FlashRank downloads its reranking model on first use.
- An internet connection may be required for initial dependency and model downloads.
- The application is currently designed for local use.
- Workspace names provide organization, not user authentication.
- Do not upload private documents to a publicly accessible deployment without implementing authentication and access controls.

## License

Add your preferred open-source license before distributing the project.