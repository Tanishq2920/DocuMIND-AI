import streamlit as st
import os
import re
import json
import uuid
import traceback
import tempfile

from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.retrievers import MultiQueryRetriever

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)

from flashrank import Ranker, RerankRequest


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: #ffffff;
}

.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

[data-testid="stSidebar"] {
    background-color: #151922;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
}

.subtitle {
    color: #9ca3af;
    font-size: 15px;
}

.metric-card {
    background: #1b2230;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #30394b;
}

.document-card {
    background: #1b2230;
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
    border: 1px solid #30394b;
}

.stButton button {
    border-radius: 8px;
    font-weight: 600;
}

[data-testid="stChatMessage"] {
    background-color: #171e2a;
    border-radius: 12px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. CONSTANTS AND DIRECTORIES
# =====================================================

DATA_DIR = Path("user_data")
DATA_DIR.mkdir(exist_ok=True)

OLLAMA_URL = "http://localhost:11434"

EMBEDDING_MODEL = "nomic-embed-text"

LLM_MODEL = "qwen2.5:0.5b"


# =====================================================
# 4. INITIALIZE MODELS
# =====================================================

@st.cache_resource
def load_models():

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL
    )

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
        base_url=OLLAMA_URL
    )

    ranker = Ranker(
        model_name="ms-marco-MiniLM-L-12-v2",
        cache_dir=str(DATA_DIR / "ranker_cache")
    )

    return embeddings, llm, ranker


# =====================================================
# 5. WORKSPACE MANAGEMENT
# =====================================================

def safe_workspace_name(name):

    name = name.strip().lower()

    name = re.sub(r"[^a-z0-9_-]", "_", name)

    return name[:50]


def get_workspace_path(workspace):

    return DATA_DIR / safe_workspace_name(workspace)


def get_manifest_path(workspace):

    return get_workspace_path(workspace) / "manifest.json"


def load_manifest(workspace):

    path = get_manifest_path(workspace)

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_manifest(workspace, manifest):

    path = get_manifest_path(workspace)

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)


def load_chat_history(workspace):

    path = get_workspace_path(workspace) / "chat_history.json"

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_chat_history(workspace, history):

    path = get_workspace_path(workspace) / "chat_history.json"

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)


# =====================================================
# 6. LOAD PERSISTENT VECTOR DATABASE
# =====================================================

def load_vectorstore(workspace, embeddings):

    workspace_path = get_workspace_path(workspace)

    chroma_path = workspace_path / "chroma_db"

    chroma_path.mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma(
        collection_name="documents",
        persist_directory=str(chroma_path),
        embedding_function=embeddings
    )

    return vectorstore


# =====================================================
# 7. DOCUMENT LOADER
# =====================================================

def load_uploaded_document(uploaded_file):

    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())

        temp_path = temp_file.name

    try:

        if suffix == ".pdf":

            loader = PyPDFLoader(temp_path)

        elif suffix == ".docx":

            loader = Docx2txtLoader(temp_path)

        elif suffix == ".txt":

            loader = TextLoader(
                temp_path,
                encoding="utf-8"
            )

        else:

            raise ValueError("Unsupported document format.")

        documents = loader.load()

        return documents

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================================
# 8. DOCUMENT PROCESSING
# =====================================================

def process_documents(
    uploaded_files,
    workspace,
    vectorstore
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    manifest = load_manifest(workspace)

    total_files = len(uploaded_files)

    progress = st.progress(0)

    status = st.empty()

    for file_index, uploaded_file in enumerate(uploaded_files):

        filename = uploaded_file.name

        status.info(f"Reading document: {filename}")

        try:

            documents = load_uploaded_document(uploaded_file)

            if not documents:
                raise ValueError(
                    f"No text found in {filename}."
                )

            source_id = str(uuid.uuid4())

            preview = "\n\n".join(
                doc.page_content for doc in documents
            )

            chunks = splitter.split_documents(documents)

            if not chunks:
                raise ValueError(
                    f"No usable text chunks in {filename}."
                )

            # Add metadata

            for chunk in chunks:

                chunk.metadata["source"] = filename

                chunk.metadata["source_id"] = source_id

            # Add chunks in batches

            batch_size = 4

            for start in range(0, len(chunks), batch_size):

                batch = chunks[start:start + batch_size]

                vectorstore.add_documents(batch)

                completed = min(
                    start + batch_size,
                    len(chunks)
                )

                status.info(
                    f"Processing {filename}: "
                    f"{completed}/{len(chunks)} chunks"
                )

            # Save manifest

            manifest[source_id] = {
                "filename": filename,
                "chunks": len(chunks),
                "preview": preview[:10000]
            }

            save_manifest(workspace, manifest)

            progress.progress(
                (file_index + 1) / total_files
            )

        except Exception:
            raise

    status.success("Document processing completed!")

    return load_manifest(workspace)


# =====================================================
# 9. MULTIQUERY RETRIEVAL
# =====================================================

def retrieve_documents(query, vectorstore, llm):

    base_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 10,
            "fetch_k": 25,
            "lambda_mult": 0.5
        }
    )

    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )

    try:

        documents = multi_query_retriever.invoke(query)

    except Exception as error:

        st.warning(
            f"Multi-query retrieval failed. "
            f"Using standard retrieval instead. {error}"
        )

        documents = base_retriever.invoke(query)

    return documents


# =====================================================
# 10. FLASHRANK RERANKING
# =====================================================

def rerank_documents(query, documents, ranker):

    if not documents:
        return []

    passages = []

    for index, doc in enumerate(documents):

        passages.append({
            "id": index,
            "text": doc.page_content,
            "meta": doc.metadata
        })

    rerank_request = RerankRequest(
        query=query,
        passages=passages
    )

    results = ranker.rerank(rerank_request)

    reranked_docs = []

    for result in results[:4]:

        original_index = result["id"]

        reranked_docs.append(
            documents[original_index]
        )

    return reranked_docs


# =====================================================
# 11. ANSWER GENERATION
# =====================================================

def generate_answer(query, documents, llm):

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are DocuMind AI, a document-based AI assistant.

            Answer the user's question using ONLY the
            information provided in the context.

            Do not make up facts.

            If the answer is not available in the context,
            clearly say:

            "I could not find the answer in the uploaded documents."

            Keep your answer clear and structured.
            """
        ),

        (
            "human",
            """
            DOCUMENT CONTEXT:

            {context}

            USER QUESTION:

            {question}

            ANSWER:
            """
        )

    ])

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    return llm.stream(final_prompt)


# =====================================================
# 12. SIDEBAR
# =====================================================

st.sidebar.markdown("## 📚 DocuMind AI")

st.sidebar.caption("Your personal document intelligence system")

st.sidebar.divider()

workspace_input = st.sidebar.text_input(
    "Workspace name",
    value="my_documents"
)

workspace = safe_workspace_name(workspace_input)

if not workspace:
    st.error("Please enter a valid workspace name.")
    st.stop()


if "active_workspace" not in st.session_state:

    st.session_state.active_workspace = workspace


if st.session_state.active_workspace != workspace:

    st.session_state.active_workspace = workspace

    st.session_state.chat_history = load_chat_history(workspace)

    st.session_state.pop("vectorstore", None)

    st.rerun()


st.sidebar.success(f"Workspace: {workspace}")


# =====================================================
# 13. INITIALIZE SESSION STATE
# =====================================================

if "chat_history" not in st.session_state:

    st.session_state.chat_history = load_chat_history(workspace)


if "embeddings" not in st.session_state:

    with st.spinner("Loading local AI models..."):

        try:

            (
                st.session_state.embeddings,
                st.session_state.llm,
                st.session_state.ranker
            ) = load_models()

        except Exception:

            st.error("Could not load AI models.")

            with st.expander("Technical error details", expanded=True):
                st.code(traceback.format_exc())

            st.stop()


embeddings = st.session_state.embeddings

llm = st.session_state.llm

ranker = st.session_state.ranker


if "vectorstore" not in st.session_state:

    try:

        st.session_state.vectorstore = load_vectorstore(
            workspace,
            embeddings
        )

    except Exception:

        st.error("Could not load vector database.")

        with st.expander("Technical error details", expanded=True):
            st.code(traceback.format_exc())

        st.stop()


vectorstore = st.session_state.vectorstore


# =====================================================
# 14. SIDEBAR DOCUMENT MANAGEMENT
# =====================================================

st.sidebar.divider()

st.sidebar.markdown("### 📂 Your Documents")

manifest = load_manifest(workspace)

if manifest:

    for source_id, info in list(manifest.items()):

        with st.sidebar.expander(info["filename"]):

            st.caption(f"Chunks: {info['chunks']}")

            if st.button(
                "👁 Preview",
                key=f"preview_{source_id}"
            ):

                st.session_state.preview_document = source_id

            if st.button(
                "🗑 Remove",
                key=f"remove_{source_id}"
            ):

                try:

                    vectorstore.delete(
                        where={"source_id": source_id}
                    )

                    del manifest[source_id]

                    save_manifest(workspace, manifest)

                    st.success("Document removed.")

                    st.rerun()

                except Exception:

                    st.error("Could not remove document.")

                    with st.expander("Technical error details"):
                        st.code(traceback.format_exc())

else:

    st.sidebar.info("No documents uploaded yet.")


# =====================================================
# 15. MAIN HEADER
# =====================================================

col1, col2 = st.columns([3, 1])

with col1:

    st.markdown(
        '<div class="main-title">DocuMind AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Chat with your documents using local AI.'
        '</div>',
        unsafe_allow_html=True
    )

with col2:

    st.markdown("### 🟢 Local AI")
    st.caption("Ollama connected")


st.divider()


# =====================================================
# 16. DOCUMENT PREVIEW
# =====================================================

preview_id = st.session_state.get("preview_document")

if preview_id and preview_id in manifest:

    info = manifest[preview_id]

    st.markdown("### 📄 Document Preview")

    st.caption(info["filename"])

    with st.container(border=True):

        st.text_area(
            "Extracted document text",
            value=info["preview"],
            height=250,
            disabled=True
        )

    if st.button("Close Preview"):

        del st.session_state.preview_document

        st.rerun()


# =====================================================
# 17. DOCUMENT UPLOAD
# =====================================================

with st.expander(
    "➕ Upload Documents",
    expanded=not bool(manifest)
):

    st.markdown(
        "Upload PDF, DOCX or TXT files. "
        "You can select multiple documents."
    )

    uploaded_files = st.file_uploader(
        "Drag and drop your documents here",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "⚡ Process Documents",
        type="primary",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning("Please upload at least one document.")

        else:

            try:

                with st.spinner("Processing your documents..."):

                    manifest = process_documents(
                        uploaded_files,
                        workspace,
                        vectorstore
                    )

                st.success("Your documents are ready!")

                st.rerun()

            except Exception as error:

                st.error(
                    f"Document processing failed: {error}"
                )

                with st.expander(
                    "View complete error details",
                    expanded=True
                ):

                    st.code(traceback.format_exc())


# =====================================================
# 18. DASHBOARD METRICS
# =====================================================

manifest = load_manifest(workspace)

total_documents = len(manifest)

total_chunks = sum(
    info["chunks"] for info in manifest.values()
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Documents",
        total_documents
    )

with col2:

    st.metric(
        "Total Chunks",
        total_chunks
    )

with col3:

    st.metric(
        "Chat Messages",
        len(st.session_state.chat_history)
    )


st.divider()


# =====================================================
# 19. CHAT HISTORY
# =====================================================

st.markdown("## 💬 Chat with your documents")

history_col, clear_col = st.columns([4, 1])

with history_col:

    st.caption("Your conversations are saved in this workspace.")

with clear_col:

    if st.button("🗑 Clear Chat"):

        st.session_state.chat_history = []

        save_chat_history(workspace, [])

        st.rerun()


for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📚 Sources"):

                for source in message["sources"]:

                    st.write(source)


# =====================================================
# 20. CHAT INPUT AND STREAMING RESPONSE
# =====================================================

query = st.chat_input(
    "Ask anything about your uploaded documents..."
)

if query:

    if not manifest:

        st.warning("Upload and process documents first.")

    else:

        st.session_state.chat_history.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):

            st.markdown(query)

        try:

            with st.chat_message("assistant"):

                with st.spinner("Searching your documents..."):

                    retrieved_docs = retrieve_documents(
                        query,
                        vectorstore,
                        llm
                    )

                    relevant_docs = rerank_documents(
                        query,
                        retrieved_docs,
                        ranker
                    )

                if not relevant_docs:

                    answer = (
                        "I could not find the answer "
                        "in the uploaded documents."
                    )

                    st.markdown(answer)

                else:

                    response_stream = generate_answer(
                        query,
                        relevant_docs,
                        llm
                    )

                    answer = st.write_stream(response_stream)

                sources = []

                for doc in relevant_docs:

                    filename = doc.metadata.get(
                        "source",
                        "Unknown document"
                    )

                    page = doc.metadata.get("page")

                    if page is not None:

                        source_text = (
                            f"{filename} — Page {page + 1}"
                        )

                    else:

                        source_text = filename

                    if source_text not in sources:

                        sources.append(source_text)

                if sources:

                    with st.expander("📚 Sources used"):

                        for source in sources:

                            st.write(f"• {source}")

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

            save_chat_history(
                workspace,
                st.session_state.chat_history
            )

        except Exception:

            st.error("Something went wrong.")

            with st.expander(
                "View complete error details",
                expanded=True
            ):

                st.code(traceback.format_exc())

            if (
                st.session_state.chat_history
                and st.session_state.chat_history[-1]["role"] == "user"
            ):

                st.session_state.chat_history.pop()