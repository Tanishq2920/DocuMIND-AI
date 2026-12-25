# DocuMind AI – Installation & Setup Guide

DocuMind AI is a locally running AI-powered document assistant. It allows you to upload PDF, DOCX and TXT files and ask questions about their contents.

It uses:
- **Streamlit** – User interface
- **Ollama** – Runs AI models locally
- **Qwen 2.5 (0.5B)** – Generates answers
- **Nomic Embed Text** – Converts text into embeddings
- **ChromaDB** – Stores document embeddings
- **LangChain** – Manages the RAG pipeline
- **FlashRank** – Improves document retrieval through reranking

All document processing and AI inference happen locally on your computer.

---

## 1. Prerequisites

Before starting, make sure you have:

- Windows 10 or Windows 11
- Python 3.11 or compatible version
- Git installed
- An internet connection for initial setup
- Sufficient disk space for Python packages and AI models

You do not need a GPU. However, performance depends on your computer's hardware.

## 2. Install Python

1. Visit https://www.python.org/downloads/
2. Download Python.
3. Run the installer.
4. Make sure to check **Add Python to PATH**.
5. Complete the installation.

Verify the installation in PowerShell:

```powershell
python --version
```

## 3. Install Ollama

Ollama allows you to run AI models directly on your computer.

1. Visit https://ollama.com/download
2. Download Ollama for Windows.
3. Install and launch it.

Open PowerShell and download the required models:

```powershell
ollama pull qwen2.5:0.5b
```

```powershell
ollama pull nomic-embed-text
```

Verify that both models are installed:

```powershell
ollama list
```

Keep Ollama running while using DocuMind AI.

## 4. Clone the Repository

Open PowerShell and navigate to the folder where you want to store the project.

Clone the repository:

```powershell
git clone https://github.com/Tanishq2920/DocuMIND-AI.git
```

Navigate into the project:

```powershell
cd DocuMIND-AI
```

## 5. Create a Virtual Environment

A virtual environment keeps the project's Python dependencies separate from other Python projects.

Create it:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

## 6. Install Dependencies

Install all required Python packages:

```powershell
pip install -r requirements.txt
```

Wait until the installation finishes.

## 7. Run DocuMind AI

Make sure Ollama is running and both models are downloaded.

Start the application:

```powershell
streamlit run app.py
```

Your browser should automatically open the application.

If it does not, open:

http://localhost:8501

## 8. How to Use

1. Open DocuMind AI in your browser.
2. Create or select a workspace.
3. Upload your PDF, DOCX or TXT documents.
4. Click **Process Documents**.
5. Wait for document processing to finish.
6. Enter your question in the chat interface.
7. Receive answers based on your uploaded documents.

You can manage your documents and chat with your document collection through the application.

## 9. Data Storage

DocuMind AI creates a `user_data` folder locally to store application data.

It contains information such as:

- Processed document vectors
- ChromaDB databases
- Workspace information
- Chat history
- Other application-generated data

Your uploaded documents and processed data remain on your computer.

**Important:** Do not upload your `user_data` folder to GitHub. It is generated locally for each user.

## 10. Troubleshooting

### Ollama connection error

If you see:

`Failed to connect to Ollama`

Make sure Ollama is installed and running.

Check installed models:

```powershell
ollama list
```

If a model is missing, download it again:

```powershell
ollama pull qwen2.5:0.5b
ollama pull nomic-embed-text
```

### Python is not recognized

Reinstall Python and make sure **Add Python to PATH** is selected.

### Dependencies are missing

Activate your virtual environment and run:

```powershell
pip install -r requirements.txt
```

### Application is not opening

Check whether the Streamlit server is running. Restart it using:

```powershell
streamlit run app.py
```

---

## 11. Stop the Application

To stop DocuMind AI, return to the PowerShell terminal and press:

```text
Ctrl + C
```

To use it again later, activate your virtual environment and run:

```powershell
streamlit run app.py
```

---

**DocuMind AI – Your documents. Your AI. Your machine.**