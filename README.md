# RAG Chatbot

A Streamlit prototype for asking questions about a PDF using retrieval-augmented generation (RAG). It combines semantic search over document passages with **TinyLlama running locally through Ollama**.

## What it does

- Accepts a PDF through a Streamlit upload control.
- Extracts text and builds an in-memory FAISS index.
- Retrieves three relevant passages for a question.
- Prompts the local model to answer using those passages.

## Retrieval pipeline

| Stage | Implementation |
| --- | --- |
| Load | `PyPDFLoader` extracts PDF text |
| Split | `RecursiveCharacterTextSplitter`, with a target chunk size of 500 characters and 50-character overlap |
| Embed | `all-MiniLM-L6-v2` through Sentence Transformers |
| Index | FAISS vector similarity search |
| Retrieve | Top 3 matching chunks |
| Generate | TinyLlama through Ollama |
| Display | Streamlit interface |

The splitter uses character-based lengths by default; the chunk size is not 500 words.

## Quick start

### 1. Set up Python dependencies

```bash
git clone https://github.com/Alameen-2301/rag-chatbot.git
cd rag-chatbot
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install streamlit langchain-community langchain-core langchain-text-splitters faiss-cpu sentence-transformers pypdf
```

**Compatibility:** The current script uses the `langchain_community` integrations for embeddings and Ollama. Dependencies are not pinned, and compatibility with the latest package releases has not been verified. Current [LangChain Ollama documentation](https://docs.langchain.com/oss/python/integrations/llms/ollama) uses the separate `langchain-ollama` integration.

### 2. Prepare the local model

Install [Ollama](https://ollama.com/) and ensure its service is running. If needed, start it in a separate terminal with `ollama serve`.

```bash
ollama pull tinyllama
```

### 3. Launch the app

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, upload a text-based PDF, and enter a question about its contents.

The first run downloads the embedding model as well as the Ollama model. After the models are available, the code uses local embedding and generation components.

## Example questions

For a text-based research paper, try:

- What problem does the paper address?
- What method does it propose?
- What limitations are mentioned?

## Limitations

- Retrieved context can be incomplete, and generated answers can be incorrect.
- The interface does not display source passages or citations.
- Scanned PDFs need OCR; the current app does not include an OCR step.
- The document index is rebuilt on Streamlit reruns rather than cached.
- This is a single-document question-answering prototype without conversation memory.
- Dependency versions are not pinned.

## Implementation

[Streamlit application](app.py)

**Stack:** Python · Streamlit · LangChain · FAISS · Sentence Transformers · Ollama · PyPDF
