# AmbedkarGPT-Intern-Task

Command-line Q&A over a short excerpt of Dr. B.R. Ambedkar's "Annihilation of Caste" using a local RAG pipeline.

## Overview
- Loads `speech.txt`, splits it into chunks, embeds with `sentence-transformers/all-MiniLM-L6-v2`, stores in local ChromaDB, retrieves relevant chunks for a question, and answers via `Ollama` running `mistral` (7B).
- Orchestrated with `LangChain` (community integrations for Chroma, HuggingFace, and Ollama).

## Prerequisites
- Windows with Conda and Python 3.8+ (recommended 3.10).
- Ollama installed and the `mistral` model pulled.
- Internet access for the first run to download the sentence-transformers model.

> Note: Detailed Windows + Conda setup steps are provided in the chat as requested. This README focuses on project usage and structure.

## Install Dependencies
Inside your Conda environment:

```bash
pip install -r requirements.txt
```

Ensure `ollama` has `mistral` available:

```powershell
ollama pull mistral
```

## Run
First build the vector store (or whenever you change `speech.txt`):

```bash
python main.py --rebuild
```

Ask a one-off question:

```bash
python main.py --question "What is considered the real remedy in the speech?"
```

Use interactive mode:

```bash
python main.py
```

Options:
- `--speech-path` Path to the text file (default `speech.txt`).
- `--persist-dir` Directory to persist Chroma (default `data/chroma_db`).
- `--rebuild` Force rebuilding the vector store from `speech.txt`.
- `--k` Number of chunks to retrieve (default `3`).

## Project Structure
- `main.py` — CLI app implementing the RAG pipeline.
- `speech.txt` — Provided excerpt from Ambedkar's work.
- `requirements.txt` — Python dependencies.
- `README.md` — This document.

## Implementation Details
- `TextLoader` loads `speech.txt`.
- `CharacterTextSplitter` splits text into manageable chunks.
- `HuggingFaceEmbeddings` uses `sentence-transformers/all-MiniLM-L6-v2` (CPU-friendly).
- `Chroma` stores embeddings locally in `data/chroma_db`.
- `RetrievalQA` feeds retrieved context to `Ollama(Mistral)` for answer generation with a prompt that discourages hallucination.

## Troubleshooting
- If `Ollama` is not running or `mistral` isn't pulled, run `ollama pull mistral` and test with `ollama run mistral "Hello"`.
- If imports fail for `langchain_community`, ensure both `langchain` and `langchain-community` are installed.
- First run may take time to download the sentence-transformers model and build embeddings.

## License
No license specified for the assignment; use locally for evaluation purposes.