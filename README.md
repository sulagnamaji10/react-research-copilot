# ReAct Research Copilot

## Overview

The **ReAct Research Copilot** is a Retrieval-Augmented Generation (RAG) application that answers user questions using a local document corpus. It combines document retrieval with Large Language Model (LLM) reasoning following the **ReAct (Reason + Act)** paradigm.

The application performs the following workflow:

1. Load documents from a local corpus.
2. Split documents into smaller chunks.
3. Generate embeddings for each chunk.
4. Store embeddings in a FAISS vector database.
5. Retrieve the most relevant chunks based on the user's query.
6. Use an LLM (Ollama) to generate an answer grounded in the retrieved context.

---

# Features

- ReAct-inspired reasoning workflow
- Retrieval-Augmented Generation (RAG)
- Local document search
- Semantic search using Sentence Transformers
- FAISS vector database
- Ollama LLM integration
- Modular architecture
- Command-line interface
- Evaluation script for testing multiple questions

---

# Project Structure

```
ReAct Research Copilot/
│
├── corpus/                    # Sample documents and PDFs
├── data/
├── notebooks/
│   └── research_copilot.ipynb
│
├── src/
│   ├── agent/
│   │   ├── react_agent.py
│   │   └── state.py
│   │
│   ├── chunking/
│   │   └── text_chunker.py
│   │
│   ├── embeddings/
│   │   └── embedding_generator.py
│   │
│   ├── evaluation/
│   │   └── evaluate.py
│   │
│   ├── llm/
│   │   └── ollama_client.py
│   │
│   ├── loaders/
│   │   └── document_loader.py
│   │
│   ├── retriever/
│   │   └── retriever.py
│   │
│   ├── tools/
│   │   ├── search_tool.py
│   │   ├── open_file_tool.py
│   │   └── read_chunk_tool.py
│   │
│   ├── utils/
│   │   └── pipeline.py
│   │
│   └── vectorstore/
│       └── faiss_store.py
│
├── tests/
│
├── react_copilot.py
├── requirements.txt
└── README.md
```

---

# System Architecture

```
                 User Question
                       │
                       ▼
                ReAct Agent
                       │
                       ▼
                  Search Tool
                       │
                       ▼
                  Retriever
                       │
                       ▼
              FAISS Vector Store
                       │
                       ▼
          Sentence Transformer Embeddings
                       │
                       ▼
              Chunked Local Documents
                       │
                       ▼
               Original Document Corpus
```

The retrieved context is passed to the Ollama language model to generate the final response.

---

# Workflow

### 1. Document Loading

Documents (Markdown and PDF files) are loaded from the local corpus.

---

### 2. Text Chunking

Large documents are split into overlapping chunks to improve retrieval quality.

---

### 3. Embedding Generation

Each chunk is converted into a dense vector representation using the Sentence Transformer model.

---

### 4. Vector Store

Embeddings are indexed using FAISS for efficient similarity search.

---

### 5. Retrieval

Given a user query, the retriever finds the most semantically similar document chunks.

---

### 6. ReAct Agent

The agent:

- Understands the user's question.
- Selects the appropriate tool.
- Retrieves relevant information.
- Generates a grounded response using Ollama.
- Records a reasoning trace.

---

# Installation

## Clone the repository

```bash
git clone <repository-url>

cd ReAct Research Copilot
```

---

## Create a virtual environment

```bash
python -m venv .venv
```

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

---

## Install dependencies

```bash
pip install -r requirements.txt
```

---

## Install Ollama

Install Ollama and pull the required model:

```bash
ollama pull llama3.2:3b
```

Ensure the Ollama server is running before executing the project.

---

# Running the Project

Ask a question using the command-line interface:

```bash
python react_copilot.py --question "What is Retrieval-Augmented Generation?"
```

Example output:

```
QUESTION
↓

THOUGHT
↓

OBSERVATION
↓

FINAL ANSWER
```

---

# Running the Evaluation

Execute the evaluation pipeline:

```bash
python -m src.evaluation.evaluate
```

This generates:

```
evaluation_results.json
```

containing the answers for a predefined set of evaluation questions.

---

# Example Question

```
What is Retrieval-Augmented Generation?
```

Example Answer

```
Retrieval-Augmented Generation (RAG) combines information retrieval
with text generation. A typical RAG pipeline consists of document
ingestion, chunking, embedding generation, indexing, retrieval,
and response synthesis.
```

---

# Technologies Used

- Python
- LangChain
- Ollama
- Sentence Transformers
- FAISS
- PyMuPDF
- NumPy
- tqdm

---

# Future Improvements

The current implementation can be extended in several ways:

- Multi-step ReAct reasoning
- Cross-encoder reranking
- Hybrid keyword + semantic search
- Metadata filtering
- Streaming LLM responses
- Conversation memory
- Multi-agent architecture
- Support for additional document formats
- Web search integration

---

# Learning Outcomes

This project demonstrates:

- Retrieval-Augmented Generation (RAG)
- ReAct reasoning workflow
- Semantic search
- Vector databases
- Embedding generation
- Local LLM integration
- Modular Python application development
- Evaluation of RAG systems

---

# Author

**Sulagna Maji**

Generative AI | Retrieval-Augmented Generation | LLM Applications | Python