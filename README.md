
# 🧠 Enterprise RAG Knowledge Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-green)
![Tests](https://img.shields.io/badge/Tests-16_Passed-brightgreen)
![LLM](https://img.shields.io/badge/LLM-GPT_OSS_120B-purple)

## Overview

An AI-powered document intelligence platform built using
Retrieval-Augmented Generation (RAG).

The application enables users to upload documents, perform
semantic search, and generate context-grounded answers
with source citations using large language models.

The project demonstrates practical implementation of
Generative AI, document processing, vector search,
LLM integration, and automated software testing.

## Key Features

- PDF, DOCX, and TXT document support
- Multiple document uploads
- Configurable text chunking and overlap
- Semantic embeddings using Sentence Transformers
- FAISS-based vector similarity search
- Groq-powered LLM integration
- Context-grounded answer generation
- Source citations and retrieved text visualization
- Cosine similarity scores
- Response latency monitoring
- Interactive Streamlit dashboard
- Session-based chat history
- Workspace management
- Automated unit testing

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Frontend | Streamlit |
| LLM | GPT-OSS-120B |
| LLM Provider | Groq |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| PDF Processing | PyPDF |
| DOCX Processing | python-docx |
| Numerical Computing | NumPy |
| Testing | Pytest |
| Version Control | Git and GitHub |

## System Architecture

```mermaid
flowchart TD
    A[User Uploads Documents] --> B[Document Loader]
    B --> C[Text Extraction]
    C --> D[Text Chunking]
    D --> E[Sentence Transformer]
    E --> F[FAISS Vector Index]

    G[User Question] --> H[Query Embedding]
    H --> I[Semantic Similarity Search]
    F --> I

    I --> J[Retrieved Context]
    J --> K[Prompt Construction]
    K --> L[Groq LLM]
    L --> M[Generated Answer]
    M --> N[Source Citations and Latency]
    N --> O[Streamlit Dashboard]
```

## Project Structure

```text
enterprise-rag-platform/
│
├── assets/
├── data/
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── rag_engine.py
│
├── tests/
│   ├── __init__.py
│   ├── test_document_loader.py
│   ├── test_text_splitter.py
│   └── test_vector_store.py
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the environment

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

A valid Groq API key and access to the configured model
are required.

Never commit your API key to GitHub.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Application Workflow

1. Upload PDF, DOCX, or TXT documents.
2. Configure chunk size and overlap.
3. Process the uploaded documents.
4. Generate semantic embeddings.
5. Build the FAISS vector index.
6. Submit a natural language question.
7. Retrieve relevant document chunks.
8. Generate a context-grounded response.
9. Inspect source citations and response latency.

## Application Screenshots

### Document Intelligence Dashboard

![Dashboard](assets/dashboard.png)

### RAG Question Answering

![Question Answering](assets/rag-response.png)

## Automated Testing

Run the test suite:

```bash
python -m pytest tests -v
```

### Verified Test Results

| Test Module | Passed | Failed |
|---|---:|---:|
| Document Loader | 5 | 0 |
| Text Splitter | 6 | 0 |
| FAISS Vector Store | 5 | 0 |
| Total | 16 | 0 |

- Test pass rate: 100%
- Observed test execution time: 1.45 seconds
- Testing environment: Windows, Python 3.11.9

## Observed Demonstration Results

| Metric | Observed Value |
|---|---|
| Embedding Dimensions | 384 |
| Example Response Latency | 1.74 seconds |
| Automated Tests Passed | 16/16 |
| Failed Unit Tests | 0 |

These results represent individual local executions,
not comprehensive production performance benchmarks.

## Use Cases

- Enterprise knowledge assistants
- Internal document search
- Academic research assistance
- Technical documentation analysis
- Employee knowledge management
- AI-powered customer support knowledge bases

## Current Limitations

- Vector indexes are stored in memory.
- Scanned PDFs require additional OCR support.
- DOCX extraction currently focuses on paragraph text.
- LLM generation requires an internet connection.
- Retrieved document excerpts are sent to the LLM provider.
- Authentication and role-based access are not implemented.
- Citation accuracy is not independently validated.
- Unit tests do not measure overall LLM answer accuracy.

## Future Enhancements

- Hybrid keyword and semantic search
- Document reranking
- Persistent vector storage
- RAG evaluation metrics
- Hallucination detection
- Authentication and role-based access
- Docker containerization
- CI/CD integration
- Cloud deployment

## Author

Jesinth Kaghan A.

B.Tech Computer Science and Engineering
Artificial Intelligence and Data Science

## Project Status

Functional MVP with verified component-level unit tests.
