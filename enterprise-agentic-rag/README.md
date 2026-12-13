# Enterprise Knowledge Assistant with Advanced RAG and Agentic AI
## Overview
Enterprise Knowledge Assistant is an AI-powered document intelligence platform that enables users to query organizational knowledge from multiple documents using Advanced Retrieval-Augmented Generation (RAG) and Agentic AI.

### Features

- Multi-document ingestion (PDF, DOCX, TXT)
- Hybrid Retrieval (Vector Search + BM25)
- LLM-based Re-ranking
- Hallucination Detection
- Conversation Memory
- Source Citations
- Agentic Workflow using LangGraph
- OpenAI and Google Gemini support
- Interactive Streamlit UI

## Project Structure

```text
  enterprise-agentic-rag/
  ├── .gitignore
  ├── README.md
  ├── requirements.txt
  ├── rag_experiment.ipynb
  ├── config/
  │   ├── config.json
  │   ├── config_google.json
  │   └── config_open_ai.json
  ├── data/
  │   ├── Employee_Benefits.docx
  │   ├── Employee_Handbook.pdf
  │   ├── IT_Security_Policy.pdf
  │   ├── Incident_Management_Procedure.pdf
  │   ├── Laptop_Request_Process.docx
  │   ├── Leave_Policy.pdf
  │   ├── Performance_Review_Process.pdf
  │   ├── Travel_Reimbursement_Policy.pdf
  │   ├── VPN_Access_Guide.docx
  │   └── Work_From_Home_Guidelines.pdf
  └── src/
      ├── app.py
      ├── chunking.py
      ├── document_loader.py
      ├── agents/
      │   ├── graph.py
      │   ├── nodes.py
      │   ├── router.py
      │   ├── state.py
      │   └── tools.py
      ├── memory/
      │   ├── __init__.py
      │   └── conversation_memory.py
      ├── pipeline/
      │   └── rag_pipeline.py
      ├── retrieval/
      │   ├── bm25_search.py
      │   ├── crossencoder_reranker.py
      │   ├── embedding.py
      │   ├── hallucination_guard.py
      │   ├── hybrid_retriever.py
      │   └── llm_based_reranker.py
      └── utils/
          └── citation.py
```

---

## Components

### Document Processing

- PDF Loader
- DOCX Loader
- TXT Loader
- Chunking
- Metadata Creation

### Embeddings

#### OpenAI

- text-embedding-3-small

#### Google

- models/embedding-001

### Vector Databases

- FAISS
- ChromaDB

### Retrieval

- BM25 Retriever
- Hybrid Retrieval
- Semantic Search

### Ranking

- LLM Reranker

### Safety

- Hallucination Guard
- Grounding Verification
- Confidence Scoring

### Agentic AI

- LangGraph Router
- Search Tool
- Summary Tool
- Compare Tool
- Multi-Hop Tool

---

## Installation

```bash
git clone https://github.com/ravigowt/Enterprise_Knowledge_Assistant_with_Advanced-RAG.git
cd enterprise-agentic-rag
```

### Create Environment\

install python version 3.14.2

```bash
python -m venv venv311
```

### Activate

Windows:

```bash
venv311\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file:

```env
OPENAI_API_KEY=your_openai_api_key
GOOGLE_API_KEY=your_google_api_key
```

---

## Run Application

```bash
python -m streamlit run src/app.py
```

Open:

```text
http://localhost:8501
```

---

## Streamlit Features

### Knowledge Base

- Upload multiple documents
- Process and index documents
- Build vector database

### Modes

#### Standard RAG

- Hybrid Retrieval
- Reranking
- Memory
- Hallucination Guard
- Citations

#### Agentic AI

- LangGraph Routing
- Tool Selection
- Multi-Hop Reasoning
- Summarization
- Comparison

### LLM Providers

#### OpenAI

change the model in the config\config_open_ai.json

#### Gemini

change the model in the config\config_google.json

---

## Example Queries

### Search

```text
What is the VPN policy?
```

### Summary

```text
Summarize the IT Security Policy.
```

### Comparison

```text
Compare annual leave and sick leave.
```

## Hallucination Prevention Strategy

1. Hybrid Retrieval
2. LLM Reranking
3. Context Validation
4. Hallucination Guard
5. Citation Verification

---

## Technologies

- LangChain
- LangGraph
- Streamlit
- OpenAI
- Google Gemini
- FAISS
- ChromaDB
- BM25
- Scikit-Learn
- Sentence Transformers

---

## Current Capabilities

- ✅ Multi-document ingestion
- ✅ Hybrid Retrieval
- ✅ LLM Reranking
- ✅ Hallucination Detection
- ✅ Conversation Memory
- ✅ Source Citations
- ✅ OpenAI Support
- ✅ Gemini Support
- ✅ Streamlit Interface

---

## Author

**Gowtham Ravichandran**
Enterprise Knowledge Assistant with Advanced RAG.
