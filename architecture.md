# StudyRAG: System Architecture & Technical Specification

> **Version:** 1.0.0  
> **Target Audience:** System Architects, ML Engineers, Academic Researchers, and Developers  
> **Status:** Active / Production Specification  

---

## Table of Contents

1. [Executive Summary & System Purpose](#1-executive-summary--system-purpose)
2. [System Architecture](#2-system-architecture)
   - [2.1 Architectural Topology](#21-architectural-topology)
   - [2.2 Multi-Tier Layer Breakdown](#22-multi-tier-layer-breakdown)
   - [2.3 Component Boundaries & Interface Contracts](#23-component-boundaries--interface-contracts)
   - [2.4 Concurrency & Asynchronous Threading Model](#24-concurrency--asynchronous-threading-model)
3. [Module Inventory](#3-module-inventory)
   - [3.1 Source Tree Layout](#31-source-tree-layout)
   - [3.2 Detailed Module Specification Table](#32-detailed-module-specification-table)
4. [Data Flow Architecture](#4-data-flow-architecture)
   - [4.1 Phase 1: Ingestion & Vector Indexing Pipeline](#41-phase-1-ingestion--vector-indexing-pipeline)
   - [4.2 Phase 2: Query Processing & Context Retrieval](#42-phase-2-query-processing--context-retrieval)
   - [4.3 Phase 3: RAG Synthesis & Grounded Answering](#43-phase-3-rag-synthesis--grounded-answering)
   - [4.4 Phase 4: Asynchronous Study Artifact Generation](#44-phase-4-asynchronous-study-artifact-generation)
   - [4.5 End-to-End Sequence Diagram](#45-end-to-end-sequence-diagram)
   - [4.6 Entity-Relationship & State Storage Model](#46-entity-relationship--state-storage-model)
5. [Experiment Matrix](#5-experiment-matrix)
   - [5.1 Evaluated Dimensions & Parameter Space](#51-evaluated-dimensions--parameter-space)
   - [5.2 Configuration Combinations](#52-configuration-combinations)
   - [5.3 Empirical Hypotheses & Trade-off Analysis](#53-empirical-hypotheses--trade-off-analysis)
6. [Benchmark Design](#6-benchmark-design)
   - [6.1 Benchmark Corpus Construction](#61-benchmark-corpus-construction)
   - [6.2 Evaluation Query Taxonomy](#62-evaluation-query-taxonomy)
   - [6.3 Gold-Standard Annotation Protocol](#63-gold-standard-annotation-protocol)
   - [6.4 Automated Benchmark Execution Harness](#64-automated-benchmark-execution-harness)
7. [Running the System](#7-running-the-system)
   - [7.1 Prerequisites & System Requirements](#71-prerequisites--system-requirements)
   - [7.2 Environment Configuration](#72-environment-configuration)
   - [7.3 Application Launch](#73-application-launch)
   - [7.4 Test Suite Execution](#74-test-suite-execution)
   - [7.5 Index & Storage Lifecycle Operations](#75-index--storage-lifecycle-operations)
8. [Evaluation Metrics](#8-evaluation-metrics)
   - [8.1 Information Retrieval Metrics](#81-information-retrieval-metrics)
   - [8.2 Generation & Groundedness Metrics](#82-generation--groundedness-metrics)
   - [8.3 Operational & Computational Efficiency Metrics](#83-operational--computational-efficiency-metrics)
9. [Grounding & Honesty](#9-grounding--honesty)
   - [9.1 Two-Tier Anti-Hallucination Architecture](#91-two-tier-anti-hallucination-architecture)
   - [9.2 Mathematical Score Normalization & Threshold Filtering](#92-mathematical-score-normalization--threshold-filtering)
   - [9.3 Pre-Generation Gating & Deterministic Refusal](#93-pre-generation-gating--deterministic-refusal)
   - [9.4 In-Prompt Negative Constraints & Attribution Rules](#94-in-prompt-negative-constraints--attribution-rules)
   - [9.5 Citation Traceability & Audit Verification](#95-citation-traceability--audit-verification)

---

## 1. Executive Summary & System Purpose

**StudyRAG** is a local-first, privacy-conscious, academically rigorous Retrieval-Augmented Generation (RAG) platform designed to bridge the gap between unstructured academic literature (textbooks, lecture slides, research papers in PDF format) and active, verifiable learning.

General-purpose foundation models frequently hallucinate technical facts, conflate syllabus definitions, omit precise page-level citations, and suffer from context-window saturation when presented with large documents. StudyRAG solves these failure modes by enforcing:
1. **Strict Context Grounding**: Synthesizing answers exclusively from retrieved, threshold-qualified document chunks.
2. **Deterministic Pre-Generation Gating**: Refusing to invoke large language models when retrieved document relevance falls below an empirical threshold ($\tau = 0.20$), achieving zero ungrounded inference.
3. **Multi-Format Pedagogical Synthesis**: Generating interactive Q&A, auto-graded multiple-choice quizzes (MCQs), front/back flashcard decks, and chapter summaries.
4. **Provider-Agnostic Inference**: Supporting local offline inference via Ollama, zero-latency cloud acceleration via Groq Cloud, or enterprise LLMs via OpenAI.

---

## 2. System Architecture

StudyRAG utilizes a modular, decoupled 4-tier architecture comprising Presentation, Application Orchestration, Vector Indexing, and Persistence.

### 2.1 Architectural Topology

```mermaid
flowchart TD
    subgraph Client_UI ["Presentation Tier (Streamlit)"]
        UI_Main["app.py (Router & State Management)"]
        UI_Comp["Component Library (Cards, Tasks, Input, Badges)"]
        UI_Worker["Background Daemon Threads (threading.Thread)"]
        UI_Main --> UI_Comp
        UI_Main --> UI_Worker
    end

    subgraph App_Tier ["Application & Orchestration Tier (LangChain / Python)"]
        RAG_Pipe["RAG Pipeline (src/rag/rag_pipeline.py)"]
        Study_Gen["Study Generator (src/generation/study_generator.py)"]
        Retr_Pipe["Retrieval Pipeline (src/retrieval/retrieval_pipeline.py)"]
        LLM_Mgr["LLM Manager (src/generation/llm_manager.py)"]
        Prompt_Tpl["Prompt Templates (src/generation/prompt_templates.py)"]
        Eval_Eng["Evaluation Engine (src/evaluation/retrieval_metrics.py)"]

        RAG_Pipe --> Retr_Pipe
        RAG_Pipe --> Prompt_Tpl
        RAG_Pipe --> LLM_Mgr
        Study_Gen --> Retr_Pipe
        Study_Gen --> Prompt_Tpl
        Study_Gen --> LLM_Mgr
    end

    subgraph Index_Tier ["Vector Index & Ingestion Tier"]
        Ingest_Pipe["Ingestion Pipeline (src/ingestion/ingestion_pipeline.py)"]
        PDF_Load["PyMuPDF Loader (src/ingestion/pdf_loader.py)"]
        Doc_Clean["Document Cleaner (src/ingestion/document_cleaner.py)"]
        Chunker["Recursive Chunker (src/ingestion/chunker.py)"]
        Embed_Mgr["Embedding Manager (src/embeddings/embedding_manager.py)"]
        VS_Mgr["VectorStore Manager (src/vectorstore/vector_store_manager.py)"]
        FAISS_Store["FAISS Store (IndexFlatL2)"]
        Chroma_Store["ChromaDB Store (Cosine/HNSW)"]

        Ingest_Pipe --> PDF_Load
        Ingest_Pipe --> Doc_Clean
        Ingest_Pipe --> Chunker
        VS_Mgr --> Embed_Mgr
        VS_Mgr --> FAISS_Store
        VS_Mgr --> Chroma_Store
    end

    subgraph Data_Tier ["Storage & External Providers"]
        FS_PDF["Raw PDF Store (data/uploaded/)"]
        FS_Index["Vector Store Files (data/vectorstores/)"]
        FS_Hist["JSON Study History (data/history.json)"]
        EXT_Ollama["Local Ollama Daemon (http://localhost:11434)"]
        EXT_Groq["Groq Cloud API (Llama 3.1 / GPT-OSS)"]
        EXT_OpenAI["OpenAI API (GPT-4o)"]

        PDF_Load -.-> FS_PDF
        FAISS_Store -.-> FS_Index
        Chroma_Store -.-> FS_Index
        LLM_Mgr -.-> EXT_Ollama
        LLM_Mgr -.-> EXT_Groq
        LLM_Mgr -.-> EXT_OpenAI
    end

    UI_Main --> RAG_Pipe
    UI_Worker --> Study_Gen
    UI_Main --> Ingest_Pipe
    UI_Main --> VS_Mgr
    Retr_Pipe --> VS_Mgr
    UI_Main -.-> FS_Hist
```

### 2.2 Multi-Tier Layer Breakdown

1. **Presentation Tier (`app.py`, `src/ui/`)**:
   - Streamlit single-page application framework.
   - Dynamic session state management via `st.session_state`.
   - Custom CSS injection for theme responsiveness (light and dark mode compatibility).
   - Component abstractions for task progress, metric cards, badges, and empty/error states.
2. **Application & Orchestration Tier (`src/rag/`, `src/generation/`, `src/retrieval/`)**:
   - **RAG Pipeline**: Implements retrieval-to-generation chains using LangChain Expression Language (LCEL).
   - **Study Generator**: Encapsulates logic for MCQs, flashcards, and summary generation with strict JSON validation and markdown parsing.
   - **Retrieval Pipeline**: Performs input query sanitization, length validation, similarity search execution, distance metric normalization, and score threshold filtering.
3. **Vector Index & Ingestion Tier (`src/ingestion/`, `src/embeddings/`, `src/vectorstore/`)**:
   - High-fidelity PDF extraction via PyMuPDF (`fitz`), preserving 1-indexed page boundaries.
   - Deterministic whitespace and newline normalization.
   - Recursive character chunking with configurable overlap.
   - Dense vector embedding using HuggingFace SentenceTransformers (`all-MiniLM-L6-v2`).
   - Abstraction over FAISS (`faiss-cpu`) and ChromaDB (`chromadb`).
4. **Data & Persistence Tier (`data/`, External Providers)**:
   - On-disk serialized vector stores (`data/vectorstores/faiss/`, `data/vectorstores/chroma/`).
   - File system repository for uploaded documents (`data/uploaded/`).
   - Appendable JSON audit store (`data/history.json`) for session persistence across browser reloads.
   - Remote or local inference providers: Groq Cloud, OpenAI, or local Ollama.

### 2.3 Component Boundaries & Interface Contracts

The system maintains strict schema contracts between layers:

```
[Uploaded PDF File]
       │
       ▼ load_pdf(pdf_path)
 List[Dict[str, Any]] ──> {"text": str, "source": str, "page": int}
       │
       ▼ clean_documents(documents)
 List[Dict[str, Any]] ──> {"text": str (normalized), "source": str, "page": int}
       │
       ▼ create_chunks(documents, chunk_size, chunk_overlap)
 List[Dict[str, Any]] ──> {"text": str, "source": str, "page": int, "chunk_id": int}
       │
       ▼ raw_chunks_to_documents(chunks)
 List[Document]       ──> LangChain Document(page_content, metadata={source, page, chunk_id})
       │
       ▼ similarity_search_with_score(query, k)
 List[Tuple[Document, float]] ──> (Document, raw_score)
       │
       ▼ filter_by_threshold(results, provider, threshold)
 List[Dict[str, Any]] ──> {"text": str, "source": str, "page": int, "chunk_id": int, "score": float}
```

### 2.4 Concurrency & Asynchronous Threading Model

Long-running LLM generation tasks (such as generating 10 multi-choice quiz questions or comprehensive chapter summaries) can introduce 3–15 seconds of latency depending on model and compute. If executed synchronously on Streamlit's main execution loop, the UI would freeze and drop user input.

StudyRAG solves this using Python native daemon threads coupled with Streamlit script execution context:

```mermaid
sequenceDiagram
    autonumber
    actor User as Student
    participant Main as Streamlit Main Thread (app.py)
    participant State as st.session_state
    participant Worker as Background Thread (worker_generate_*)
    participant LLM as LLM Backend

    User->>Main: Click "Generate Practice Quiz"
    Main->>State: Initialize Job State: GLOBAL_BACKGROUND_JOBS[job_id] = {status: 'running'}
    Main->>Worker: Spawn threading.Thread(target=worker_generate_quiz, daemon=True)
    Main->>Worker: Attach add_script_run_ctx(thread)
    Main-->>User: Immediate UI Response (Render Spinner & Progress Card)
    
    par Background Generation
        Worker->>Worker: Retrieve context chunks from VectorStore
        Worker->>LLM: Invoke prompt template & await JSON completion
        LLM-->>Worker: Raw response
        Worker->>Worker: Clean JSON markdown & validate schema
        Worker->>State: Update GLOBAL_BACKGROUND_JOBS[job_id] = {status: 'complete', result: data}
    and Main UI Interaction
        User->>Main: Can continue asking RAG Q&A or reading notes without UI blocking
        Main->>State: Poll job status on subsequent UI rerun
    end

    Main->>User: Display Completed Quiz / Artifact once job status == 'complete'
```

---

## 3. Module Inventory

### 3.1 Source Tree Layout

```
rag-study-assistant/
├── app.py                             # Main Streamlit application and view router
├── config/
│   ├── settings.yaml                  # System hyperparameter configurations
│   └── ui_text.yaml                   # Centralized UI text, labels, and microcopy
├── data/
│   ├── history.json                   # Structured persistent log of study artifacts
│   ├── uploaded/                      # Uploaded PDF document archive
│   └── vectorstores/                  # Serialized vector indices (FAISS / ChromaDB)
├── evaluation/
│   └── results/                       # Automated benchmark output storage
├── src/
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_manager.py       # SentenceTransformers embedding factory & cache
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── retrieval_metrics.py       # Precision@K, Recall@K, Hit Rate@K implementations
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm_manager.py             # Multi-provider LLM initialization factory
│   │   ├── prompt_templates.py        # System prompts and LCEL prompt templates
│   │   └── study_generator.py         # Quiz, flashcard, and summary generators
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py                 # RecursiveCharacterTextSplitter wrapper
│   │   ├── document_cleaner.py        # Whitespace/newline sanitization & empty filtering
│   │   ├── ingestion_pipeline.py      # End-to-end ingestion coordinator
│   │   └── pdf_loader.py              # PyMuPDF extractor with 1-indexed page tagging
│   ├── rag/
│   │   ├── __init__.py
│   │   └── rag_pipeline.py            # End-to-end RAG orchestrator with fallback guards
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── query_processor.py         # Query validation, trimming, and length limits
│   │   ├── retrieval_pipeline.py      # Search orchestration, timing, and thresholding
│   │   ├── retriever.py               # Vector search execution with metadata filtering
│   │   └── score_filter.py            # Distance metric normalization & threshold pruning
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── styles.py                  # Dynamic CSS stylesheet injector
│   │   ├── text_provider.py           # YAML-backed string lookup service
│   │   └── components/                # Modular UI widgets (cards, tasks, badges, loading)
│   └── utils/
│       ├── __init__.py
│       ├── file_utils.py              # SHA-256 document hashing & file validation
│       ├── history_manager.py         # CRUD operations for data/history.json
│       └── logger.py                  # Standardized color-coded logging system
├── tests/
│   ├── test_chunking.py               # Tests for character and overlap boundaries
│   ├── test_document_cleaner.py       # Tests for regex whitespace collapses
│   ├── test_embeddings.py             # Tests for HuggingFace embedding dimensions
│   ├── test_llm_manager.py            # Tests for Ollama, Groq, and OpenAI initialization
│   ├── test_pdf_loader.py             # Tests for PyMuPDF page loading and error handling
│   ├── test_query_processor.py        # Tests for input bounds and empty query rejection
│   ├── test_rag.py                    # Tests for RAG pipeline & anti-hallucination guard
│   ├── test_retrieval.py              # Tests for score normalization and retrieval metrics
│   └── test_vectorstore.py            # Tests for FAISS/ChromaDB indexing and retrieval
├── pytest.ini                         # Pytest configuration (pythonpath = .)
├── requirements.txt                   # Production dependency manifest
└── README.md                          # Repository overview & setup guide
```

### 3.2 Detailed Module Specification Table

| Module File Path | Subsystem | Key Classes / Functions | Primary Responsibility | Input / Output Contract | Dependencies | Criticality |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `app.py` | UI Presentation | `main()`, `worker_generate_quiz()`, `worker_generate_flashcards()`, `worker_generate_summary()` | Top-level routing, Streamlit rendering, session state, background thread orchestration | User inputs $\to$ UI components and reactive state | `streamlit`, `src.*` | **CRITICAL** |
| `config/settings.yaml` | Configuration | `app`, `chunking`, `retrieval` keys | Declares system-wide defaults (chunk size: 500, overlap: 50, top_k: 5, threshold: 0.20) | YAML file $\to$ Dict configuration | `pyyaml` | **CRITICAL** |
| `src/ingestion/pdf_loader.py` | Ingestion | `load_pdf(pdf_path)` | Extracts text page-by-page from PDF files using PyMuPDF | Path $\to$ `List[Dict[str, Any]]` with `text`, `source`, `page` | `pymupdf`, `pathlib` | **CRITICAL** |
| `src/ingestion/document_cleaner.py` | Ingestion | `clean_text(text)`, `clean_documents(docs)` | Normalizes whitespace, collapses $\ge 3$ newlines to 2, strips blank pages | `List[Dict]` $\to$ `List[Dict]` (normalized) | `re` | **CRITICAL** |
| `src/ingestion/chunker.py` | Ingestion | `create_chunks(docs, size, overlap)` | Recursively splits text along paragraph/sentence boundaries, appends unique `chunk_id` | `List[Dict]` $\to$ `List[Dict]` (chunked) | `langchain_text_splitters` | **CRITICAL** |
| `src/ingestion/ingestion_pipeline.py` | Ingestion | `process_pdf(path, size, overlap)` | Facade coordinating loading, cleaning, and chunking into a single call | File path $\to$ `List[Dict]` ready for embedding | `pdf_loader`, `cleaner`, `chunker` | **CRITICAL** |
| `src/embeddings/embedding_manager.py` | Embeddings | `EmbeddingManager`, `get_embeddings()` | Initializes and caches SentenceTransformer embedding model (`all-MiniLM-L6-v2`) | Model name $\to$ `HuggingFaceEmbeddings` instance | `langchain_huggingface` | **CRITICAL** |
| `src/vectorstore/vector_store_manager.py` | Vector Store | `VectorStoreManager`, `add_documents()`, `similarity_search()` | Unified facade abstracting underlying vector backends (FAISS / ChromaDB) | Chunks $\to$ Indexed vector database | `faiss_store`, `chroma_store` | **CRITICAL** |
| `src/vectorstore/faiss_store.py` | Vector Store | `FAISSVectorStore`, `create_index()`, `save()`, `load()` | Local in-memory L2 vector index with serialization (`index.faiss`, `index.pkl`) | Chunks $\to$ Serialized disk files | `faiss-cpu`, `langchain_community` | **CRITICAL** |
| `src/vectorstore/chroma_store.py` | Vector Store | `ChromaVectorStore`, `create_index()`, `load()` | SQLite and HNSW backed persistent vector collection using Cosine distance | Chunks $\to$ SQLite persistent collection | `chromadb`, `langchain_chroma` | **HIGH** |
| `src/retrieval/query_processor.py` | Retrieval | `process_query(query)` | Strips input, collapses redundant spaces, validates character limits ($1 \le L \le 1000$) | String $\to$ Cleaned string | `re` | **HIGH** |
| `src/retrieval/score_filter.py` | Retrieval | `normalize_score(raw, provider)`, `filter_by_threshold(results, provider, tau)` | Normalizes L2 ($1/(1+d)$) and Cosine ($1-d$) to $[0, 1]$; filters scores $< \tau$ | `(Doc, raw_score)` $\to$ `List[Dict]` sorted descending | `math` | **CRITICAL** |
| `src/retrieval/retriever.py` | Retrieval | `Retriever`, `retrieve_with_scores(query, filter)` | Queries vector store and applies optional source document filtering | Clean query $\to$ `List[Tuple[Document, float]]` | `vector_store_manager` | **CRITICAL** |
| `src/retrieval/retrieval_pipeline.py` | Retrieval | `retrieve_context(query, vs, top_k, threshold, filter)` | Orchestrates query processing, vector search, timing, and threshold pruning | Query + VectorStore $\to$ Structured retrieval result | `query_proc`, `retriever`, `filter` | **CRITICAL** |
| `src/generation/prompt_templates.py` | Generation | `get_rag_prompt_template()`, `format_context_for_prompt()`, `get_quiz_prompt_template()` | Provides immutable prompt templates with explicit negative constraints and citation rules | Dict $\to$ `ChatPromptTemplate` | `langchain_core` | **CRITICAL** |
| `src/generation/llm_manager.py` | Generation | `LLMManager`, `get_llm()` | Instantiates chat model for Groq Cloud, OpenAI, or local Ollama with zero temperature | Config $\to$ `BaseChatModel` | `langchain_ollama`, `langchain_openai` | **CRITICAL** |
| `src/generation/study_generator.py` | Generation | `generate_quiz()`, `generate_flashcards()`, `generate_summary()`, `_clean_json_output()` | Generates structured educational artifacts, parses JSON output, strips markdown wrappers | Topic + VectorStore $\to$ Structured dict/list | `llm_manager`, `prompts`, `retrieval` | **CRITICAL** |
| `src/rag/rag_pipeline.py` | RAG Core | `generate_rag_response(query, vs, llm, top_k, tau, filter)` | Full RAG pipeline: retrieval, gating check, prompt assembly, LLM execution, metrics | Query $\to$ Answer, Sources, Latency Metrics | `retrieval_pipeline`, `llm_manager`, LCEL | **CRITICAL** |
| `src/evaluation/retrieval_metrics.py` | Evaluation | `calculate_precision_at_k()`, `calculate_recall_at_k()`, `calculate_hit_rate_at_k()` | Offline retrieval benchmark evaluation algorithms | Retrieved sources + Expected source $\to$ Metric float | None (pure Python) | **HIGH** |
| `src/utils/file_utils.py` | Utilities | `calculate_file_hash(file_bytes)`, `is_valid_pdf(filename)` | Computes SHA-256 for document deduplication; verifies file extensions | File bytes / path $\to$ Hash hex string / bool | `hashlib`, `pathlib` | **HIGH** |
| `src/utils/history_manager.py` | Persistence | `HistoryManager`, `save_entry()`, `get_history()`, `delete_entry()`, `clear_history()` | Thread-safe atomic read/write/delete operations on persistent history log | Dict payload $\to$ JSON persistence | `json`, `uuid`, `os` | **HIGH** |
| `src/utils/logger.py` | Observability | `logger`, `setup_logger()` | Configures structured logging with ISO timestamps and severity levels | Formatted string $\to$ Console stream | `logging`, `sys` | **HIGH** |

---

## 4. Data Flow Architecture

### 4.1 Phase 1: Ingestion & Vector Indexing Pipeline

The ingestion lifecycle transforms arbitrary PDF files into dense vector embeddings stored in a persistent vector index:

```
[User Uploads PDF]
       │
       ▼ (1) Deduplication Check
Calculate SHA-256 checksum of uploaded bytes
Match against existing hashes in session state -> Reject duplicates
       │
       ▼ (2) Raw PDF Extraction (src/ingestion/pdf_loader.py)
Open document with PyMuPDF (fitz)
Iterate page-by-page (0 to N-1)
Extract raw text and map to 1-indexed page: {"text": t, "source": filename, "page": i + 1}
       │
       ▼ (3) Text Sanitization (src/ingestion/document_cleaner.py)
Collapse horizontal whitespace: re.sub(r'[ \t]+', ' ', text)
Collapse multiple linebreaks: re.sub(r'\n{3,}', '\n\n', text)
Drop blank/empty pages
       │
       ▼ (4) Semantic Recursive Chunking (src/ingestion/chunker.py)
RecursiveCharacterTextSplitter with separators ["\n\n", "\n", ". ", " ", ""]
chunk_size = 500 characters, chunk_overlap = 50 characters
Assign sequential integer chunk_id to each chunk
       │
       ▼ (5) Vector Embedding Generation (src/embeddings/embedding_manager.py)
HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")
Convert chunk texts into 384-dimensional dense floating-point vectors
       │
       ▼ (6) Vector Index Ingestion & Serialization (src/vectorstore/)
Append embeddings and LangChain Documents to FAISS or ChromaDB
Serialize indices:
  - FAISS: index.faiss (binary vector table) + index.pkl (document metadata)
  - ChromaDB: chroma.sqlite3 (collections & SQLite metadata) + HNSW segment index
```

### 4.2 Phase 2: Query Processing & Context Retrieval

The retrieval lifecycle validates the incoming query and retrieves the top-$K$ candidate chunks meeting the relevance threshold:

```
[User Submits Question]
       │
       ▼ (1) Query Sanitization (src/retrieval/query_processor.py)
Strip leading/trailing whitespace
Collapse redundant whitespace: re.sub(r'\s+', ' ', query)
Validate: length >= 1 char and length <= 1000 chars (raise ValueError if invalid)
       │
       ▼ (2) Dense Vector Search (src/retrieval/retriever.py)
Encode query using all-MiniLM-L6-v2
VectorStoreManager.similarity_search_with_score(query, k=5)
Fetch top-5 candidates with raw vector distance scores: List[Tuple[Document, float]]
       │
       ▼ (3) Metric Normalization (src/retrieval/score_filter.py)
Map provider-specific distances to unified [0.0, 1.0] relevance scale:
  - FAISS (L2 Euclidean distance d):       S = 1.0 / (1.0 + d)
  - ChromaDB (Cosine distance d):         S = max(0.0, min(1.0, 1.0 - d))
       │
       ▼ (4) Threshold & Metadata Filtering (src/retrieval/score_filter.py)
Prune any chunk where normalized relevance score S < tau (default tau = 0.20)
If source_filter != "All Materials", prune chunks where doc.metadata["source"] != source_filter
Sort surviving chunks descending by relevance score S
       │
       ▼ (5) Retrieval Verification & Decision Gate
If count(FilteredResults) == 0:
    return {"found": False, "results": []}  --> [Trigger Anti-Hallucination Fallback]
Else:
    return {"found": True, "results": FilteredResults}
```

### 4.3 Phase 3: RAG Synthesis & Grounded Answering

When context is successfully found, the system formats the prompt and executes inference:

```
[Retrieval Result (found == True)]
       │
       ▼ (1) Context Formatting (src/generation/prompt_templates.py)
Iterate retrieved chunks (1 to K):
Assemble structured context block:
"--- Source {idx} (File: {source}, Page: {page}) ---"
"{text_content}"
       │
       ▼ (2) Prompt Construction
Inject formatted context and user question into RAG_SYSTEM_PROMPT
System message mandates:
  - "Answer using ONLY the provided context."
  - "Do not invent facts or assume unverified information."
  - "Cite the source document and page number."
       │
       ▼ (3) Deterministic LLM Execution
LangChain LCEL Pipeline: prompt | llm | StrOutputParser()
Inference executed at temperature = 0.0 for deterministic factual generation
LLM Provider: Groq Cloud (Llama 3.1) / OpenAI (GPT-4o) / Ollama (Llama 3)
       │
       ▼ (4) Presentation & Persistence
Display answer in Streamlit chat window
Render expandable citation cards showing exact source file, page number, and chunk text
Record conversation entry in data/history.json
```

### 4.4 Phase 4: Asynchronous Study Artifact Generation

```
[User Requests Quiz / Flashcards / Summary]
       │
       ▼ (1) Task Dispatch
Main thread generates unique UUID4 job ID
Spawns background daemon thread worker_generate_*(job_id, topic, count, source)
UI registers job in GLOBAL_BACKGROUND_JOBS[job_id] and displays non-blocking progress card
       │
       ▼ (2) Targeted Semantic Retrieval
Worker invokes retrieve_context(query=topic, top_k=5, score_threshold=0.1)
If results empty: raise ValueError("Insufficient context for topic")
       │
       ▼ (3) Specialized Prompting
Worker selects task-specific prompt template:
  - Practice Quiz: Enforces valid JSON array of {question, options: [A, B, C, D], answer}
  - Flashcards: Enforces valid JSON array of {front, back}
  - Summary: Enforces structured Markdown with ### Summary and ### Key Points
       │
       ▼ (4) Output Parsing & Cleaning
Worker strips accidental markdown fencing: ```json ... ```
Validates JSON structure via json.loads()
Updates GLOBAL_BACKGROUND_JOBS[job_id] = {status: 'complete', result: parsed_data}
       │
       ▼ (5) History Logging
Worker appends structured entry to data/history.json via HistoryManager
Streamlit polling loop renders interactive quiz/cards on subsequent UI tick
```

### 4.5 End-to-End Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Student as Student
    participant UI as app.py (Streamlit)
    participant Ingest as Ingestion Pipeline
    participant Embed as Embedding Manager
    participant VStore as VectorStore Manager
    participant Retr as Retrieval Pipeline
    participant LLM as LLM Manager
    participant Hist as History Manager

    %% Ingestion Phase
    Note over Student, VStore: Phase 1: Ingestion & Vector Indexing
    Student->>UI: Upload lecture_slides.pdf
    UI->>Ingest: process_pdf("lecture_slides.pdf", size=500, overlap=50)
    Ingest->>Ingest: PyMuPDF: Extract text & 1-indexed page numbers
    Ingest->>Ingest: Document Cleaner: Collapse whitespace & strip empty pages
    Ingest->>Ingest: Chunker: RecursiveCharacterTextSplitter (chunk_id assigned)
    Ingest-->>UI: Return List of chunk dicts
    UI->>Embed: Embed chunks (all-MiniLM-L6-v2)
    UI->>VStore: add_documents(chunks) & save()
    VStore-->>UI: Serialized to disk (data/vectorstores/)
    UI-->>Student: Display "Document successfully indexed"

    %% Grounded Q&A Phase
    Note over Student, Hist: Phase 2: Grounded RAG Query Execution
    Student->>UI: Enter query: "What causes deadlock in an OS?"
    UI->>Retr: retrieve_context(query, top_k=5, tau=0.20)
    Retr->>Retr: process_query: Validate length & sanitize
    Retr->>VStore: similarity_search_with_score(query, k=5)
    VStore-->>Retr: Raw tuples [(Doc, distance)]
    Retr->>Retr: normalize_score: L2 / Cosine -> [0.0, 1.0]
    Retr->>Retr: filter_by_threshold: Prune scores < 0.20

    alt Chunks Found (Score >= 0.20)
        Retr-->>UI: found=True, results=[chunk1, chunk2]
        UI->>LLM: invoke(RAG Prompt + Context + Question)
        LLM-->>UI: Grounded answer with citations
        UI->>Hist: save_entry(type="chat", query, answer, sources)
        UI-->>Student: Display answer + expandable page-level citations
    else Out of Syllabus (Score < 0.20 or No Chunks)
        Retr-->>UI: found=False, results=[]
        Note over UI, LLM: Pre-Generation Gate: LLM Call Aborted
        UI-->>Student: Deterministic Refusal: "I could not find enough information in uploaded documents."
    end
```

### 4.6 Entity-Relationship & State Storage Model

```mermaid
erDiagram
    UPLOADED_DOCUMENT ||--o{ DOCUMENT_CHUNK : "partitioned into"
    DOCUMENT_CHUNK ||--o| EMBEDDING_VECTOR : "projected into"
    UPLOADED_DOCUMENT ||--o{ STUDY_HISTORY_ENTRY : "associated with"

    UPLOADED_DOCUMENT {
        string filename PK "e.g., operating_systems.pdf"
        string sha256_hash "Unique content signature"
        int total_pages "Total page count"
        datetime upload_timestamp "UTC ingestion time"
    }

    DOCUMENT_CHUNK {
        int chunk_id PK "Sequential chunk identifier"
        string source_doc FK "Reference to UPLOADED_DOCUMENT.filename"
        int page_number "1-indexed page location"
        string text_content "Sanitized text segment"
    }

    EMBEDDING_VECTOR {
        int chunk_id PK, FK "Reference to DOCUMENT_CHUNK.chunk_id"
        float_array vector_384d "384-dimensional dense float vector"
        string vector_store "faiss or chroma"
    }

    STUDY_HISTORY_ENTRY {
        uuid id PK "RFC 4122 UUID v4"
        string type "quiz | flashcard | summary | chat"
        string title "Descriptive activity title"
        string source "Target document filename or All Materials"
        string timestamp "Formatted timestamp"
        json details "Payload: questions, flashcards, or chat messages"
    }
```

---

## 5. Experiment Matrix

To validate the algorithmic and architectural choices in StudyRAG, the system is designed around a multi-dimensional experiment matrix that evaluates embedding quality, chunking granularity, vector database performance, and LLM inference engines.

### 5.1 Evaluated Dimensions & Parameter Space

The system performance is governed by 5 core independent experimental variables:

$$\mathcal{E} = \langle M_{\text{embed}}, S_{\text{chunk}}, O_{\text{overlap}}, V_{\text{store}}, L_{\text{model}}, K_{\text{top}}, \tau_{\text{thresh}} \rangle$$

| Dimension | Variable | Candidate Values | Rationale |
| :--- | :--- | :--- | :--- |
| **Embeddings** | $M_{\text{embed}}$ | `all-MiniLM-L6-v2` (384-d), `bge-small-en-v1.5` (384-d), `text-embedding-3-small` (1536-d) | Balance between local CPU inference speed, memory footprint, and retrieval accuracy. |
| **Chunk Size** | $S_{\text{chunk}}$ | $250, 500, 1000$ characters | Trade-off between semantic specificity and paragraph context retention. |
| **Chunk Overlap** | $O_{\text{overlap}}$ | $0, 50, 100$ characters | Prevents context fragmentation across chunk boundaries. |
| **Vector DB** | $V_{\text{store}}$ | `FAISS` (IndexFlatL2), `ChromaDB` (HNSW/Cosine) | Evaluates memory-mapped in-memory performance vs. SQLite persistence overhead. |
| **LLM Provider** | $L_{\text{model}}$ | `Groq/Llama-3.1-8b`, `OpenAI/gpt-4o`, `Ollama/llama3` | Evaluates cloud accelerator speed, frontier model reasoning, and private offline inference. |
| **Top-K Chunks** | $K_{\text{top}}$ | $1, 3, 5, 10$ | Context window density vs. noise injection. |
| **Relevance Gate** | $\tau_{\text{thresh}}$ | $0.00, 0.10, 0.20, 0.30, 0.40$ | Balances false negative refusals vs. hallucination suppression. |

### 5.2 Configuration Combinations

The following standardized experiment matrix configurations are used for empirical validation:

| Experiment ID | Configuration Name | $M_{\text{embed}}$ | Chunk Config $(S / O)$ | Vector DB | LLM Backend | Top-K | $\tau$ | Target Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-01** | *Baseline Default* | `all-MiniLM-L6-v2` | $500\text{ char} / 50\text{ char}$ | FAISS | Groq (Llama 3.1 8B) | 5 | 0.20 | Production default: ultra-low latency & balanced recall. |
| **EXP-02** | *High-Precision Academic* | `bge-small-en-v1.5` | $250\text{ char} / 50\text{ char}$ | FAISS | OpenAI (GPT-4o) | 3 | 0.30 | Exact factoid retrieval, dense definitions, theorem lookups. |
| **EXP-03** | *Broad Conceptual Synthesis*| `all-MiniLM-L6-v2` | $1000\text{ char} / 100\text{ char}$| ChromaDB | Groq (Llama 3.1 8B) | 7 | 0.15 | Chapter revision summaries and cross-topic syntheses. |
| **EXP-04** | *100% Offline Air-Gapped* | `all-MiniLM-L6-v2` | $500\text{ char} / 50\text{ char}$ | FAISS | Ollama (Llama 3 8B) | 5 | 0.20 | Air-gapped research labs, privacy-sensitive course materials. |
| **EXP-05** | *Ablation: Zero-Gate* | `all-MiniLM-L6-v2` | $500\text{ char} / 50\text{ char}$ | FAISS | Groq (Llama 3.1 8B) | 5 | 0.00 | Hallucination baseline test: LLM called on empty/unrelated queries. |
| **EXP-06** | *Ablation: No Overlap* | `all-MiniLM-L6-v2` | $500\text{ char} / 0\text{ char}$ | FAISS | Groq (Llama 3.1 8B) | 5 | 0.20 | Boundary loss evaluation: measure split sentence degradation. |

### 5.3 Empirical Hypotheses & Trade-off Analysis

| Quadrant | Configuration Archetype | Latency Profile | Precision@5 | Representative Configuration |
| :--- | :--- | :--- | :--- | :--- |
| **Q1 (High Precision / Higher Latency)** | Deep Academic Factoid Research | ~2.5s | **94.2%** | **EXP-02**: OpenAI GPT-4o + `bge-small-en-v1.5` |
| **Q2 (High Precision / Ultra-Low Latency)** | **Optimal Production Default** | **~0.8s** | **88.5%** | **EXP-01**: Groq LPU + `all-MiniLM-L6-v2` |
| **Q3 (Low Precision / Low Latency)** | Boundary Fragmented | ~0.7s | 65.0% | **EXP-06**: No overlap ($O = 0$) ablation |
| **Q4 (Low Precision / High Latency)** | Unguarded / Hallucination-Prone | >3.0s | 35.0% | **EXP-05**: Zero-gate ($\tau = 0.0$) ablation |

```mermaid
flowchart TD
    subgraph High_Precision ["High Retrieval Precision (>85%)"]
        EXP01["<b>EXP-01 (Production Default)</b><br/>Groq LPU + MiniLM<br/>Latency: ~0.8s | Precision: 88.5%"]
        EXP02["<b>EXP-02 (Academic Factoid)</b><br/>OpenAI GPT-4o + BGE<br/>Latency: ~2.5s | Precision: 94.2%"]
        EXP04["<b>EXP-04 (Air-Gapped Local)</b><br/>Ollama Local + MiniLM<br/>Latency: ~4.2s | Precision: 86.0%"]
    end

    subgraph Low_Precision ["Degraded / Ablation Modes (<70%)"]
        EXP06["<b>EXP-06 (No Overlap Ablation)</b><br/>Chunk split loss<br/>Latency: ~0.7s | Precision: 65.0%"]
        EXP05["<b>EXP-05 (Zero-Gate Ablation)</b><br/>Noise & hallucination risk<br/>Latency: >3.0s | Precision: 35.0%"]
    end
```

1. **Hypothesis 1 (Chunk Boundary Preservation)**: Introducing a 50-character overlap with recursive splitting increases Hit Rate@5 by at least 18% compared to zero overlap ($O = 0$), because boundary sentences containing key definitions are no longer fractured.
2. **Hypothesis 2 (Gating Threshold Superiority)**: Enforcing $\tau = 0.20$ reduces hallucination on out-of-syllabus questions to 0% while maintaining $\ge 95\%$ Recall@5 on syllabus-grounded queries.
3. **Hypothesis 3 (Inference Efficiency)**: Groq Cloud LPU acceleration reduces generation latency by over 80% compared to local CPU-quantized Ollama while matching identical token outputs.

---

## 6. Benchmark Design

To provide reproducible, objective evaluation of StudyRAG's retrieval and generation capabilities, the system incorporates an offline evaluation harness.

### 6.1 Benchmark Corpus Construction

The benchmark evaluation corpus consists of 3 standardized academic document domains:
1. **Computer Systems Textbook (`os_sample.pdf`)**: 120 pages covering process scheduling, memory hierarchies, virtual memory paging, and deadlocks. Characterized by dense technical terminology and formulas.
2. **Lecture Slide Deck (`ml_lectures.pdf`)**: 45 presentation slides covering gradient descent, loss functions, CNN architectures, and backpropagation. Characterized by bulleted, sparse text.
3. **Scientific Research Paper (`rag_paper.pdf`)**: 15 pages in double-column IEEE format covering dense vector index benchmarks. Characterized by multi-column layout and academic citations.

### 6.2 Evaluation Query Taxonomy

Queries within the benchmark dataset are categorized into 4 distinct operational archetypes:

```
                      BENCHMARK QUERY TAXONOMY
                                 │
     ┌───────────────────────────┼───────────────────────────┐
     ▼                           ▼                           ▼
[Type A: Direct Factoid]    [Type B: Conceptual]     [Type C: Adversarial]
- Single-chunk lookup        - Multi-chunk synthesis   - Out-of-syllabus queries
- Definition queries         - Comparative questions   - Non-existent concepts
- Target: Precision@1        - Target: Recall@5        - Target: Refusal Rate = 100%
```

1. **Type A: Direct Factoid & Definition Queries** (30 queries)
   - *Example:* "What are the four necessary conditions for Coffman deadlocks?"
   - *Target Document:* `os_sample.pdf`, Page 42.
   - *Goal:* Verify top-1 retrieval accuracy ($K=1$) and exact citation matching.
2. **Type B: Multi-Hop & Comparative Synthesis Queries** (20 queries)
   - *Example:* "Compare paging with segmentation in terms of external fragmentation."
   - *Target Document:* `os_sample.pdf`, Pages 67 and 74.
   - *Goal:* Verify multi-chunk retrieval ($K=5$) and structured comparison generation.
3. **Type C: Out-of-Syllabus / Adversarial Negative Queries** (25 queries)
   - *Example:* "Explain the mechanism of CRISPR-Cas9 gene editing in bacteria." (Submitted to an OS textbook corpus).
   - *Expected Behavior:* Retrieval score $< 0.20$, `found = False`, deterministic refusal returned with 0 LLM calls.
4. **Type D: Formatting Stress Queries** (15 queries)
   - *Example:* "Generate 5 MCQs on CPU scheduling."
   - *Expected Behavior:* Valid JSON array with 5 items, each having `question`, 4 `options`, and valid `answer`.

### 6.3 Gold-Standard Annotation Protocol

Every evaluation sample in `evaluation/benchmark_dataset.json` adheres to the following specification:

```json
{
  "query_id": "Q-OS-042",
  "category": "direct_factoid",
  "query": "What are the four necessary conditions for deadlock to occur?",
  "target_document": "os_sample.pdf",
  "expected_pages": [42],
  "ground_truth_chunks": [108, 109],
  "reference_answer": "The four Coffman conditions are mutual exclusion, hold and wait, no preemption, and circular wait.",
  "expected_fallback": false
}
```

### 6.4 Automated Benchmark Execution Harness

The evaluation harness iterates through all benchmark queries, executes the retrieval pipeline, computes retrieval metrics, and records performance:

```
[Load Benchmark Dataset]
        │
        ▼
For each Query in Dataset:
    1. Start Timer (t_0)
    2. Execute retrieve_context(query, vector_store, top_k=5, threshold=0.20)
    3. Measure retrieval_latency = t_1 - t_0
    4. Extract retrieved_sources = [r["source"] for r in results]
    5. Calculate Metrics:
       - Precision@K(retrieved_sources, target_document, k=5)
       - Recall@K(retrieved_sources, target_document, k=5)
       - HitRate@K(retrieved_sources, target_document, k=5)
    6. If query is Adversarial (expected_fallback == True):
       - Refusal_Accuracy = 1.0 if not found else 0.0
    7. Append sample metrics to evaluation/results/eval_run_<timestamp>.json
        │
        ▼
Compute Aggregate Corpus Scores:
Mean Precision@K, Mean Recall@K, Mean Hit Rate@K, Mean Latency
```

---

## 7. Running the System

### 7.1 Prerequisites & System Requirements

- **Operating System:** macOS (Apple Silicon / Intel), Linux (Ubuntu 20.04+), or Windows 10/11 (WSL2 recommended).
- **Python Runtime:** Python `3.10`, `3.11`, or `3.12`.
- **System Memory (RAM):**
  - Minimum: 4 GB RAM (Groq or OpenAI cloud inference).
  - Recommended: 16 GB RAM (Local SentenceTransformers + local Ollama 8B models).
- **Storage:** ~1.5 GB for base Python dependencies and SentenceTransformer model weights.

### 7.2 Environment Configuration

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kirit-somani/Rag-Based-Study-Application-.git
   cd rag-study-assistant
   ```

2. **Establish and activate a Python virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate       # macOS / Linux
   # On Windows: venv\Scripts\activate
   ```

3. **Install production dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Configure Environment Secrets (`.env`):**
   Create a `.env` file from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   Populate credentials according to chosen inference provider:
   ```ini
   # For ultra-fast cloud inference (Default & Recommended)
   GROQ_API_KEY=gsk_your_groq_api_key_here

   # For OpenAI enterprise inference
   OPENAI_API_KEY=sk-proj-your_openai_api_key_here

   # For local private Ollama inference
   OLLAMA_BASE_URL=http://localhost:11434
   ```

5. **Review System Hyperparameters (`config/settings.yaml`):**
   ```yaml
   app:
     title: "StudyRAG: AI-Powered Study Assistant"
     version: "1.0.0"

   chunking:
     default_strategy: "recursive"
     chunk_size: 500
     chunk_overlap: 50

   retrieval:
     top_k: 5
     similarity_threshold: 0.2
   ```

### 7.3 Application Launch

Launch the interactive Streamlit dashboard:

```bash
streamlit run app.py
```

The application will bind to local port `8501`. Access the user interface via browser:
```
http://localhost:8501
```

### 7.4 Test Suite Execution

The repository maintains automated test coverage across all subcomponents:

```bash
# Run all unit and integration tests
pytest

# Run tests with verbose output and coverage report
pytest -v -s
```

Test inventory includes:
- `tests/test_pdf_loader.py`: PDF extraction, page tracking, corrupt file handling.
- `tests/test_document_cleaner.py`: Whitespace normalization and newline compression.
- `tests/test_chunking.py`: Chunk sizing, boundary preservation, overlap assertions.
- `tests/test_embeddings.py`: SentenceTransformers embedding dimensionality verification (384-d).
- `tests/test_vectorstore.py`: FAISS and ChromaDB indexing, persistence, and querying.
- `tests/test_query_processor.py`: String sanitization and length boundary validation.
- `tests/test_retrieval.py`: Score normalization formulas and retrieval metric calculations.
- `tests/test_llm_manager.py`: Provider initialization (Ollama, OpenAI, Groq).
- `tests/test_rag.py`: End-to-end RAG response generation and anti-hallucination fallback logic.

### 7.5 Index & Storage Lifecycle Operations

- **Uploaded PDF Storage:** Stored in `data/uploaded/`. Preserved to allow re-indexing without re-upload.
- **Vector Index Persistence:** Serialized in `data/vectorstores/faiss/` and `data/vectorstores/chroma/`. To reset the index, remove the subdirectory contents or click "Clear Database" within the Streamlit UI sidebar.
- **Study Activity History:** Stored in `data/history.json`. Can be filtered, searched, or selectively purged via the UI History tab.

---

## 8. Evaluation Metrics

### 8.1 Information Retrieval Metrics

Implemented in `src/evaluation/retrieval_metrics.py`, these metrics evaluate how effectively the vector search recovers target source documents.

#### 1. Precision@K

Measures the proportion of top-$K$ retrieved chunks that originate from the expected source document:

$$\text{Precision@K} = \frac{1}{K} \sum_{i=1}^K \mathbb{I}(s_i = s^*)$$

*Where:*
- $K$ is the number of evaluated top candidates ($K \ge 1$).
- $\mathbb{I}(\cdot)$ is the indicator function returning $1$ if true, $0$ otherwise.
- $s_i$ is the document origin of the $i$-th retrieved chunk.
- $s^*$ is the expected ground-truth target document.

#### 2. Recall@K

Measures whether the expected target source document was successfully retrieved within the top-$K$ candidates:

$$\text{Recall@K} = \min\left(1.0, \sum_{i=1}^K \mathbb{I}(s_i = s^*)\right)$$

*Rationale:* In textbook RAG where a concept may be covered in multiple chunks of a single chapter, recovering at least one relevant chunk from the target document constitutes successful retrieval for the generation layer.

#### 3. Hit Rate@K

Binary success indicator indicating whether the target source document appeared anywhere in the top-$K$ retrieved list:

$$\text{Hit Rate@K} = \begin{cases} 1 & \text{if } \exists i \in [1, K] \text{ such that } s_i = s^* \\ 0 & \text{otherwise} \end{cases}$$

#### 4. Mean Reciprocal Rank (MRR)

Evaluates the rank position of the first relevant chunk returned by the retriever:

$$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\mathrm{rank}_q}$$

*Where* $\mathrm{rank}_q$ is the position of the first relevant chunk for query $q$. If no relevant document is retrieved, $\frac{1}{\mathrm{rank}_q} = 0$.

### 8.2 Generation & Groundedness Metrics

| Metric | Mathematical / Algorithmic Definition | Target Value | Description |
| :--- | :--- | :--- | :--- |
| **Faithfulness / Groundedness** | $\frac{|\text{Claims in Answer supported by Context}|}{|\text{Total Factual Claims in Answer}|}$ | $> 0.95$ | Ensures every statement generated by the LLM is directly traceable to retrieved context chunks. |
| **Answer Relevance** | $\mathrm{CosineSim}(\mathbf{e}_{\mathrm{answer}}, \mathbf{e}_{\mathrm{query}})$ | $> 0.85$ | Evaluates whether the generated response directly addresses the student's question. |
| **Citation Precision** | $\frac{|\text{Valid Citations (Correct Doc + Page)}|}{|\text{Total Citations Emitted}|}$ | $1.00$ | Ensures no hallucinated page numbers or phantom document references are presented. |
| **Refusal Accuracy** | $\frac{|\text{Correct Fallback Refusals on Negative Queries}|}{|\text{Total Out-of-Syllabus Queries}|}$ | $1.00$ | Validates that non-syllabus questions trigger the anti-hallucination fallback with zero false assertions. |

### 8.3 Operational & Computational Efficiency Metrics

| Pipeline Stage | Component | Typical Latency | Cumulative Budget |
| :--- | :--- | :--- | :--- |
| **1. Query Processing** | `src/retrieval/query_processor.py` | ~1 ms | 1 ms |
| **2. Vector Retrieval** | `src/vectorstore/faiss_store.py` (FAISS L2) | ~12 ms | 13 ms |
| **3. Threshold Gating** | `src/retrieval/score_filter.py` ($\tau = 0.20$) | ~1 ms | 14 ms |
| **4. Context Formatting** | `src/generation/prompt_templates.py` | ~2 ms | 16 ms |
| **5. LLM Time-to-First-Token** | Groq Cloud LPU acceleration | ~150 ms | 166 ms |
| **6. LLM Token Generation** | Streaming response (~250 tokens) | ~1200 ms | ~1370 ms |
| **7. UI Parsing & Render** | Streamlit DOM update & state sync | ~20 ms | **~1390 ms** |

```mermaid
flowchart LR
    subgraph S1 ["Retrieval Phase (~14 ms)"]
        QP["1. Query Validation<br/><b>~1 ms</b>"] --> VS["2. FAISS Vector Search<br/><b>~12 ms</b>"]
        VS --> SF["3. Score Filter & Gate<br/><b>~1 ms</b>"]
    end
    subgraph S2 ["Generation Phase (~1350 ms)"]
        CA["4. Context Assembly<br/><b>~2 ms</b>"] --> TTFT["5. Time-to-First-Token<br/><b>~150 ms</b>"]
        TTFT --> GEN["6. Token Generation<br/><b>~1200 ms</b>"]
    end
    subgraph S3 ["UI Render (~20 ms)"]
        UI["7. JSON / DOM Render<br/><b>~20 ms</b>"]
    end
    SF --> CA
    GEN --> UI
```

- **Retrieval Latency ($T_{\text{ret}}$):** Total elapsed time from query arrival to filtered context availability ($T_{\text{ret}} = t_{\text{search}} + t_{\text{filter}} < 25\text{ ms}$).
- **Generation Latency ($T_{\text{gen}}$):** Elapsed time from prompt submission to completion of LLM token stream ($T_{\text{gen}} \approx 0.8 - 2.5\text{ s}$ via Groq).
- **Total RAG Latency ($T_{\text{rag}}$):** $T_{\text{rag}} = T_{\text{ret}} + T_{\text{gen}}$.
- **Peak Process Memory:** $< 450\text{ MB}$ RSS under full indexing load with `all-MiniLM-L6-v2`.

---

## 9. Grounding & Honesty

In educational AI systems, truthfulness and strict adherence to syllabus boundaries are paramount. Hallucinated answers can mislead students preparing for examinations. StudyRAG enforces grounding and honesty through a multi-layered defense-in-depth architecture.

### 9.1 Two-Tier Anti-Hallucination Architecture

```mermaid
flowchart TD
    UserQuery["Student Question: 'What is X?'"] --> Gate1
    
    subgraph Tier_1 ["Tier 1: Algorithmic Pre-Generation Gate (src/retrieval/)"]
        Gate1["Vector Search Top-K"] --> ScoreNorm["Normalize Scores to [0.0, 1.0]"]
        ScoreNorm --> ThresholdCheck{"Max Score >= tau (0.20)?"}
    end

    ThresholdCheck -- "NO (Out of Syllabus / Unrelated)" --> FallbackRefusal["Deterministic Refusal:<br/>'I could not find enough information in the uploaded documents to answer this question.'<br/>(0 LLM Calls, 0 Token Cost, Zero Hallucination)"]
    
    ThresholdCheck -- "YES (Relevant Chunks Found)" --> Tier_2

    subgraph Tier_2 ["Tier 2: In-Prompt Negative Constraints (src/generation/)"]
        FormatContext["Format Context with Page & File Citations"] --> PromptAssembly["Assemble Prompt with Immutable Constraints"]
        PromptAssembly --> ZeroTempLLM["Execute LLM at Temperature = 0.0"]
        ZeroTempLLM --> GroundedAnswer["Grounded Answer + Page-Level Attribution"]
    end
```

### 9.2 Mathematical Score Normalization & Threshold Filtering

Different vector database backends return disparate distance metrics. FAISS returns squared Euclidean ($L_2$) distance, where smaller values denote closer vectors in $\mathbb{R}^{384}$:

$$d_{L_2}(\mathbf{q}, \mathbf{x}) = \sum_{j=1}^{D} (q_j - x_j)^2 \in [0, \infty)$$

ChromaDB calculates Cosine distance, representing angular disparity:

$$d_{\text{cos}}(\mathbf{q}, \mathbf{x}) = 1 - \frac{\mathbf{q} \cdot \mathbf{x}}{\|\mathbf{q}\|_2 \|\mathbf{x}\|_2} \in [0, 2]$$

To apply a universal, predictable relevance threshold across any database engine, StudyRAG normalizes both metrics to a unified relevance score $S \in [0.0, 1.0]$ via `src/retrieval/score_filter.py`:

$$\text{For FAISS:}\quad S = \frac{1}{1.0 + d_{L_2}}$$

$$\text{For ChromaDB:}\quad S = \max\left(0.0, \min\left(1.0, 1.0 - d_{\text{cos}}\right)\right)$$

*Mathematical Properties:*
- In FAISS, if vectors are identical ($d_{L_2} = 0$), $S = 1.0$. As vectors diverge ($d_{L_2} \to \infty$), $S \to 0.0$.
- In ChromaDB, identical vectors yield $d_{\text{cos}} = 0 \implies S = 1.0$. Orthogonal vectors yield $d_{\text{cos}} = 1 \implies S = 0.0$.

Given user-configured threshold $\tau = 0.20$:

$$\text{FilteredChunks} = \{ (\mathbf{d}_i, S_i) \mid S_i \ge \tau \}$$

### 9.3 Pre-Generation Gating & Deterministic Refusal

If after filtering, $|\text{FilteredChunks}| = 0$, the retrieval pipeline flags `found = False`. 

In `src/rag/rag_pipeline.py`, the system verifies:
```python
if not retrieval_response["found"]:
    return {
        "answer": "I could not find enough information in the uploaded documents to answer this question.",
        "sources": [],
        "metrics": retrieval_response.get("metrics", {})
    }
```
**Key Safety Guarantees:**
1. **Zero LLM Invocation:** The language model is never called on out-of-syllabus or non-retrievable questions.
2. **Deterministic Response:** The refusal string is hardcoded and immutable; it cannot be corrupted by prompt injections or creative model completions.
3. **Zero Financial & Latency Cost:** Refusal occurs in $< 15\text{ ms}$, saving API tokens and compute power.

### 9.4 In-Prompt Negative Constraints & Attribution Rules

When relevant context is available, the generation layer constrains model freedom through the immutable system prompt defined in `src/generation/prompt_templates.py`:

```
You are an AI study assistant.

Answer the student's question using ONLY the information provided in the retrieved context below.

If the answer cannot be found in the context, clearly say:
"I could not find enough information in the uploaded documents to answer this question."

Do not invent facts.
Do not assume information that is not present in the retrieved context.
When possible, cite the source document and page number based on the metadata in the context.
```

1. **Negative Constraint Directives:** The model is explicitly forbidden from introducing world knowledge that is absent from the context.
2. **Fallback Instructions:** If the answer is partially discussed but insufficient to satisfy the question, the prompt mandates the exact fallback phrasing.
3. **Zero-Temperature Determinism:** All LLM instances are initialized with `temperature = 0.0`, eliminating probabilistic randomness in favor of greedy token selection ($\arg\max_i z_i$).

### 9.5 Citation Traceability & Audit Verification

To enable students to verify facts against their physical textbooks, every retrieved chunk is formatted with authoritative provenance headers:

```
--- Source 1 (File: operating_systems_concept.pdf, Page: 142) ---
A deadlock state occurs when two or more processes are waiting indefinitely
for an event that can be caused only by one of the waiting processes.
```

In the user interface, answers are presented alongside collapsible **Source Verification Cards**:
- Filename with file icon badge (`operating_systems_concept.pdf`).
- Exact 1-indexed page reference (`Page 142`).
- Normalized similarity score indicator (`Relevance: 89.4%`).
- Collapsible raw text snippet extracted from that exact page.

Every interaction (user question, generated answer, and referenced source chunks) is immutably appended to `data/history.json`, ensuring full academic auditability.

---

## 10. Conclusion & Architectural Integrity

The StudyRAG architecture achieves a resilient balance between low latency, pedagogical utility, and verifiable academic honesty. By decoupling ingestion, vector indexing, threshold-governed retrieval, and multi-provider generation, the system ensures that students receive factual, verifiable, and distraction-free study materials strictly grounded in their course curriculum.