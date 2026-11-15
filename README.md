# RAG System

A simple Retrieval-Augmented Generation (RAG) system that lets you ask questions about your PDF documents using local FAISS indexing and Groq's LLM API.

## How It Works

1. **Indexing**: PDFs are loaded, split into chunks, and converted to embeddings stored in a FAISS vector database.
2. **Querying**: Your question is embedded, similar chunks are retrieved, and sent to an LLM to generate an answer.

```
PDFs --> Chunk --> Embed --> FAISS Index
                                  |
Question --> Embed --> Search --> Retrieved Chunks --> LLM --> Answer
```

## Key Features
- **Hybrid Search**: Combines BM25 (Keyword) and FAISS (Semantic) for high-accuracy retrieval.
- **Query Understanding**: One LLM call classifies intent (regulation / greeting / off-topic) and rewrites informal questions into the regulations' formal terms.
- **Reranking**: A cross-encoder re-orders the top candidates before they reach the LLM.
- **Multi-Format Support**: Indexes both PDF documents and HTML files.
- **Smart Chunking**: Uses recursive splitting to respect paragraph boundaries.
- **Source Attribution**: Clearly cites which document or webpage the answer came from.

## Project Structure

```
RAG/
├── .env                    # API keys
├── requirements.txt        # Python dependencies
├── build_index.py          # Run once to index PDFs + HTML
├── chat.py                 # Interactive Q&A chatbot (CLI)
├── app.py                  # Streamlit Web Interface
├── data/                   # Put your PDFs and HTML files here
├── vectordb/               # Generated vector database (FAISS + BM25)
├── eval/                   # Golden datasets, retrieval eval, stress test
└── src/
    ├── config.py           # Configuration settings
    ├── pdf_loader.py       # PDF text extraction
    ├── html_loader.py      # HTML text extraction
    ├── chunker.py          # Smart text chunking
    ├── embedder.py         # Sentence embeddings
    ├── vector_store.py     # FAISS & BM25 index management
    ├── retriever.py        # Hybrid search logic (RRF)
    ├── query_rewrite.py    # Intent classification + query rewriting + candidate pooling
    ├── reranker.py         # Cross-encoder reranking
    ├── groq_llm.py         # Groq API integration
    └── rag_chain.py        # RAG query pipeline
```

## Setup

### Prerequisites

> [!IMPORTANT]
> **Python 3.10.x** is recommended.

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API Key & Login**
   Copy `.env.example` to `.env` and fill in your values:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   COOKIE_KEY=change_this_to_a_random_32plus_character_string
   ```
   `COOKIE_KEY` must be at least 32 random characters and is used to encrypt the login session cookie.

   Copy `users.example.json` to `users.json` and fill in accounts for the Streamlit web app (`app.py`):
   ```json
   [
     {"username": "dosen1", "password": "change_this_password", "name": "Dosen Satu", "role": "civitas_akademika"},
     {"username": "mhs1", "password": "change_this_password", "name": "Mahasiswa Satu", "role": "mahasiswa"}
   ]
   ```
   Each account's `role` is either `mahasiswa` or `civitas_akademika`. Visitors without an account can use the "Continue as Guest" button instead of logging in. Both `.env` and `users.json` are gitignored — never commit them.

   Which documents each role can see is controlled by `DOCUMENT_ACCESS` in `src/config.py` (documents not listed there are open to everyone, including guests). Re-run `build_index.py` after changing it.

3. **Add Data**
   - Place PDFs in `data/`
   - Place HTML files in `data/html files/`

## Usage

### 1. Build the Index
Run this whenever you add new files:
```bash
python build_index.py
```

### 2. Run the Chatbot

**Option A: Web Interface (Recommended)**
```bash
streamlit run app.py
```

**Option B: Terminal Chat**
```bash
python chat.py
```

## Configuration
Edit `src/config.py` to customize settings like `CHUNK_SIZE` or `TOP_K`.

## Evaluation
Scripts in `eval/` (they call the real pipeline, so `GROQ_API_KEY` is needed for the LLM steps):
```bash
python eval/validate_golden.py             # check golden-dataset evidence exists in the index
python eval/eval_retrieval.py --mode full  # retrieval hit-rate: plain | rewrite | full (+reranker)
python eval/run_stress.py                  # end-to-end stress questions -> eval/stress_report.md
python eval/eval_ragas.py --limit 3        # RAGAS (Faithfulness + Context Precision), quick check
python eval/eval_ragas.py --cache          # full RAGAS run, saves pipeline samples to eval/ragas_samples.json
python eval/eval_ragas.py --reuse          # re-score cached samples without re-running the pipeline
```
`eval_ragas.py` runs the real pipeline (guest role) on every answerable golden question, then scores it with
RAGAS using a Groq judge model that differs from `GROQ_MODEL` (`--judge-model`, default `qwen/qwen3.8-27b`).
Question sources: `--sumber golden,parafrase,stress` (default `golden`; all three = 130 questions).
Other options: `--ids P01,P02`, `--out`, `--workers` (RAGAS concurrency, default 2). Output:
`eval/ragas_results.csv` (per question) and `eval/ragas_report.md` (summary tables).

## Tech Stack
- **pypdf**: PDF text extraction
- **LangChain**: Text splitting
- **sentence-transformers**: Embeddings (`BAAI/bge-m3`) and reranking (`BAAI/bge-reranker-v2-m3`)
- **FAISS**: Vector similarity search
- **Rank_BM25**: Keyword search
- **Streamlit**: Web UI
- **Groq**: LLM inference API
