# Local PDF Q&A (Privacy-First)

A fully local, privacy-first document question-answering app for PDFs using Streamlit + LangChain + Chroma + Ollama.

## Project Goals

- Local-only processing: PDF ingestion, chunking, embedding, retrieval, and answer generation run on-device.
- Multi-user friendly: browser UI via Streamlit, plus Docker packaging for easier deployment.
- Cost and offline resilience: no external API keys or cloud LLM calls required.
- Hallucination reduction: answers are grounded through semantic retrieval and exposed source context.
- Optional accuracy upgrade: BM25 hybrid retrieval and optional FlashRank reranking.

## Project Architecture 

1. PDF ingestion: `PyPDFLoader` reads uploaded files.
2. Chunking: `RecursiveCharacterTextSplitter` with chunk size `700` and overlap `100`.
3. Embeddings: `nomic-embed-text` via local Ollama embeddings API.
4. Vector search: Chroma (HNSW under the hood) for ANN retrieval with cosine-like similarity scoring.
5. Generation: `llama3.2` via local Ollama chat model.
6. Optional hybrid retrieval: BM25 + optional FlashRank rerank.

## Local Run (without Docker)

1. Create and activate virtual environment.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Start Ollama service (if not already running), then pull models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

4. Launch Streamlit app:

```powershell
cd local-rag-bot
.\venv\Scripts\python.exe -m streamlit run app.py
```

5. Open browser at `http://localhost:8501`.

## Docker Run

1. Build and start services:

```powershell
docker compose up --build -d
```

2. Pull models into the Ollama container:

```powershell
docker exec -it local-rag-ollama ollama pull nomic-embed-text
docker exec -it local-rag-ollama ollama pull llama3.2
```

3. Open `http://localhost:8501`.

## Data Privacy Notes

- Uploaded files are stored locally under `storage/uploads`.
- Chroma index data is stored locally under `storage/chroma`.
- No external model or embedding API calls are required for normal operation.

