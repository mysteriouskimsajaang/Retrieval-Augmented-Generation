import hashlib
import os
import re

# Ensure Chroma runs completely offline without telemetry pings
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from pathlib import Path
from typing import List, Tuple

import streamlit as st
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

try:
    from flashrank import Ranker, RerankRequest
except Exception:
    Ranker = None
    RerankRequest = None

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4
DEFAULT_MIN_RELEVANCE = 0.0
NO_ANSWER = "I don't know based on the uploaded document."


def persist_root() -> Path:
    root = Path("./storage")
    root.mkdir(parents=True, exist_ok=True)
    return root


@st.cache_resource
def get_chroma_client():
    db_path = persist_root() / "chroma"
    db_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(db_path))


def file_fingerprint(uploaded_files) -> str:
    digest = hashlib.sha256()
    for uploaded in uploaded_files:
        content = uploaded.getvalue()
        digest.update(uploaded.name.encode("utf-8"))
        digest.update(str(len(content)).encode("ascii"))
        digest.update(content)
    return digest.hexdigest()[:20]


def save_uploads(uploaded_files) -> List[Path]:
    saved_paths: List[Path] = []
    upload_dir = persist_root() / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    for uploaded in uploaded_files:
        file_name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(uploaded.name).name)
        out_path = upload_dir / file_name
        out_path.write_bytes(uploaded.getbuffer())
        saved_paths.append(out_path)

    return saved_paths


def load_documents(pdf_paths: List[Path]) -> List[Document]:
    docs: List[Document] = []
    for path in pdf_paths:
        loaded = PyPDFLoader(str(path)).load()
        for d in loaded:
            d.metadata["source"] = path.name
        docs.extend(loaded)
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def build_vectorstore(
    chunks: List[Document],
    embedding_model: str,
    collection_name: str,
    ollama_base_url: str,
) -> Chroma:
    embeddings = OllamaEmbeddings(model=embedding_model, base_url=ollama_base_url)
    client = get_chroma_client()
    ids = [
        hashlib.sha1(
            f"{collection_name}:{index}:{doc.page_content}".encode("utf-8")
        ).hexdigest()
        for index, doc in enumerate(chunks)
    ]
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        client=client,
        ids=ids,
    )


@st.cache_resource(show_spinner=False)
def prepare_index(
    upload_key: str,
    file_paths: Tuple[str, ...],
    embedding_model: str,
    ollama_base_url: str,
):
    paths = [Path(path) for path in file_paths]
    docs = load_documents(paths)
    chunks = chunk_documents(docs)
    vectorstore = build_vectorstore(
        chunks=chunks,
        embedding_model=embedding_model,
        collection_name=f"docqa_{upload_key}",
        ollama_base_url=ollama_base_url,
    )
    return paths, docs, chunks, vectorstore


def rerank_candidates(
    query: str,
    candidates: List[Document],
    dense_scores: List[float],
    top_k: int,
    use_bm25: bool,
    use_flashrank: bool,
) -> List[Document]:
    if not candidates:
        return []

    ranked_items: List[Tuple[Document, float]] = list(zip(candidates, dense_scores))

    if use_bm25 and BM25Okapi is not None:
        corpus = [doc.page_content for doc in candidates]
        tokenized_corpus = [text.lower().split() for text in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        query_tokens = query.lower().split()
        bm25_scores = bm25.get_scores(query_tokens)

        max_dense = max(dense_scores) if dense_scores else 1.0
        max_bm25 = max(bm25_scores) if len(bm25_scores) else 1.0
        max_dense = max_dense if max_dense > 0 else 1.0
        max_bm25 = max_bm25 if max_bm25 > 0 else 1.0

        combined: List[Tuple[Document, float]] = []
        for idx, doc in enumerate(candidates):
            dense_norm = dense_scores[idx] / max_dense
            bm25_norm = bm25_scores[idx] / max_bm25
            score = (0.6 * dense_norm) + (0.4 * bm25_norm)
            combined.append((doc, score))

        ranked_items = sorted(combined, key=lambda x: x[1], reverse=True)

    if use_flashrank and Ranker is not None and RerankRequest is not None:
        ranker = Ranker()
        passages = [
            {
                "id": i,
                "text": item[0].page_content,
                "meta": item[0].metadata,
            }
            for i, item in enumerate(ranked_items)
        ]
        request = RerankRequest(query=query, passages=passages)
        reranked = ranker.rerank(request)

        ordered: List[Document] = []
        for r in reranked:
            idx = int(r["id"])
            ordered.append(ranked_items[idx][0])
        return ordered[:top_k]

    return [doc for doc, _ in ranked_items[:top_k]]


def dedupe_ranked_docs(docs: List[Document], scores: List[float]) -> Tuple[List[Document], List[float]]:
    unique_docs: List[Document] = []
    unique_scores: List[float] = []
    seen = set()

    for doc, score in zip(docs, scores):
        source = str(doc.metadata.get("source", ""))
        page = str(doc.metadata.get("page", ""))
        snippet = doc.page_content.strip()
        key = (source, page, hashlib.sha1(snippet.encode("utf-8")).hexdigest())
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)
        unique_scores.append(score)

    return unique_docs, unique_scores


def extractive_summary(docs: List[Document], max_items: int = 3) -> str:
    if not docs:
        return NO_ANSWER

    lines: List[str] = []
    for doc in docs[:max_items]:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        text = " ".join(doc.page_content.split())
        snippet = text[:250].rstrip()
        if len(text) > 250:
            snippet += "..."
        lines.append(f"- {snippet} *(Source: {src}, Page {page})*")

    return "Here is a summary based on the uploaded document:\n\n" + "\n\n".join(lines)


def answer_query(
    query: str,
    vectorstore: Chroma,
    all_chunks: List[Document],
    llm_model: str,
    ollama_base_url: str,
    top_k: int,
    min_relevance: float,
    hybrid_retrieval: bool,
    use_flashrank: bool,
):
    llm = ChatOllama(
        model=llm_model,
        temperature=0,
        base_url=ollama_base_url,
        keep_alive="10m",
        num_ctx=4096,
        num_predict=512,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful, privacy-first AI document assistant.\n"
                "Answer the question clearly and accurately using ONLY the provided context.\n"
                "If the user asks for a summary, overview, or what the document is about, synthesize the main topics from the context.\n"
                "Always mention key facts, names, numbers, or conclusions present in the context.\n"
                "If the context genuinely lacks relevant info, say: 'I don't know based on the uploaded document.'\n\n"
                "Context:\n{context}",
            ),
            ("human", "{input}"),
        ]
    )

    dense_hits = vectorstore.similarity_search_with_relevance_scores(query, k=max(top_k * 4, 8))
    dense_docs = [doc for doc, _ in dense_hits]
    dense_scores = [score for _, score in dense_hits]
    dense_docs, dense_scores = dedupe_ranked_docs(dense_docs, dense_scores)

    # Broad query detection (like "what is this about", "summarize", etc.)
    is_broad_query = any(
        phrase in query.lower()
        for phrase in [
            "what is this",
            "what is the document",
            "summarize",
            "summary",
            "overview",
            "about",
            "who is",
            "tell me about",
            "key points",
            "main point",
        ]
    )

    # Fallback to initial chunks if dense search is empty or query is broad with weak match
    if (not dense_docs or (is_broad_query and (not dense_scores or max(dense_scores) < 0.10))) and all_chunks:
        dense_docs = all_chunks[: max(top_k * 2, 6)]
        dense_scores = [0.5] * len(dense_docs)

    if not dense_docs:
        return NO_ANSWER, [], []

    max_relevance = max(dense_scores) if dense_scores else 0.0
    if min_relevance > 0.0 and max_relevance < min_relevance and not is_broad_query:
        return NO_ANSWER, [], dense_scores

    if hybrid_retrieval:
        final_docs = rerank_candidates(
            query=query,
            candidates=dense_docs,
            dense_scores=dense_scores,
            top_k=top_k,
            use_bm25=True,
            use_flashrank=use_flashrank,
        )
    else:
        final_docs = dense_docs[:top_k]

    context_text_parts: List[str] = []
    for doc in final_docs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        context_text_parts.append(f"[Source: {src}, Page: {page}]\n{doc.page_content}")

    context_text = "\n\n".join(context_text_parts)
    messages = prompt.format_messages(context=context_text, input=query)
    llm_response = llm.invoke(messages)
    answer = llm_response.content if hasattr(llm_response, "content") else str(llm_response)

    lower_answer = answer.lower()
    generic_markers = [
        "conversation just started",
        "new assistant",
        "don't have any information",
        "do not have any information",
    ]
    if any(marker in lower_answer for marker in generic_markers):
        answer = extractive_summary(final_docs)

    if answer.strip().lower() == NO_ANSWER.lower() and final_docs and is_broad_query:
        answer = extractive_summary(final_docs)

    return answer, final_docs, dense_scores


def main():
    st.set_page_config(
        page_title="Local PDF Assistant",
        page_icon=".",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Local PDF Assistant")
    st.caption("Private document search and Q&A. Files and conversations stay on this computer.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index_key" not in st.session_state:
        st.session_state.index_key = None
    if "index_bundle" not in st.session_state:
        st.session_state.index_bundle = None

    with st.sidebar:
        st.header("Workspace")

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.subheader("Local models")

        with st.expander("Advanced settings", expanded=False):
            default_ollama_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            ollama_base_url = st.text_input("Ollama URL", value=default_ollama_url)
            embedding_model = st.text_input("Embedding Model", value="nomic-embed-text")
            llm_model = st.text_input(
                "LLM Model",
                value="llama3.2",
                help="Use a smaller installed model, such as llama3.2:1b, for faster answers.",
            )
            top_k = st.slider("Passages to retrieve (Top K)", min_value=1, max_value=8, value=DEFAULT_TOP_K)
            min_relevance = st.slider(
                "Minimum confidence gate",
                min_value=0.0,
                max_value=1.0,
                value=DEFAULT_MIN_RELEVANCE,
                step=0.05,
                help="Set to 0.0 to answer all questions without rejecting.",
            )
            hybrid_retrieval = st.checkbox("Enable BM25 keyword hybrid search", value=False)
            use_flashrank = st.checkbox("Enable FlashRank re-ranking", value=False)

            if use_flashrank and Ranker is None:
                st.info("FlashRank package not found. Run: `pip install flashrank`")
        st.caption("Runs locally through Ollama. No cloud API is used.")

    uploaded_files = st.file_uploader(
        "Add documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files. Your files stay in the local storage folder.",
    )

    if not uploaded_files:
        st.info("Upload a PDF to create your private knowledge base.")
        st.markdown("**Good starting questions:**")
        st.markdown("- What is this document about?\n- Summarize the key points\n- What decisions or deadlines are mentioned?")
        return

    upload_key = file_fingerprint(uploaded_files)
    index_key = (upload_key, embedding_model, ollama_base_url)
    if st.session_state.index_key != index_key:
        with st.status("Preparing your local knowledge base...", expanded=False) as status:
            try:
                paths = save_uploads(uploaded_files)
                paths, docs, chunks, vectorstore = prepare_index(
                    upload_key=upload_key,
                    file_paths=tuple(str(path) for path in paths),
                    embedding_model=embedding_model,
                    ollama_base_url=ollama_base_url,
                )
                st.session_state.index_bundle = (paths, docs, chunks, vectorstore)
                st.session_state.index_key = index_key
                status.update(label="Knowledge base ready", state="complete")
            except Exception as exc:
                status.update(label="Indexing failed", state="error")
                st.error(f"Indexing failed: {exc}")
                st.info("Make sure Ollama is running and both models are available.")
                return

    paths, docs, chunks, vectorstore = st.session_state.index_bundle
    with st.container(border=True):
        stat_cols = st.columns(3)
        stat_cols[0].metric("Documents", len(paths))
        stat_cols[1].metric("Pages", len(docs))
        stat_cols[2].metric("Indexed sections", len(chunks))
        st.caption("Indexed files: " + " · ".join(path.name for path in paths))

    st.markdown("---")

    st.markdown("**Suggested questions**")
    cols = st.columns(3)
    quick_query = None

    if cols[0].button("Summarize", use_container_width=True):
        quick_query = "Please provide a comprehensive summary of this document."
    if cols[1].button("Key takeaways", use_container_width=True):
        quick_query = "What are the most important key takeaways and conclusions in this document?"
    if cols[2].button("Topics covered", use_container_width=True):
        quick_query = "What are the main topics and sections covered in this document?"

    # Display past conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("View referenced pages and text", expanded=False):
                    for idx, doc in enumerate(msg["sources"], 1):
                        src = doc.get("source", "PDF")
                        page = doc.get("page", "?")
                        st.markdown(f"**[{idx}] {src} — Page {page}**")
                        st.caption(doc.get("text", ""))

    # Input handling (either from chat_input or a quick starter button)
    user_input = st.chat_input("Ask any question about your document...") or quick_query

    if user_input:
        # Append and show user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing document..."):
                try:
                    answer, context_docs, dense_scores = answer_query(
                        query=user_input,
                        vectorstore=vectorstore,
                        all_chunks=chunks,
                        llm_model=llm_model,
                        ollama_base_url=ollama_base_url,
                        top_k=top_k,
                        min_relevance=min_relevance,
                        hybrid_retrieval=hybrid_retrieval,
                        use_flashrank=use_flashrank,
                    )
                except Exception as exc:
                    answer = f"Query failed: {exc}\n\nPlease check that Ollama is running with `{llm_model}` and `{embedding_model}` downloaded."
                    context_docs = []

            st.markdown(answer)

            # Format sources for history
            source_data = []
            if context_docs:
                with st.expander("View referenced pages and text", expanded=False):
                    for idx, d in enumerate(context_docs, 1):
                        src = d.metadata.get("source", "PDF")
                        page = d.metadata.get("page", "?")
                        snippet = d.page_content[:350] + ("..." if len(d.page_content) > 350 else "")
                        st.markdown(f"**[{idx}] {src} — Page {page}**")
                        st.caption(snippet)
                        source_data.append({"source": src, "page": page, "text": snippet})

        # Save assistant message to session state
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": source_data,
        })


if __name__ == "__main__":
    main()
