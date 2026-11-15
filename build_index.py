"""
Run this script ONCE to process all PDFs and build your vector database.
Run it again whenever you add new PDFs to the data folder.
"""

from dotenv import load_dotenv
load_dotenv()

import os
import uuid
from src.config import (
    DATA_DIR, VECTOR_DB_DIR, FAISS_INDEX_PATH, CHUNKS_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL_NAME, get_allowed_roles
)

from src.pdf_loader import load_all_pdfs_from_folder
from src.html_loader import load_all_html_from_folder
from src.xlsx_loader import load_all_transcripts_from_folder, chunk_transcript
from src.chunker import chunk_sections, is_toc_chunk, strip_dot_leaders
from src.embedder import get_embedder, embed_texts
from src.vector_store import build_faiss_index, build_bm25_index, save_vector_db


def main():
    """
    Reads all PDFs and HTML files from the data folder, chunks them,
    creates embeddings, and saves the FAISS index to disk.
    """
    print("Building local vector DB from ALL files (PDF + HTML) in folder...")
    print(f"Data folder: {DATA_DIR}")

    # 1. Load PDFs from the root 'data' folder
    print(f"Scanning for PDFs in {DATA_DIR}...")
    pdf_docs = load_all_pdfs_from_folder(DATA_DIR)
    print(f"Found {len(pdf_docs)} PDFs.")

    # 2. Load HTMLs from 'data/html files'
    html_dir = os.path.join(DATA_DIR, "html files")
    print(f"Scanning for HTML files in {html_dir}...")
    html_docs = load_all_html_from_folder(html_dir)
    print(f"Found {len(html_docs)} HTML files.")

    # 3. Load student transcripts from the root 'data' folder (.xlsx)
    print(f"Scanning for transcripts (.xlsx) in {DATA_DIR}...")
    transcript_docs = load_all_transcripts_from_folder(DATA_DIR)
    print(f"Found {len(transcript_docs)} transcripts.")

    # Combine docs
    docs = pdf_docs + html_docs + transcript_docs

    if not docs:
        print("No documents found! Check your data directory.")
        return

    # Chunk all documents
    all_chunks = []
    for doc in docs:
        doc_name = doc["doc_name"]
        doc_source = doc.get("source", doc_name) # Fallback to doc_name if source missing
        allowed_roles = get_allowed_roles(doc_name)
        owner_nim = doc.get("nim")  # Only set for transcripts; restricts the chunk to its owner.
        print(doc_name, "| panjang teks:", len(doc.get("text", "")))

        if owner_nim is not None:
            chunks = chunk_transcript(doc)
        else:
            chunks = chunk_sections(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)

        for i, ch in enumerate(chunks):
            if owner_nim is None:
                if is_toc_chunk(ch):
                    continue  # skip table-of-contents chunks, they drown out real articles
                ch = strip_dot_leaders(ch)
            chunk = {
                "id": str(uuid.uuid4()),
                "doc_name": doc_name,
                "source": doc_source,
                "chunk_id": i,
                "text": ch,
                "allowed_roles": allowed_roles
            }
            if owner_nim is not None:
                chunk["owner_nim"] = owner_nim
            all_chunks.append(chunk)

    # Create Embeddings
    print("Creating embeddings (this may take a while)...")
    embedder = get_embedder(EMBED_MODEL_NAME)
    chunk_texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(embedder, chunk_texts)

    # Build FAISS Index
    print("Building FAISS index...")
    faiss_index = build_faiss_index(embeddings)

    # Build BM25 Index
    print("Building BM25 index...")
    bm25_index = build_bm25_index(all_chunks)

    # Save Vector DB
    print(f"Saving combined index to {VECTOR_DB_DIR}...")
    save_vector_db(faiss_index, bm25_index, all_chunks, VECTOR_DB_DIR, FAISS_INDEX_PATH, CHUNKS_PATH)

    print("\nDone! Hybrid Index created successfully.")
    print(f"Files indexed: {len(docs)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Saved FAISS index: {FAISS_INDEX_PATH}")
    print(f"Saved chunks JSON: {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
