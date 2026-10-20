import numpy as np


def _is_allowed(chunk: dict, role: str | None, nim: str | None) -> bool:
    if role is None:
        return True
    if role not in chunk.get("allowed_roles", [role]):
        return False
    owner_nim = chunk.get("owner_nim")
    if owner_nim is not None and role != "civitas_akademika" and owner_nim != nim:
        # Personal data (e.g. a transcript) owned by someone else.
        return False
    return True


def retrieve_top_k(query: str, embedder, index, chunks, top_k: int, bm25=None, role: str | None = None, nim: str | None = None):
    """
    Finds the most similar chunks using Hybrid Search (FAISS + BM25).
    Combines scores using Reciprocal Rank Fusion (RRF).

    If `role` is given, only chunks whose "allowed_roles" includes that role
    are considered (chunks without the field are treated as open to everyone).
    Chunks tagged with "owner_nim" (e.g. a student transcript) are further
    restricted to the matching `nim`, unless role is "civitas_akademika".
    """
    # Fetch extra candidates so filtering by role (and re-ranking personal
    # chunks like a transcript, which are vastly outnumbered by general
    # documents) still leaves enough results to work with.
    fetch_n = min(len(chunks), max(top_k * 4, 150))

    # 1. FAISS Search (Semantic)
    q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
    _, faiss_indices = index.search(q_emb, fetch_n)

    faiss_results = []
    for rank, idx in enumerate(faiss_indices[0]):
        if idx != -1 and idx < len(chunks) and _is_allowed(chunks[idx], role, nim):
            faiss_results.append((chunks[idx], rank))

    if not bm25:
        # Fallback to just FAISS if BM25 isn't available
        return [res[0] for res in faiss_results[:top_k]]

    # 2. BM25 Search (Keyword)
    tokenized_query = query.lower().split()
    bm25_results = [c for c in bm25.get_top_n(tokenized_query, chunks, n=fetch_n) if _is_allowed(c, role, nim)]
    
    # Map chunks to their BM25 rank
    # Note: BM25 returns chunk objects directly. We need to find their index in the 'chunks' list or just use object identity.
    # Since 'chunks' is a list of dicts, let's create a map for quick lookup.
    chunk_id_to_rank = {chunk["id"]: i for i, chunk in enumerate(bm25_results)}

    # 3. Reciprocal Rank Fusion
    # Score = 1 / (k + rank)
    k = 60
    scores = {}

    # Score FAISS results
    for chunk, rank in faiss_results:
        chunk_id = chunk["id"]
        if chunk_id not in scores: scores[chunk_id] = 0
        scores[chunk_id] += 1 / (k + rank)

    # Score BM25 results
    for rank, chunk in enumerate(bm25_results):
        chunk_id = chunk["id"]
        if chunk_id not in scores: scores[chunk_id] = 0
        scores[chunk_id] += 1 / (k + rank)

    # Retrieve final top_k chunks
    # Create a lookup for all chunks by ID to fetching
    all_chunks_map = {c["id"]: c for c in chunks}

    # Boost the asker's own personal chunks (e.g. their transcript) so they
    # aren't drowned out by the much larger pool of general documents, once
    # they've already made it into the candidate pool above.
    if nim is not None:
        for chunk_id in scores:
            if all_chunks_map[chunk_id].get("owner_nim") == nim:
                scores[chunk_id] += 0.05

    # Sort by combined score
    sorted_chunk_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    final_results = []
    for cid in sorted_chunk_ids[:top_k]:
        final_results.append(all_chunks_map[cid])
        
    return final_results