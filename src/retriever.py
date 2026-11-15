import re

from src.tokenizer import tokenize

_PASAL_IN_QUERY = re.compile(r"\bpasal\s+(\d{1,3})\b", re.IGNORECASE)


def _pasal_chunks(query: str, chunks, role, allowed_nims) -> list[dict]:
    """
    Direct lookup for questions that name an article ("apa isi pasal 9?").
    Keyword and embedding search can't resolve a bare article number, so find
    the chunk(s) whose text contains that article's heading, e.g.
    "Pasal 9  Bahasa Pengantar". The heading is "Pasal <n>" followed by a
    capitalised title or by the first clause "(1)"; references such as
    "Pasal 9 ayat (2)" don't match.
    An article often runs past the end of its first chunk, so up to two
    following chunks of the same document are added as continuations, stopping
    at the heading of the next article. Heading chunks come first so that
    several named articles all make it into the top_k.
    """
    heading_tail = r"(?:[A-Z][a-z]|\(\s*1\s*\))"
    any_heading = re.compile(rf"Pasal\s*\d{{1,3}}\s+{heading_tail}")
    heads, conts = [], []
    for n in dict.fromkeys(_PASAL_IN_QUERY.findall(query)):
        heading = re.compile(rf"(?<![A-Za-z])Pasal\s*{n}\s+(?={heading_tail})")
        for i, chunk in enumerate(chunks):
            if not _is_allowed(chunk, role, allowed_nims) or not heading.search(chunk["text"]):
                continue
            heads.append(chunk)
            for nxt in chunks[i + 1:i + 3]:
                if (nxt["source"] != chunk["source"] or not _is_allowed(nxt, role, allowed_nims)
                        or any_heading.search(nxt["text"][:120])):
                    break
                conts.append(nxt)
    return heads + conts


def _is_allowed(chunk: dict, role: str | None, allowed_nims: set[str]) -> bool:
    if role is None:
        return True
    if role not in chunk.get("allowed_roles", [role]):
        return False
    owner_nim = chunk.get("owner_nim")
    if owner_nim is not None and owner_nim not in allowed_nims:
        # Personal data (e.g. a transcript) of a student the asker may not see.
        return False
    return True


def retrieve_top_k(query: str, embedder, index, chunks, top_k: int, bm25=None, role: str | None = None, allowed_nims=None):
    """
    Finds the most similar chunks using Hybrid Search (FAISS + BM25).
    Combines scores using Reciprocal Rank Fusion (RRF).

    If `role` is given, only chunks whose "allowed_roles" includes that role
    are considered (chunks without the field are treated as open to everyone).
    Chunks tagged with "owner_nim" (e.g. a student transcript) are further
    restricted to `allowed_nims`: the student's own NIM for a mahasiswa, or
    their advisees' NIMs for a dosen (civitas_akademika).
    """
    allowed_nims = set(allowed_nims or [])

    # Fetch extra candidates so filtering by role (and re-ranking personal
    # chunks like a transcript, which are vastly outnumbered by general
    # documents) still leaves enough results to work with.
    fetch_n = min(len(chunks), max(top_k * 4, 150))

    # 1. FAISS Search (Semantic)
    q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
    _, faiss_indices = index.search(q_emb, fetch_n)

    faiss_results = []
    for rank, idx in enumerate(faiss_indices[0]):
        if idx != -1 and idx < len(chunks) and _is_allowed(chunks[idx], role, allowed_nims):
            faiss_results.append((chunks[idx], rank))

    if not bm25:
        # Fallback to just FAISS if BM25 isn't available
        return [res[0] for res in faiss_results[:top_k]]

    # 2. BM25 Search (Keyword)
    tokenized_query = tokenize(query)
    bm25_results = [c for c in bm25.get_top_n(tokenized_query, chunks, n=fetch_n) if _is_allowed(c, role, allowed_nims)]

    # Map each chunk id to its BM25 rank (bm25.get_top_n returns the chunk dicts themselves).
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

    # Boost personal chunks the asker may see (their own transcript, or their
    # advisees') so they aren't drowned out by the much larger pool of general
    # documents, once they've already made it into the candidate pool above.
    for chunk_id in scores:
        if all_chunks_map[chunk_id].get("owner_nim") in allowed_nims:
            scores[chunk_id] += 0.05

    # Sort by combined score
    sorted_chunk_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    # Chunks for an explicitly named article go first; the fused ranking fills the rest.
    final_results = []
    seen = set()
    for chunk in _pasal_chunks(query, chunks, role, allowed_nims) + [all_chunks_map[c] for c in sorted_chunk_ids]:
        if chunk["id"] not in seen:
            seen.add(chunk["id"])
            final_results.append(chunk)
        if len(final_results) == top_k:
            break

    return final_results