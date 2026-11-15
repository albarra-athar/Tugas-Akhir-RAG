from sentence_transformers import CrossEncoder


def get_reranker(model_name: str):
    """Cross-encoder yang menilai pasangan (pertanyaan, chunk) langsung, lebih
    akurat daripada kemiripan embedding saja."""
    return CrossEncoder(model_name, max_length=512)


def rerank(reranker, query: str, chunks: list[dict], top_k: int, pinned: list[dict] | None = None) -> list[dict]:
    """Urutkan ulang `chunks` menurut relevansi terhadap `query`, ambil top_k.
    Chunk di `pinned` (mis. hasil lookup 'Pasal N' eksplisit) selalu di depan."""
    pinned = pinned or []
    pinned_ids = {c["id"] for c in pinned}
    rest = [c for c in chunks if c["id"] not in pinned_ids]
    if not rest:
        return pinned[:top_k]
    scores = reranker.predict([(query, c["text"]) for c in rest], show_progress_bar=False)
    ranked = [c for _, c in sorted(zip(scores, rest), key=lambda x: x[0], reverse=True)]
    return (pinned + ranked)[:top_k]
