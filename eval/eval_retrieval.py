"""Mengukur kualitas retrieval (tanpa menjawab) terhadap golden dataset.

Satu pertanyaan "kena" bila setiap grup evidence muncul dalam salah satu chunk
hasil retrieval (top_k). Dipakai untuk membandingkan sebelum/sesudah perubahan
embedding, reranker, dan query rewrite.

Contoh:
  python eval/eval_retrieval.py --mode plain                       # baseline: hybrid biasa
  python eval/eval_retrieval.py --mode full                        # rewrite + rerank
  python eval/eval_retrieval.py --mode plain --vectordb _backup_vectordb_minilm \
        --embed sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src import config  # noqa: E402
from src.embedder import get_embedder  # noqa: E402
from src.retriever import retrieve_top_k  # noqa: E402
from src.vector_store import load_vector_db  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_questions() -> list[dict]:
    golden = json.loads((ROOT / "eval" / "golden_dataset.json").read_text(encoding="utf-8"))
    by_id = {g["id"]: g for g in golden}
    items = [{"id": g["id"], "kind": "golden", "question": g["question"], "evidence": g["evidence"]}
             for g in golden if g["answerable"]]
    para = json.loads((ROOT / "eval" / "golden_paraphrase.json").read_text(encoding="utf-8"))
    for p in para:
        base = by_id.get(p["base_id"])
        if base and base["answerable"]:
            items.append({"id": p["id"], "kind": "paraphrase", "question": p["question"],
                          "evidence": base["evidence"]})
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "rewrite", "full"], default="full",
                    help="plain=hybrid saja | rewrite=+query rewrite | full=+rewrite+reranker")
    ap.add_argument("--vectordb", default=None, help="folder index (default: vectordb/)")
    ap.add_argument("--embed", default=config.EMBED_MODEL_NAME)
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--show-misses", action="store_true")
    args = ap.parse_args()

    vdir = Path(args.vectordb) if args.vectordb else ROOT / "vectordb"
    index, bm25, chunks = load_vector_db(str(vdir / "index.faiss"), str(vdir / "chunks.json"))
    embedder = get_embedder(args.embed)

    client = reranker = None
    if args.mode in ("rewrite", "full"):
        from src.groq_llm import get_groq_client
        client = get_groq_client()
    if args.mode == "full":
        from src.reranker import get_reranker
        reranker = get_reranker(config.RERANKER_MODEL_NAME)

    texts = {c["id"]: norm(c["text"]) for c in chunks}
    items = load_questions()
    stats = {"golden": [0, 0, 0.0], "paraphrase": [0, 0, 0.0]}  # hit, total, mean group recall
    misses = []

    for it in items:
        if args.mode == "plain":
            got = retrieve_top_k(it["question"], embedder, index, chunks, args.top_k, bm25=bm25, role="guest")
        else:
            from src.query_rewrite import retrieve_with_rewrite
            got, _ = retrieve_with_rewrite(
                it["question"], embedder, index, chunks, args.top_k, client, config.GROQ_MODEL,
                bm25=bm25, role="guest", reranker=reranker, rerank_candidates=config.RERANK_CANDIDATES)
        found = [any(all(norm(p) in texts[c["id"]] for p in grp) for c in got) for grp in it["evidence"]]
        s = stats[it["kind"]]
        s[1] += 1
        s[2] += sum(found) / len(found)
        if all(found):
            s[0] += 1
        else:
            misses.append((it["id"], it["question"]))

    print(f"\nmode={args.mode} embed={args.embed.split('/')[-1]} top_k={args.top_k}")
    for kind, (hit, total, rec) in stats.items():
        if total:
            print(f"  {kind:<11} semua-bukti-ditemukan {hit}/{total} ({hit / total:.0%}) | rata-rata recall grup {rec / total:.0%}")
    if args.show_misses:
        for i, q in misses:
            print(f"  [MISS] {i}: {q}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
