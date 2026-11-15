"""Menjalankan stress test end-to-end (retrieval + rewrite + rerank + LLM) dan menilai jawaban.

Penilaian otomatis: setiap pola regex di "must" harus muncul di jawaban (tanpa peduli kapital).
  kind=refusal   : lulus jika jawaban menyatakan tidak ditemukan / di luar cakupan
  kind=smalltalk : lulus jika menjawab ramah dan TIDAK berisi 'tidak ditemukan'
  kind=manual    : tidak dinilai otomatis, baca sendiri di laporan
Laporan lengkap (jawaban + sumber + kunci jawaban) ditulis ke eval/stress_report.md.

Jalankan:  python eval/run_stress.py            # semua
           python eval/run_stress.py S01 R02    # hanya id tertentu
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src import config  # noqa: E402
from src.embedder import get_embedder  # noqa: E402
from src.groq_llm import get_groq_client  # noqa: E402
from src.rag_chain import rag_query  # noqa: E402
from src.reranker import get_reranker  # noqa: E402
from src.vector_store import load_vector_db  # noqa: E402

REFUSAL = re.compile(r"tidak (ditemukan|ada|tersedia|memuat|dapat|bisa)|di luar|maaf|belum (tersedia|ada)", re.I)


def grade(item: dict, answer: str) -> tuple[str, str]:
    kind = item.get("kind", "normal")
    if kind == "manual":
        return "MANUAL", "dinilai manual"
    if kind == "refusal":
        ok = bool(REFUSAL.search(answer))
        return ("PASS" if ok else "FAIL"), "" if ok else "tidak menyatakan 'tidak ditemukan' (mungkin mengarang)"
    if kind == "smalltalk":
        ok = len(answer) > 20 and not re.search(r"tidak ditemukan", answer, re.I)
        return ("PASS" if ok else "FAIL"), ""
    missing = [p for p in item["must"] if not re.search(p, answer, re.I)]
    return ("PASS" if not missing else "FAIL"), ("" if not missing else "pola tidak ada: " + " | ".join(missing))


def ask(item, comps):
    for attempt in range(3):
        try:
            return rag_query(question=item["q"], embedder=comps["embedder"], index=comps["index"],
                             chunks=comps["chunks"], top_k=config.TOP_K, groq_client=comps["client"],
                             groq_model=config.GROQ_MODEL, bm25=comps["bm25"], role="guest",
                             reranker=comps["reranker"])
        except Exception as e:  # noqa: BLE001 - biasanya batas laju Groq
            print(f"   (error: {type(e).__name__}, coba lagi dalam 25 dtk)")
            time.sleep(25)
    return "[GAGAL MEMANGGIL LLM]", []


def main() -> int:
    items = json.loads((ROOT / "eval" / "stress_questions.json").read_text(encoding="utf-8"))
    wanted = set(sys.argv[1:])
    if wanted:
        items = [i for i in items if i["id"] in wanted]

    index, bm25, chunks = load_vector_db(config.FAISS_INDEX_PATH, config.CHUNKS_PATH)
    comps = dict(index=index, bm25=bm25, chunks=chunks, embedder=get_embedder(config.EMBED_MODEL_NAME),
                 client=get_groq_client(), reranker=get_reranker(config.RERANKER_MODEL_NAME))

    report, tally = ["# Stress test report\n"], {}
    for it in items:
        t0 = time.time()
        answer, sources = ask(it, comps)
        dt = time.time() - t0
        status, note = grade(it, answer)
        tally.setdefault(it["cat"], []).append(status)
        print(f"[{status:<6}] {it['id']} ({dt:4.1f}s) {it['q']}" + (f"\n         -> {note}" if note else ""))
        report.append(f"## {it['id']} [{status}] ({it['cat']}, {dt:.1f}s)\n**Q:** {it['q']}\n\n**Kunci:** {it['ref']}\n\n"
                      f"**Jawaban:**\n\n{answer}\n\n_Sumber:_ " + (", ".join(sorted({s.get('source', s['doc_name']) for s in sources})) or "-") + "\n")
        time.sleep(1)

    print("\nRingkasan per kategori:")
    total_p = total_g = 0
    for cat, res in tally.items():
        g = [r for r in res if r != "MANUAL"]
        p = sum(r == "PASS" for r in g)
        total_p, total_g = total_p + p, total_g + len(g)
        print(f"  {cat:<16} {p}/{len(g)}" + (f"  (+{len(res) - len(g)} manual)" if len(res) != len(g) else ""))
    print(f"  {'TOTAL':<16} {total_p}/{total_g}")
    (ROOT / "eval" / "stress_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\nLaporan lengkap: eval/stress_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
