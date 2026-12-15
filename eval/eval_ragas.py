"""Menilai kualitas JAWABAN chatbot dengan RAGAS (Faithfulness + Context Precision).

Alur:
  1. Tiap entri golden_dataset.json yang answerable dijalankan lewat pipeline asli
     (rag_query: analisis pertanyaan + rewrite + hybrid + reranker + LLM) dengan
     role "guest", sama persis seperti app.py.
  2. Hasilnya (pertanyaan, jawaban, konteks yang dikirim ke LLM, kunci jawaban)
     dinilai RAGAS dengan LLM penilai (judge) yang BERBEDA dari model sistem.

Metrik:
  faithfulness       : proporsi klaim di jawaban yang didukung konteks (anti-halusinasi)
  context_precision  : seberapa banyak konteks teratas yang memang relevan terhadap
                       kunci jawaban (LLMContextPrecisionWithReference)

Contoh:
  python eval/eval_ragas.py --limit 3                      # uji cepat
  python eval/eval_ragas.py --sumber golden,parafrase,stress --cache   # semua sumber (~130 pertanyaan)
  python eval/eval_ragas.py --cache                        # penuh, simpan sampel
  python eval/eval_ragas.py --reuse --judge-model <model>  # nilai ulang tanpa menjalankan pipeline
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import pandas as pd  # noqa: E402

from src import config  # noqa: E402

# Judge default sengaja BUKAN config.GROQ_MODEL (gpt-oss) agar sistem tidak menilai dirinya sendiri;
# dipilih keluarga model lain (Qwen) dari daftar model yang tersedia di akun Groq.
DEFAULT_JUDGE = "qwen/qwen3.8-27b"
CACHE_PATH = ROOT / "eval" / "ragas_samples.json"
REPORT_PATH = ROOT / "eval" / "ragas_report.md"
# nama kolom keluaran RAGAS -> nama kolom di CSV
KOLOM_METRIK = {"faithfulness": "faithfulness", "llm_context_precision_with_reference": "context_precision"}
MAKS_COBA_PIPELINE = 3


# ---------------------------------------------------------------- pertanyaan
def muat_pertanyaan(ids: list[str] | None, limit: int | None, sumber: list[str], offset: int = 0) -> list[dict]:
    """Gabungan pertanyaan dari sumber yang dipilih. Tiap item: id, type, question, reference_answer.
      golden     : golden_dataset.json yang answerable
      parafrase  : golden_paraphrase.json (bahasa sehari-hari); kunci = kunci pertanyaan asalnya (base_id)
      stress     : stress_questions.json yang bisa dijawab (bukan penolakan/sapaan/manual); kunci = kolom 'ref'
    """
    eval_dir = ROOT / "eval"
    golden = [g for g in json.loads((eval_dir / "golden_dataset.json").read_text(encoding="utf-8")) if g["answerable"]]
    items = []
    if "golden" in sumber:
        items += golden
    if "parafrase" in sumber:
        dasar = {g["id"]: g for g in golden}
        for q in json.loads((eval_dir / "golden_paraphrase.json").read_text(encoding="utf-8")):
            if q["base_id"] in dasar:
                items.append({"id": q["id"], "type": "parafrase", "question": q["question"],
                              "reference_answer": dasar[q["base_id"]]["reference_answer"]})
    if "stress" in sumber:
        for q in json.loads((eval_dir / "stress_questions.json").read_text(encoding="utf-8")):
            if q.get("kind", "normal") == "normal":
                items.append({"id": q["id"], "type": f"stress-{q['cat']}", "question": q["q"],
                              "reference_answer": q["ref"]})
    if ids:
        ada = {g["id"] for g in items}
        for i in ids:
            if i not in ada:
                print(f"PERINGATAN: id {i} tidak ada di sumber yang dipilih (--sumber), dilewati.")
        items = [g for g in items if g["id"] in ids]
    return items[offset:offset + limit] if limit else items[offset:]


# ------------------------------------------------------------------ pipeline
def muat_komponen() -> dict:
    """Memuat komponen yang sama dengan app.py (load_rag_components)."""
    from src.embedder import get_embedder
    from src.groq_llm import get_groq_client
    from src.reranker import get_reranker
    from src.vector_store import load_vector_db

    print("Memuat index, embedder, reranker, dan klien Groq...")
    index, bm25, chunks = load_vector_db(config.FAISS_INDEX_PATH, config.CHUNKS_PATH)
    return dict(index=index, bm25=bm25, chunks=chunks,
                embedder=get_embedder(config.EMBED_MODEL_NAME),
                reranker=get_reranker(config.RERANKER_MODEL_NAME),
                client=get_groq_client())


def bersihkan_jawaban(teks: str) -> str:
    """Buang penanda sumber di akhir jawaban (mis. '_Sumber:_ ...') bila ada. Pipeline
    aslinya tidak menambahkannya, ini hanya pengaman agar tidak ikut dinilai."""
    return re.sub(r"\n+\s*_?Sumber:?_?.*\Z", "", teks, flags=re.S | re.I).strip()


def jalankan_pipeline(item: dict, komp: dict) -> dict:
    """Satu pertanyaan -> satu sampel. Gagal (rate limit dll.) tidak menghentikan evaluasi."""
    sampel = {"id": item["id"], "type": item["type"], "question": item["question"],
              "reference": item["reference_answer"], "response": "", "retrieved_contexts": [],
              "latency_s": None, "status": "gagal", "error": ""}
    for coba in range(1, MAKS_COBA_PIPELINE + 1):
        t0 = time.perf_counter()
        try:
            jawaban, sumber = _rag_query(item["question"], komp)
        except Exception as e:  # noqa: BLE001 - biasanya batas laju Groq
            sampel["error"] = f"{type(e).__name__}: {e}"[:300]
            if coba < MAKS_COBA_PIPELINE:
                print(f"   (error: {type(e).__name__}, coba lagi dalam {25 * coba} dtk)")
                time.sleep(25 * coba)
            continue
        sampel["latency_s"] = round(time.perf_counter() - t0, 2)
        sampel["response"] = bersihkan_jawaban(jawaban)
        # Untuk guest, konteks yang dikirim ke LLM = teks chunk regulasi hasil retrieval.
        sampel["retrieved_contexts"] = [c["text"] for c in sumber]
        sampel["error"] = ""
        # Tanpa konteks = pipeline menjawab langsung (intent bukan 'regulasi'); tidak bisa dinilai RAGAS.
        sampel["status"] = "ok" if sumber else "tanpa_konteks"
        return sampel
    return sampel


def _rag_query(pertanyaan: str, komp: dict):
    """Memanggil rag_query persis seperti app.py untuk pengguna guest."""
    from src.rag_chain import rag_query
    return rag_query(
        question=pertanyaan, embedder=komp["embedder"], index=komp["index"], chunks=komp["chunks"],
        top_k=config.TOP_K, groq_client=komp["client"], groq_model=config.GROQ_MODEL,
        bm25=komp["bm25"], role="guest", nim=None, advisee_nims=[], reranker=komp["reranker"])


def muat_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    return {s["id"]: s for s in json.loads(CACHE_PATH.read_text(encoding="utf-8"))}


def simpan_cache(cache: dict) -> None:
    CACHE_PATH.write_text(json.dumps(list(cache.values()), ensure_ascii=False, indent=1), encoding="utf-8")


def kumpulkan_sampel(items: list[dict], pakai_cache: bool, simpan: bool) -> list[dict]:
    cache = muat_cache() if (pakai_cache or simpan) else {}
    komp, hasil = None, []
    for n, item in enumerate(items, 1):
        lama = cache.get(item["id"])
        if pakai_cache and lama and lama["status"] != "gagal" and lama["question"] == item["question"]:
            hasil.append(lama)
            print(f"[{n}/{len(items)}] {item['id']} (dari cache)")
            continue
        komp = komp or muat_komponen()
        sampel = jalankan_pipeline(item, komp)
        hasil.append(sampel)
        lat = f"{sampel['latency_s']:.1f}s" if sampel["latency_s"] is not None else "-"
        print(f"[{n}/{len(items)}] {item['id']} {sampel['status']} ({lat}) {item['question'][:70]}")
        if simpan:  # simpan bertahap supaya hasil tidak hilang bila proses terhenti
            cache[item["id"]] = sampel
            simpan_cache(cache)
    return hasil


# --------------------------------------------------------------------- RAGAS
def validasi_judge(judge_model: str) -> bool:
    """Cek di awal bahwa model judge tersedia, supaya tidak gagal setelah menunggu lama."""
    from src.groq_llm import get_groq_client
    tersedia = sorted(m.id for m in get_groq_client().models.list().data)
    if judge_model in tersedia:
        return True
    print(f"ERROR: model judge '{judge_model}' tidak tersedia di akun Groq ini. Model yang ada:")
    print("  " + "\n  ".join(tersedia))
    return False


def buat_judge(judge_model: str, max_tokens: int):
    """LLM penilai. max_tokens dibuat longgar agar keluaran juri tidak terpotong
    (penyebab LLMDidNotFinishException pada Faithfulness)."""
    from langchain_groq import ChatGroq
    from ragas.llms import LangchainLLMWrapper

    opsi = {"reasoning_format": "hidden"} if "qwen" in judge_model.lower() else {}  # sembunyikan <think> agar JSON bersih
    return LangchainLLMWrapper(ChatGroq(model=judge_model, temperature=0, max_tokens=max_tokens,
                                        api_key=os.environ["GROQ_API_KEY"], **opsi))


def nilai_metrik(sampel: list[dict], metrik, kolom_ragas: str, judge, workers: int) -> list[float]:
    """Menilai SATU metrik untuk sekumpulan sampel. Skor NaN bila penilaian gagal; urutan sama dengan `sampel`."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.run_config import RunConfig

    dataset = EvaluationDataset(samples=[
        SingleTurnSample(user_input=s["question"], response=s["response"],
                         retrieved_contexts=s["retrieved_contexts"], reference=s["reference"])
        for s in sampel])
    hasil = evaluate(
        dataset, metrics=[metrik], llm=judge,
        # Groq gratis cepat kena rate limit: concurrency rendah, retry banyak.
        run_config=RunConfig(max_workers=workers, timeout=300, max_retries=10, max_wait=60),
        raise_exceptions=False, show_progress=True)
    skor = hasil.to_pandas()
    if kolom_ragas not in skor.columns:
        return [float("nan")] * len(sampel)
    return pd.to_numeric(skor[kolom_ragas], errors="coerce").tolist()


def muat_hasil_lama(path: str) -> pd.DataFrame:
    """Hasil CSV dari run sebelumnya (untuk --resume); kosong bila belum ada."""
    return pd.read_csv(path, encoding="utf-8-sig") if Path(path).exists() else pd.DataFrame()


KOLOM_CSV = ["id", "type", "question", "faithfulness", "context_precision", "latency_s", "response", "reference", "status"]


def tulis_hasil(df: pd.DataFrame, lama: pd.DataFrame, args) -> str:
    """Tulis CSV + laporan. Baris dari run lama yang tidak ikut run ini dipertahankan."""
    semua = df[KOLOM_CSV]
    if not lama.empty:
        semua = pd.concat([semua, lama[~lama["id"].isin(df["id"])][KOLOM_CSV]], ignore_index=True)
    semua.to_csv(args.out, index=False, encoding="utf-8-sig")
    jumlah = {"total": len(semua), "gagal": int((semua["status"] == "gagal").sum()),
              "tanpa_konteks": int((semua["status"] == "tanpa_konteks").sum())}
    laporan = buat_laporan(semua, args, jumlah)
    REPORT_PATH.write_text(laporan, encoding="utf-8")
    return laporan


# ------------------------------------------------------------------- laporan
def _ringkas(seri: pd.Series) -> str:
    return f"{seri.mean():.3f} | {seri.median():.3f} | {int(seri.isna().sum())}" if seri.notna().any() else "- | - | " + str(int(seri.isna().sum()))


def buat_laporan(df: pd.DataFrame, args, jumlah: dict) -> str:
    m = ["faithfulness", "context_precision"]
    dinilai = df[df["status"] == "ok"]
    baris = [
        "# Laporan Evaluasi RAGAS", "",
        f"- Model sistem: `{config.GROQ_MODEL}` | Judge: `{args.judge_model}`",
        f"- Embedding: `{config.EMBED_MODEL_NAME}` | Reranker: `{config.RERANKER_MODEL_NAME}` | top_k={config.TOP_K}",
        f"- Pertanyaan: {jumlah['total']} (dinilai RAGAS: {len(dinilai)}, "
        f"gagal pipeline: {jumlah['gagal']}, tanpa konteks: {jumlah['tanpa_konteks']})", "",
        "## Ringkasan", "", "| Metrik | Rata-rata | Median | NaN |", "|---|---|---|---|"]
    for k in m:
        baris.append(f"| {k} | {_ringkas(dinilai[k])} |")
    lat = df["latency_s"].dropna()
    if len(lat):
        baris.append(f"| latency_s | {lat.mean():.2f} | {lat.median():.2f} | 0 |")

    baris += ["", "## Rata-rata per kategori (type)", "", "| type | n | faithfulness | context_precision |", "|---|---|---|---|"]
    for tipe, g in dinilai.groupby("type"):
        baris.append(f"| {tipe} | {len(g)} | {g['faithfulness'].mean():.3f} | {g['context_precision'].mean():.3f} |")

    skor = dinilai.assign(rata=dinilai[m].mean(axis=1, skipna=True)).dropna(subset=["rata"]).nsmallest(5, "rata")
    baris += ["", "## 5 pertanyaan dengan skor terendah", "", "| id | type | faithfulness | context_precision | pertanyaan |", "|---|---|---|---|---|"]
    for _, r in skor.iterrows():
        f = "NaN" if pd.isna(r["faithfulness"]) else f"{r['faithfulness']:.2f}"
        c = "NaN" if pd.isna(r["context_precision"]) else f"{r['context_precision']:.2f}"
        baris.append(f"| {r['id']} | {r['type']} | {f} | {c} | {r['question'][:80]} |")

    bermasalah = df[df["status"] != "ok"]
    if len(bermasalah):
        baris += ["", "## Tidak dinilai", "", "| id | status |", "|---|---|"]
        baris += [f"| {r['id']} | {r['status']} |" for _, r in bermasalah.iterrows()]
    return "\n".join(baris) + "\n"


# ---------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluasi RAGAS (Faithfulness + Context Precision)")
    ap.add_argument("--limit", type=int, default=None, help="hanya N pertanyaan pertama")
    ap.add_argument("--offset", type=int, default=0, help="lewati N pertanyaan pertama")
    ap.add_argument("--ids", default=None, help="id dipisah koma, mis. P01,P02")
    ap.add_argument("--sumber", default="golden",
                    help="sumber pertanyaan, dipisah koma: golden,parafrase,stress (default golden)")
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE, help=f"model Groq penilai (default {DEFAULT_JUDGE})")
    ap.add_argument("--out", default=str(ROOT / "eval" / "ragas_results.csv"))
    ap.add_argument("--cache", action="store_true", help=f"simpan sampel pipeline ke {CACHE_PATH.name}")
    ap.add_argument("--reuse", action="store_true", help="pakai sampel dari cache (yang belum ada tetap dijalankan)")
    ap.add_argument("--workers", type=int, default=2, help="concurrency RAGAS (default 2)")
    ap.add_argument("--resume", action="store_true",
                    help="lanjutkan: pakai sampel cache + skor lama di --out, nilai HANYA metrik yang masih kosong (NaN)")
    ap.add_argument("--batch", type=int, default=None,
                    help="maksimal N pertanyaan yang dinilai per run (untuk membagi kuota harian Groq)")
    ap.add_argument("--judge-max-tokens", type=int, default=4096,
                    help="batas keluaran juri untuk Faithfulness (default 4096; cegah jawaban juri terpotong)")
    ap.add_argument("--judge-max-tokens-cp", type=int, default=900,
                    help="batas keluaran juri untuk Context Precision (default 900; Groq menolak permintaan "
                         "bila perkiraan keluaran melebihi batas output-per-menit model)")
    args = ap.parse_args()
    if args.resume:
        args.reuse = True  # --resume memakai sampel pipeline dari cache

    if args.judge_model == config.GROQ_MODEL:
        print(f"PERINGATAN: judge sama dengan model sistem ({config.GROQ_MODEL}); sistem menilai jawabannya sendiri.")

    if not validasi_judge(args.judge_model):
        return 1
    sumber = [x.strip() for x in args.sumber.split(",") if x.strip()]
    salah = [x for x in sumber if x not in ("golden", "parafrase", "stress")]
    if salah:
        print(f"ERROR: --sumber tidak dikenal: {salah} (pilihan: golden, parafrase, stress)")
        return 1
    ids = [i.strip() for i in args.ids.split(",")] if args.ids else None
    items = muat_pertanyaan(ids, args.limit, sumber, args.offset)
    if not items:
        print("Tidak ada pertanyaan untuk dievaluasi.")
        return 1
    print(f"{len(items)} pertanyaan, judge: {args.judge_model}\n")

    sampel = kumpulkan_sampel(items, pakai_cache=args.reuse, simpan=args.cache or args.reuse)
    df = pd.DataFrame(sampel)
    for k in KOLOM_METRIK.values():
        df[k] = float("nan")
    lama = muat_hasil_lama(args.out) if args.resume else pd.DataFrame()
    if not lama.empty:  # pakai skor lama yang sudah berhasil
        skor_lama = lama.drop_duplicates("id").set_index("id")
        for k in KOLOM_METRIK.values():
            df[k] = df["id"].map(skor_lama[k])

    # Pertanyaan yang masih punya metrik kosong (dan bisa dinilai), dibatasi --batch.
    butuh = [i for i in df.index[df["status"] == "ok"] if df.loc[i, list(KOLOM_METRIK.values())].isna().any()]
    if args.batch:
        butuh = butuh[:args.batch]
    if not butuh:
        print("\nTidak ada pertanyaan yang perlu dinilai (semua metrik sudah terisi, atau tidak ada sampel ok).")
    else:
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference
        judges = {"faithfulness": buat_judge(args.judge_model, args.judge_max_tokens),
                  "context_precision": buat_judge(args.judge_model, args.judge_max_tokens_cp)}
        print(f"\nMenilai {len(butuh)} pertanyaan dengan RAGAS (hanya metrik yang kosong)...")
        for kol_ragas, kol, metrik in (("faithfulness", "faithfulness", Faithfulness()),
                                       ("llm_context_precision_with_reference", "context_precision", LLMContextPrecisionWithReference())):
            idx = [i for i in butuh if pd.isna(df.loc[i, kol])]
            if not idx:
                print(f"\n[{kol}] semua sudah terisi, dilewati.")
                continue
            print(f"\n[{kol}] menilai {len(idx)} pertanyaan...")
            df.loc[idx, kol] = nilai_metrik([sampel[i] for i in idx], metrik, kol_ragas, judges[kol], args.workers)
            tulis_hasil(df, lama, args)  # simpan bertahap: skor yang sudah berhasil tidak hilang bila proses terhenti

    laporan = tulis_hasil(df, lama, args)
    print("\n" + laporan)
    sisa = int(df.loc[df["status"] == "ok", list(KOLOM_METRIK.values())].isna().sum().sum())
    if sisa:
        print(f"Masih ada {sisa} skor kosong (NaN). Lanjutkan nanti dengan: python eval/eval_ragas.py --resume (tambahkan opsi yang sama).")
    print(f"CSV: {args.out}\nLaporan: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
