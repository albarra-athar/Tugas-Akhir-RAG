import json
import re

from src.retriever import retrieve_top_k, _pasal_chunks

# Satu panggilan LLM untuk tiga hal sekaligus (hemat batas Groq):
#  1. intent  : sapaan / regulasi / di_luar_topik
#  2. queries : pertanyaan ditulis ulang ke ISTILAH BAKU peraturan; pertanyaan
#               majemuk dipecah jadi beberapa kalimat pencarian
#  3. jawaban : balasan langsung untuk sapaan / di_luar_topik (tanpa RAG)
# Mahasiswa bertanya dengan istilah sehari-hari (promotor, dosbing, S3, DO, wafat),
# sedangkan peraturan memakai istilah baku. Hasil pencarian query tulis-ulang hanya
# MELENGKAPI hasil pencarian pertanyaan asli.
ANALYZE_PROMPT = """Kamu adalah pra-pemroses pertanyaan untuk chatbot peraturan akademik Program Doktor ITB (PER 43/2026, Buku Peraturan Akademik 2024, Panduan P3D). 
Chatbot ini juga bisa menjawab pertanyaan pribadi mahasiswa tentang transkrip/IPK/SKS/status studinya, 
data mahasiswa bimbingan dosen, serta catatan pemantauan penelitian (logbook, revisi dari pembimbing, temuan baru, kemajuan penelitian, dan publikasi).
Balas HANYA dengan satu objek JSON (tanpa teks lain) berbentuk:

{"intent": "regulasi" | "sapaan" | "di_luar_topik", "queries": ["..."], "jawaban": "..."}

Aturan:
- intent "regulasi": apa pun yang berkaitan dengan peraturan/prosedur/persyaratan/studi di ITB, data akademik pribadi, atau catatan pemantauan penelitian (logbook, revisi, temuan, kemajuan, publikasi), termasuk permintaan menjelaskan isi catatan tersebut. Jika ragu, pilih "regulasi".
- intent "sapaan": salam, terima kasih, atau menanyakan kemampuan chatbot. Isi "jawaban" dengan balasan singkat ramah dalam Bahasa Indonesia, lalu jelaskan bahwa kamu bisa membantu soal peraturan akademik Program Doktor ITB. "queries" kosong.
- intent "di_luar_topik": jelas tidak ada hubungannya dengan perkuliahan/ITB (resep, berita, coding, dll). Isi "jawaban" dengan penolakan sopan dan singkat serta tawarkan topik yang bisa dibantu. "queries" kosong.
- Untuk intent "regulasi": "queries" berisi 1 sampai 4 kalimat pencarian pendek memakai ISTILAH BAKU peraturan. Jika pertanyaan terdiri dari beberapa bagian, buat minimal satu kalimat per bagian. Pertahankan makna asli, tanpa penjelasan, "jawaban" kosong.
Padanan istilah: promotor/dosbing/pembimbing utama = Ketua Tim Pembimbing; S3 = Program Doktor; S2 = Program Magister;
ujian kualifikasi/ujian proposal/ujian awal = Ujian Konfirmasi (Tahap I Persiapan Penelitian); reviewer/penelaah = Tim Penelaah;
sidang terbuka = Sidang Doktor; DO/dikeluarkan = penghentian studi; meninggal/wafat/pensiun/berhalangan = tidak dapat melanjutkan bimbingan, penggantian Tim Pembimbing;
registrasi = pendaftaran ulang / perencanaan studi; dosen wali = Wali Akademik; riset = Tahap II Penelitian; paper = makalah/publikasi jurnal internasional;
lama kuliah/paling lama = batas waktu studi / masa studi maksimum; cuti = cuti akademik."""

# Tambahan prompt bila ada riwayat percakapan: pertanyaan lanjutan dijadikan mandiri.
HISTORY_NOTE = """

Ada RIWAYAT PERCAKAPAN sebelum pertanyaan terbaru. Jika pertanyaan terbaru bergantung pada riwayat (mis. "kalau untuk S2?", "syaratnya apa saja?"), tambahkan field "mandiri": pertanyaan terbaru yang ditulis ulang agar utuh dan bisa dipahami tanpa riwayat. Jika sudah mandiri, isi "mandiri" dengan pertanyaan aslinya. Buat "queries" dari pertanyaan mandiri."""

_cache: dict[str, dict] = {}
_DEFAULT = {"intent": "regulasi", "queries": [], "jawaban": "", "mandiri": ""}


def _riwayat_teks(history) -> str:
    return "\n".join(f"{'Pengguna' if h['role'] == 'user' else 'Asisten'}: {h['content'][:400]}" for h in history)


def analyze_question(client, model: str, question: str, history=None) -> dict:
    """Klasifikasi intent + tulis-ulang/pecah pertanyaan. Gagal (termasuk kena batas
    Groq atau JSON rusak) -> fallback ke 'regulasi' tanpa tulis-ulang, jadi tidak
    pernah menolak pertanyaan sah karena error."""
    history = history or []
    kunci = question + "||" + _riwayat_teks(history) if history else question
    if kunci in _cache:
        return _cache[kunci]
    try:
        if history:
            sistem = ANALYZE_PROMPT + HISTORY_NOTE
            isi = f"RIWAYAT PERCAKAPAN:\n{_riwayat_teks(history)}\n\nPERTANYAAN TERBARU: {question}"
        else:
            sistem, isi = ANALYZE_PROMPT, question
        r = client.chat.completions.create(
            model=model, temperature=0,
            messages=[{"role": "system", "content": sistem}, {"role": "user", "content": isi}])
        raw = r.choices[0].message.content or ""
        data = json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group(0))
        intent = data.get("intent") if data.get("intent") in ("regulasi", "sapaan", "di_luar_topik") else "regulasi"
        queries = [re.sub(r"^[\-\*\d\.\)\s]+", "", str(q)).strip() for q in data.get("queries", [])]
        out = {"intent": intent, "queries": [q for q in queries if q][:4],
               "jawaban": str(data.get("jawaban") or "").strip(),
               "mandiri": str(data.get("mandiri") or "").strip() if history else ""}
        # Sapaan/di luar topik tanpa jawaban siap pakai -> biarkan RAG biasa yang menangani.
        if out["intent"] != "regulasi" and not out["jawaban"]:
            out = dict(_DEFAULT)
    except Exception:  # noqa: BLE001 - analisis hanya pelengkap, jangan sampai mematikan jawaban
        return dict(_DEFAULT)
    _cache[kunci] = out
    return out


def _fuse(lists: list[list[dict]], k: int = 60) -> list[dict]:
    score, keep = {}, {}
    for lst in lists:
        for rank, chunk in enumerate(lst):
            score[chunk["id"]] = score.get(chunk["id"], 0) + 1 / (k + rank)
            keep[chunk["id"]] = chunk
    return [keep[i] for i in sorted(score, key=score.get, reverse=True)]


def retrieve_with_rewrite(question, embedder, index, chunks, top_k, groq_client, groq_model,
                          bm25=None, role=None, allowed_nims=None, reranker=None,
                          rerank_candidates=20, analysis=None):
    """Retrieval berlapis. Mengembalikan (chunks, analysis).

    1. Kandidat dari pertanyaan asli + tiap kalimat tulis-ulang/sub-pertanyaan
       (digabung dengan RRF; separuh slot teratas tetap milik pertanyaan asli).
    2. Bila `reranker` ada: kumpulkan `rerank_candidates` kandidat lalu urutkan ulang
       terhadap pertanyaan asli dengan cross-encoder, ambil top_k.
    """
    analysis = analysis or analyze_question(groq_client, groq_model, question)
    kwargs = dict(bm25=bm25, role=role, allowed_nims=allowed_nims)
    pool_size = max(top_k, rerank_candidates) if reranker else top_k

    primary = retrieve_top_k(question, embedder, index, chunks, pool_size, **kwargs)
    rewrites = analysis["queries"]
    if rewrites:
        extra = _fuse([retrieve_top_k(r, embedder, index, chunks, pool_size * 2, **kwargs) for r in rewrites])
        pool = primary[:max(1, pool_size // 2)]
        seen = {c["id"] for c in pool}
        for chunk in extra + primary:
            if len(pool) == pool_size:
                break
            if chunk["id"] not in seen:
                seen.add(chunk["id"])
                pool.append(chunk)
    else:
        pool = primary

    if reranker is None:
        return pool[:top_k], analysis

    from src.reranker import rerank
    pinned = _pasal_chunks(question, chunks, role, set(allowed_nims or []))
    # Chunk personal (transkrip) tidak ikut direranking: tidak bersaing dengan regulasi.
    personal = [c for c in pool if c.get("owner_nim")]
    general = [c for c in pool if not c.get("owner_nim")]
    top = rerank(reranker, question, general, top_k, pinned=pinned)
    return (top + personal)[:max(top_k, len(top))], analysis
