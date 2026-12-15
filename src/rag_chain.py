from src.config import RERANK_CANDIDATES
from src.query_rewrite import analyze_question, retrieve_with_rewrite
from src.groq_llm import groq_answer, groq_answer_stream
from src.mhs_store import get_profile
from src.mhs_tools import blok_prompt, blok_pemantauan


def _daftar_bimbingan(advisee_nims: list[str]) -> str:
    """Daftar singkat mahasiswa bimbingan (nama + NIM) untuk konteks LLM."""
    baris = []
    for nim in advisee_nims:
        p = get_profile(nim)
        if p is None:
            baris.append(f"- NIM {nim} (data transkrip belum tersedia)")
        else:
            m = p["mahasiswa"]
            baris.append(f"- {m.get('nama')} (NIM {nim}), {m.get('prodi')}")
    return f"Jumlah mahasiswa bimbingan: {len(advisee_nims)}\n" + "\n".join(baris)


def _nim_disebut(question: str, advisee_nims: list[str]) -> list[str]:
    """Mahasiswa bimbingan yang disebut di pertanyaan, lewat NIM atau sebagian namanya."""
    q = question.lower()
    hasil = []
    for nim in advisee_nims:
        p = get_profile(nim)
        nama = (p["mahasiswa"].get("nama") or "").lower() if p else ""
        potongan_nama = [b for b in nama.split() if len(b) >= 4]
        if nim in q or any(b in q for b in potongan_nama):
            hasil.append(nim)
    return hasil


def _siapkan(question, embedder, index, chunks, top_k, groq_client, groq_model, bm25, role, nim,
             advisee_nims, reranker, history):
    """Tahap retrieval + penyusunan data. Mengembalikan (jawaban_langsung, None, None, []) bila tak perlu LLM,
    atau (None, question_for_llm, kwargs_data_untuk_groq, relevant_chunks)."""
    advisee_nims = advisee_nims or []
    if role == "mahasiswa":
        visible_nims = [nim] if nim else []
    elif role == "civitas_akademika":
        visible_nims = advisee_nims
    else:
        visible_nims = []

    # A student's profile (added below) already covers their transcript, and
    # the boosted transcript chunks would push regulations out of the top_k.
    # Only retrieve transcript chunks for students with no profile.
    allowed_nims = [n for n in visible_nims if get_profile(n) is None]

    # Pra-proses: klasifikasi intent + tulis-ulang/pecah pertanyaan (1 panggilan LLM).
    analysis = analyze_question(groq_client, groq_model, question, history=history)
    if analysis["intent"] != "regulasi":
        return analysis["jawaban"], None, None, []

    # Pertanyaan lanjutan ("kalau S2?") dijadikan mandiri agar retrieval tidak kehilangan konteks.
    pertanyaan_cari = analysis.get("mandiri") or question
    relevant_chunks, analysis = retrieve_with_rewrite(
        pertanyaan_cari, embedder, index, chunks, top_k, groq_client, groq_model,
        bm25=bm25, role=role, allowed_nims=allowed_nims,
        reranker=reranker, rerank_candidates=RERANK_CANDIDATES, analysis=analysis)

    data_akademik, daftar_bimbingan = "", ""
    data_bimbingan, data_pemantauan = [], []

    if role == "mahasiswa":
        data_akademik = blok_prompt(nim) or ""
        pemantauan = blok_pemantauan(nim)
        if pemantauan:
            data_pemantauan.append(pemantauan)
    elif role == "civitas_akademika" and advisee_nims:
        daftar_bimbingan = _daftar_bimbingan(advisee_nims)
        for advisee_nim in advisee_nims:
            profil = blok_prompt(advisee_nim, max_baris=30)
            if profil:
                data_bimbingan.append(profil)
        # Mahasiswa yang disebut di pertanyaan mendapat data pemantauan lengkap;
        # jika tidak ada yang disebut, semua mahasiswa bimbingan dalam versi ringkas.
        disebut = _nim_disebut(pertanyaan_cari, advisee_nims)
        for advisee_nim in (disebut or advisee_nims):
            pemantauan = (blok_pemantauan(advisee_nim) if disebut
                          else blok_pemantauan(advisee_nim, maks_logbook=3, maks_item=5))
            if pemantauan:
                data_pemantauan.append(pemantauan)

    if not (relevant_chunks or data_akademik or data_bimbingan or data_pemantauan):
        return "Saya tidak menemukan informasi tersebut dalam dokumen yang tersedia.", None, None, []

    # Beri tahu LLM padanan istilah baku agar pertanyaan tidak baku tetap terpahami.
    question_for_llm = pertanyaan_cari
    if analysis["queries"]:
        question_for_llm += "\n\n(Padanan istilah baku peraturan: " + "; ".join(analysis["queries"]) + ")"
    data = dict(
        data_akademik=data_akademik,
        daftar_bimbingan=daftar_bimbingan,
        data_bimbingan="\n\n".join(data_bimbingan),
        data_pemantauan="\n\n".join(data_pemantauan),
    )
    return None, question_for_llm, data, relevant_chunks


def rag_query(question: str, embedder, index, chunks, top_k: int, groq_client, groq_model, bm25=None, role=None,
              nim=None, advisee_nims=None, reranker=None, history=None):
    """
    End-to-end RAG pipeline:
    1. Analyse the question (one LLM call): greetings / off-topic questions are
       answered directly; regulation questions get rewritten search queries.
    2. Retrieve relevant chunks using Hybrid Search over the original and rewritten
       queries, then rerank (filtered by role and by which students' personal
       data the asker may see).
    3. Add academic profiles and research monitoring data: the student's own
       (mahasiswa), or the advisees' (dosen / civitas_akademika).
    4. Generate answer using Groq.

    `history` (opsional): giliran percakapan sebelumnya [{"role","content"}].
    Returns: (answer_text, list_of_retrieved_chunks)
    """
    langsung, q_llm, data, relevan = _siapkan(question, embedder, index, chunks, top_k, groq_client, groq_model,
                                              bm25, role, nim, advisee_nims, reranker, history)
    if langsung is not None:
        return langsung, []
    return groq_answer(groq_client, groq_model, q_llm, relevan, history=history, **data), relevan


def rag_query_stream(question: str, embedder, index, chunks, top_k: int, groq_client, groq_model, bm25=None,
                     role=None, nim=None, advisee_nims=None, reranker=None, history=None):
    """Seperti rag_query, tetapi jawaban berupa generator potongan teks (untuk streaming UI).
    Returns: (iterator_of_text, list_of_retrieved_chunks)."""
    langsung, q_llm, data, relevan = _siapkan(question, embedder, index, chunks, top_k, groq_client, groq_model,
                                              bm25, role, nim, advisee_nims, reranker, history)
    if langsung is not None:
        return iter([langsung]), []
    return groq_answer_stream(groq_client, groq_model, q_llm, relevan, history=history, **data), relevan
