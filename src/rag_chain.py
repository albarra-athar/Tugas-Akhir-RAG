from src.retriever import retrieve_top_k
from src.groq_llm import groq_answer
from src.mhs_store import get_profile
from src.mhs_tools import blok_prompt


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


def rag_query(question: str, embedder, index, chunks, top_k: int, groq_client, groq_model, bm25=None, role=None, nim=None, advisee_nims=None):
    """
    End-to-end RAG pipeline:
    1. Retrieve relevant chunks using Hybrid Search (filtered by role and by
       which students' personal data the asker may see).
    2. Add academic profiles: the student's own (mahasiswa), or every
       advisee's (dosen / civitas_akademika).
    3. Generate answer using Groq.

    Returns: (answer_text, list_of_retrieved_chunks)
    """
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

    relevant_chunks = retrieve_top_k(question, embedder, index, chunks, top_k, bm25=bm25, role=role, allowed_nims=allowed_nims)
    context_texts = [f"[REGULASI]\n{c['text']}" for c in relevant_chunks]

    if role == "mahasiswa":
        profil = blok_prompt(nim)
        if profil:
            context_texts.append(f"[DATA AKADEMIK MAHASISWA]\n{profil}")
    elif role == "civitas_akademika" and advisee_nims:
        context_texts.append(f"[DAFTAR MAHASISWA BIMBINGAN]\n{_daftar_bimbingan(advisee_nims)}")
        for advisee_nim in advisee_nims:
            profil = blok_prompt(advisee_nim, max_baris=30)
            if profil:
                context_texts.append(f"[DATA MAHASISWA BIMBINGAN]\n{profil}")

    if not context_texts:
        return "Saya tidak menemukan informasi tersebut dalam dokumen yang tersedia.", []

    answer = groq_answer(groq_client, groq_model, question, context_texts)
    return answer, relevant_chunks
