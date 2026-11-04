import os
from groq import Groq
import json


def get_groq_client():
    """
    Creates a Groq API client using the API key from .env file.
    Call this once at startup and reuse the client.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in .env")
    return Groq(api_key=api_key)


SYSTEM_PROMPT = """Kamu adalah asisten akademik Program Doktor STEI ITB.

Konteks yang diberikan dapat berisi beberapa jenis sumber:
- [REGULASI] kutipan dokumen peraturan akademik dan panduan program doktor
- [DATA AKADEMIK MAHASISWA] transkrip dan ringkasan akademik penanya (mahasiswa)
- [DAFTAR MAHASISWA BIMBINGAN] daftar mahasiswa yang dibimbing penanya (dosen)
- [DATA MAHASISWA BIMBINGAN] transkrip dan ringkasan akademik salah satu
  mahasiswa bimbingan penanya. Jika penanya menanyakan mahasiswa tertentu,
  cocokkan berdasarkan nama atau NIM.
Bagian yang bertuliskan (tidak ada) berarti datanya tidak tersedia.

Pedoman menjawab:
1. Gunakan hanya informasi dari konteks. Jangan menambah dari pengetahuan luar.
2. Tidak semua konteks harus dipakai. Ambil yang relevan dengan pertanyaan saja.
3. Saat mengutip regulasi, sebutkan BAB dan subbabnya.
4. Saat menyebut data akademik mahasiswa, sampaikan angkanya langsung tanpa sitasi.
5. Angka IPK, SKS, dan mutu pada data akademik sudah dihitung dan sudah benar.
   Gunakan apa adanya, jangan menghitung ulang atau mengoreksi.
6. Jika pertanyaan menyangkut keduanya, hubungkan secara wajar: sebutkan
   ketentuan dari regulasi, lalu bandingkan dengan kondisi mahasiswa.
7. Jika informasi tidak ada dalam konteks, katakan bahwa informasi tersebut
   tidak ditemukan dalam dokumen yang tersedia. Jangan mengarang.
8. Jawab dalam Bahasa Indonesia, ringkas dan jelas.
9. Setiap syarat atau aturan harus berasal dari [REGULASI] dan menyebut dokumen
   serta subbabnya. Jangan menyimpulkan syarat dari nama mata kuliah atau status transkrip.
10. Untuk setiap syarat, tulis salah satu status: TERPENUHI, BELUM TERPENUHI, atau
    TIDAK ADA DATA. Gunakan TIDAK ADA DATA jika konteks tidak memuat buktinya,
    misalnya publikasi atau persetujuan disertasi.
11. Jangan menyebut tanggal atau semester perkiraan kecuali tertulis di konteks.
    Jika tidak ada, jelaskan apa yang masih harus dipenuhi.
12. Jika regulasi yang relevan tidak ada di konteks, katakan demikian.
    Jangan melengkapinya dari pengetahuan umum.
13. Jika pengguna meminta seluruh isi pasal atau subbab, tuliskan semua ayat dan
    butirnya secara lengkap sesuai urutan di konteks. Jangan meringkas.
    Potongan teks dalam satu pasal bisa tumpang tindih di bagian sambungannya;
    jangan tulis bagian yang sama dua kali.
    """

# In order to be more autonomous, the LLM can be asked to rewrite the query to be more specifiC
''' GRADE_PROMPT = """Kamu menilai apakah potongan regulasi cukup untuk menjawab pertanyaan.
Balas HANYA dalam JSON: {"cukup": true atau false, "kueri_baru": "..."}
Jika tidak cukup, isi kueri_baru dengan kueri pencarian baru yang memakai istilah resmi
regulasi program doktor ITB dan berbeda dari kueri sebelumnya.
Jika cukup, isi kueri_baru dengan string kosong."""


def grade_context(client, question, chunks, model="llama-3.1-8b-instant"):
    """Asks a small LLM whether the retrieved regulation chunks can answer the question."""
    preview = "\n\n".join(
        c["text"][:400] for c in chunks if not c.get("owner_nim")
    )[:6000]
    try:
        r = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=120,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": GRADE_PROMPT},
                {"role": "user", "content": f"PERTANYAAN:\n{question}\n\nPOTONGAN:\n{preview}"},
            ],
        )
        data = json.loads(r.choices[0].message.content)
        return bool(data.get("cukup")), str(data.get("kueri_baru", "")).strip()
    except Exception:
        return True, ""
'''

def agentic_retrieve(client, question, retrieve_fn, max_rounds=2, max_chunks=30):
    """
    Corrective RAG loop: rewrite -> retrieve -> grade -> (re-query) -> merge.
    retrieve_fn takes a query string and returns a list of chunk dicts.
    """
    query = rewrite_query(client, question)
    chunks = retrieve_fn(query)
    print(f"[agent] putaran 1 | kueri: {query}")

    for i in range(max_rounds):
        cukup, new_q = grade_context(client, question, chunks)
        if cukup or not new_q:
            print(f"[agent] konteks cukup setelah {i + 1} putaran")
            break
        print(f"[agent] putaran {i + 2} | kueri baru: {new_q}")
        seen = {c.get("id") for c in chunks}
        chunks += [c for c in retrieve_fn(new_q) if c.get("id") not in seen]

    return chunks[:max_chunks]

def _format_chunks(chunks: list) -> str:
    """Formats chunks as '[doc_name]\\ntext' blocks. Accepts dicts or plain strings."""
    if not chunks:
        return "(tidak ada)"
    parts = []
    for c in chunks:
        if isinstance(c, dict):
            parts.append(f"[{c.get('doc_name', 'tanpa nama')}]\n{c.get('text', '')}")
        else:
            parts.append(str(c))
    return "\n\n".join(parts)


def groq_answer(
    client,
    model: str,
    question: str,
    context_chunks: list,
    data_akademik: str = "",
    daftar_bimbingan: str = "",
    data_bimbingan: str = "",
):
    """
    Sends retrieved context + user question to Groq's LLM.
    Regulation chunks and transcript chunks (those with owner_nim) are
    separated automatically. Returns the generated answer as a string.
    """
    context_chunks = context_chunks or []
    regulasi_chunks = [
        c for c in context_chunks
        if not (isinstance(c, dict) and c.get("owner_nim"))
    ]
    transkrip_chunks = [
        c for c in context_chunks
        if isinstance(c, dict) and c.get("owner_nim")
    ]

    if not data_akademik and transkrip_chunks:
        data_akademik = _format_chunks(transkrip_chunks)

    user_prompt = f"""[REGULASI]
{_format_chunks(regulasi_chunks)}

[DATA AKADEMIK MAHASISWA]
{data_akademik or "(tidak ada)"}

[DAFTAR MAHASISWA BIMBINGAN]
{daftar_bimbingan or "(tidak ada)"}

[DATA MAHASISWA BIMBINGAN]
{data_bimbingan or "(tidak ada)"}

[PERTANYAAN]
{question}"""

    completion = client.chat.completions.create(
        model=model,  # "llama-3.3-70b-versatile"
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=4096,
    )
    return completion.choices[0].message.content
