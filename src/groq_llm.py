import os
from groq import Groq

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
8. Jawab dalam Bahasa Indonesia, ringkas dan jelas."""

def groq_answer(client, model: str, question: str, context_chunks: list[str]):
    """
    Sends retrieved context + user question to Groq's LLM.
    Returns the generated answer as a string.
    """
    context_text = "\n\n---\n\n".join(context_chunks)

    system_prompt = (
        "You are a helpful assistant answering questions from a research paper.\n"
        "Use ONLY the provided context. If the answer is not in the context, say:\n"
        "'I could not find this in the provided paper context.'"
    )
    user_prompt = f"""[KONTEKS]
Context from paper:
{context_text}

Question:
{question}

Answer clearly:
"""
    completion = client.chat.completions.create(
        model=model,  # "llama-3.3-70b-versatile"
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,  # Low = more factual, less creative
    )

    return completion.choices[0].message.content
