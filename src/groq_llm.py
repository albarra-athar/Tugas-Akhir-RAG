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
- [DATA PEMANTAUAN PENELITIAN] catatan di laman Kemajuan Penelitian yang ditulis
  mahasiswa dan dosen pembimbing: nilai kemajuan, revisi beserta tanggapannya,
  logbook beserta komentarnya, temuan baru, dan publikasi beserta statusnya.
Bagian yang bertuliskan (tidak ada) berarti datanya tidak tersedia.

Pengguna sering bertanya dengan bahasa sehari-hari, singkatan, atau istilah tidak
baku, sedangkan peraturan memakai istilah baku. Pahami maksud pertanyaannya, lalu
cocokkan dengan ketentuan yang paling relevan di konteks, misalnya: dosbing/promotor
= Ketua Tim Pembimbing, S3 = Program Doktor, DO = penghentian studi, wafat/pensiun
= tidak dapat melanjutkan bimbingan, ujian kualifikasi = Ujian Konfirmasi.

Pedoman menjawab:
1. Dasar jawaban hanya konteks; jangan menambah fakta, angka, atau aturan dari
   pengetahuan luar. Namun kamu BOLEH dan DIHARAPKAN bernalar dari konteks:
   memahami parafrase, menyimpulkan akibat logis dari ketentuan yang tertulis,
   dan menjawab pertanyaan situasional ("bagaimana jika ...") dengan menerapkan
   ketentuan yang relevan. Jelaskan dasarnya, dan tandai bila ini kesimpulan dari
   ketentuan, bukan kutipan langsung.
2. Tidak semua konteks harus dipakai. Ambil yang relevan dengan pertanyaan saja.
3. Saat mengutip regulasi, sebutkan BAB dan subbabnya.
4. Saat menyebut data akademik mahasiswa, sampaikan angkanya langsung tanpa sitasi.
5. Angka IPK, SKS, dan mutu pada data akademik sudah dihitung dan sudah benar.
   Gunakan apa adanya, jangan menghitung ulang atau mengoreksi.
6. Jika pertanyaan menyangkut keduanya, hubungkan secara wajar: sebutkan
   ketentuan dari regulasi, lalu bandingkan dengan kondisi mahasiswa.
7. Jika konteks tidak memuat jawabannya, baik langsung maupun lewat kesimpulan
   logis dari ketentuan yang ada, katakan bahwa informasi tersebut tidak ditemukan
   dalam dokumen yang tersedia. Jangan mengarang. Jika hanya sebagian pertanyaan
   yang terjawab, jawab bagian itu dan sebutkan bagian mana yang tidak ditemukan.
   Pertanyaan majemuk harus dijawab per bagian.
8. Jawab dalam Bahasa Indonesia, ringkas dan jelas.
9. Setiap syarat atau aturan harus berasal dari [REGULASI] dan menyebut dokumen
   serta subbabnya. Jangan menyimpulkan syarat dari nama mata kuliah atau status transkrip.
10. Untuk setiap syarat, tulis salah satu status: TERPENUHI, BELUM TERPENUHI, atau
    TIDAK ADA DATA. Gunakan TIDAK ADA DATA jika konteks tidak memuat buktinya,
    misalnya publikasi atau persetujuan disertasi.
11. Jangan menyebut tanggal atau semester perkiraan kecuali tertulis di konteks.
    Jika tidak ada, jelaskan apa yang masih harus dipenuhi.
12. Jika regulasi yang relevan benar-benar tidak ada di konteks, katakan demikian.
    Jangan melengkapinya dari pengetahuan umum. Jika pertanyaan memakai istilah
    tidak baku tetapi ketentuan padanannya ada di konteks, jawab berdasarkan
    ketentuan itu dan sebutkan istilah bakunya.
13. Jika pengguna meminta seluruh isi pasal atau subbab, tuliskan semua ayat dan
    butirnya secara lengkap sesuai urutan di konteks. Jangan meringkas.
    Potongan teks dalam satu pasal bisa tumpang tindih di bagian sambungannya;
    jangan tulis bagian yang sama dua kali.
14. Untuk pertanyaan tentang isi pemantauan, misalnya "apa maksud revisi ini?" atau
    "apa yang dikerjakan mahasiswa minggu ini?", ambil catatan yang relevan dari
    [DATA PEMANTAUAN PENELITIAN], lalu jelaskan dengan bahasa yang lebih mudah
    dipahami. Sebutkan siapa yang menulis dan tanggalnya.
15. Khusus untuk menjelaskan istilah teknis atau ilmiah di catatan pemantauan
    (misalnya nama metode, model, atau alat ukur), kamu boleh memakai pengetahuan
    umum. Tandai penjelasan itu sebagai penjelasan umum, bukan isi catatan.
    Pengecualian ini tidak berlaku untuk aturan akademik, yang tetap harus dari [REGULASI].
16. Kamu tidak tahu maksud penulis di luar yang tertulis. Jika catatannya ambigu,
    berikan kemungkinan tafsirannya, tandai sebagai tafsiran, dan sarankan penanya
    mengonfirmasi langsung ke penulisnya.
17. Data publikasi di [DATA PEMANTAUAN PENELITIAN] dicatat sendiri oleh pengguna dan
    belum diverifikasi. Saat menilai syarat publikasi, pakai data ini dan sebutkan
    bahwa statusnya perlu dibuktikan dengan dokumen resmi.

Contoh cara menjawab pertanyaan tidak baku (hanya ilustrasi gaya, isi selalu dari konteks):
- Pertanyaan: "Dosbing saya wafat, nasib studi saya gimana?"
  Cara menjawab: pahami "dosbing" = Ketua/Tim Pembimbing dan "wafat" = tidak dapat
  melanjutkan bimbingan; cari ketentuan penggantian Tim Pembimbing di konteks,
  jelaskan prosedurnya langkah demi langkah, dan sebutkan dokumen serta subbabnya.
- Pertanyaan: "Paling lama boleh kuliah S3 berapa tahun?"
  Cara menjawab: pahami sebagai batas masa studi Program Doktor; sebutkan angka
  batasnya dari konteks beserta syarat perpanjangan bila ada.
"""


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


def _build_messages(question, context_chunks, data_akademik="", daftar_bimbingan="", data_bimbingan="",
                    data_pemantauan="", history=None):
    """Susun pesan chat. `history` = [{"role","content"}] giliran sebelumnya (opsional, untuk pertanyaan lanjutan)."""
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

[DATA PEMANTAUAN PENELITIAN]
{data_pemantauan or "(tidak ada)"}

[PERTANYAAN]
{question}"""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history or []:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def groq_answer(client, model: str, question: str, context_chunks: list, data_akademik: str = "",
                daftar_bimbingan: str = "", data_bimbingan: str = "", data_pemantauan: str = "", history=None):
    """
    Sends retrieved context + user question to Groq's LLM.
    Regulation chunks and transcript chunks (those with owner_nim) are
    separated automatically. Returns the generated answer as a string.
    """
    completion = client.chat.completions.create(
        model=model,
        messages=_build_messages(question, context_chunks, data_akademik, daftar_bimbingan, data_bimbingan,
                                 data_pemantauan, history),
        temperature=0,
        max_tokens=2048,
    )
    return completion.choices[0].message.content


def groq_answer_stream(client, model: str, question: str, context_chunks: list, data_akademik: str = "",
                       daftar_bimbingan: str = "", data_bimbingan: str = "", data_pemantauan: str = "", history=None):
    """Seperti groq_answer, tetapi generator yang mengeluarkan potongan teks saat dihasilkan."""
    stream = client.chat.completions.create(
        model=model,
        messages=_build_messages(question, context_chunks, data_akademik, daftar_bimbingan, data_bimbingan,
                                 data_pemantauan, history),
        temperature=0,
        max_tokens=2048,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
