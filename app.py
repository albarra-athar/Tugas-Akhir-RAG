"""
Streamlit UI for the RAG chatbot.
"""
import os
import json
import base64
import html
import re
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from groq import APIStatusError
load_dotenv()

from src.config import FAISS_INDEX_PATH, CHUNKS_PATH, TOP_K, EMBED_MODEL_NAME, RERANKER_MODEL_NAME, GROQ_MODEL, BASE_DIR
from src.vector_store import load_vector_db
from src.embedder import get_embedder
from src.reranker import get_reranker
from src.groq_llm import get_groq_client
from src.rag_chain import rag_query_stream
from src.mhs_store import get_profile
from src.mhs_tampilan import render_student_profile
from src.monitoring_tampilan import render_pemantauan
from src.penyimpanan_github import PenyimpananGagal
import streamlit_authenticator as stauth
from streamlit_authenticator.utilities.exceptions import LoginError

st.set_page_config(page_title="Asisten Akademik S3 ITB", page_icon="🎓", layout="wide")

ROLE_LABELS = {
    "civitas_akademika": "Civitas Akademika",
    "mahasiswa": "Mahasiswa",
    "guest": "Guest",
}

# --- Gambar latar ---
# Simpan gambar di folder assets/ (sejajar dengan app.py).
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
LOGIN_BG_PATH = os.path.join(ASSETS_DIR, "bg_login.jpg")  # foto gedung ITB
APP_BG_PATH = os.path.join(ASSETS_DIR, "bg_app.jpg")      # latar pilihan sendiri setelah masuk

# --- Nama halaman di menu sidebar ---
def reset_chat():
    """Kosongkan percakapan beserta state tombol umpan balik yang menempel padanya."""
    st.session_state.messages = []
    for k in [k for k in st.session_state if str(k).startswith("fb_")]:
        del st.session_state[k]


LOGIN_FIELDS = {"Form name": "Masuk", "Username": "Username", "Password": "Kata sandi", "Login": "Masuk"}

PAGE_CHAT = "💬 Chat"
PAGE_PROFIL_SAYA = "📊 Profil Saya"
PAGE_PROFIL_BIMBINGAN = "👥 Profil Mahasiswa Bimbingan"
PAGE_KEMAJUAN = "🧭 Kemajuan Penelitian"


@st.cache_data
def _load_image_b64(path, mtime):
    # mtime ikut jadi kunci cache, jadi kalau gambar diganti, cache ikut diperbarui.
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# Warna kartu: (tema, gaya) -> (latar kartu, garis tepi, latar kotak metrik)
CARD_STYLES = {
    ("dark", "netral"): ("rgba(14, 17, 23, 0.85)", "rgba(255, 255, 255, 0.10)", "rgba(255, 255, 255, 0.05)"),
    ("dark", "biru"): ("rgba(16, 37, 66, 0.88)", "rgba(173, 216, 255, 0.25)", "rgba(173, 216, 255, 0.10)"),
    ("light", "netral"): ("rgba(255, 255, 255, 0.90)", "rgba(0, 0, 0, 0.08)", "rgba(0, 0, 0, 0.03)"),
    ("light", "biru"): ("rgba(240, 248, 255, 0.93)", "rgba(30, 90, 160, 0.20)", "rgba(30, 90, 160, 0.07)"),
}


def set_background(path, overlay_opacity=0.0, pakai_kartu=False):
    """
    Pasang gambar latar untuk seluruh halaman.
    pakai_kartu=True  -> konten dibungkus kartu putih di tengah (untuk halaman masuk).
    pakai_kartu=False -> tanpa kartu, konten menyatu dengan latar dan selebar layar.
    """
    if not os.path.exists(path):
        return
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp"}.get(ext, "jpeg")
    b64 = _load_image_b64(path, os.path.getmtime(path))

    if pakai_kartu:
        container_css = """
            background: rgba(255, 255, 255, 0.90);
            border: 1px solid rgba(30, 90, 160, 0.15);
            border-radius: 16px;
            max-width: 720px;
            padding: 2.5rem 2.5rem 3rem 2.5rem;
            margin: 3rem auto 6rem auto;
            backdrop-filter: blur(6px);
            -webkit-backdrop-filter: blur(6px);
        """
    else:
        container_css = """
            background: transparent;
            max-width: 100%;
            padding: 3rem 4rem 6rem 4rem;
        """

    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image:
                linear-gradient(rgba(0,0,0,{overlay_opacity}), rgba(0,0,0,{overlay_opacity})),
                url("data:image/{mime};base64,{b64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stBottom"] > div {{ background: transparent; }}

        .block-container, [data-testid="stMainBlockContainer"] {{
            {container_css}
        }}

        h1, h2, h3 {{ color: #0F2A4A; }}

        [data-testid="stMetric"] {{
            background: rgba(255, 255, 255, 0.60);
            border: 1px solid rgba(30, 90, 160, 0.20);
            border-radius: 12px;
            padding: 0.75rem 1rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

@st.cache_resource
def pastikan_profil_mahasiswa():
    """vectordb/ tidak ikut ke GitHub; bangun profil JSON dari CSV transkrip bila belum ada."""
    from src.config import STUDENT_DATA_DIR, STUDENT_PROFILE_DIR
    ada = os.path.isdir(STUDENT_PROFILE_DIR) and any(f.endswith(".json") for f in os.listdir(STUDENT_PROFILE_DIR))
    if not ada and os.path.isdir(STUDENT_DATA_DIR):
        from src.mhs_preprocessing import build_all
        build_all(STUDENT_DATA_DIR, STUDENT_PROFILE_DIR)


pastikan_profil_mahasiswa()


@st.cache_resource
def load_rag_components():
    index, bm25, chunks = load_vector_db(FAISS_INDEX_PATH, CHUNKS_PATH)
    embedder = get_embedder(EMBED_MODEL_NAME)
    groq_client = get_groq_client()
    reranker = get_reranker(RERANKER_MODEL_NAME)
    return index, bm25, chunks, embedder, groq_client, reranker


# --- Load & validate registered users (mahasiswa / civitas akademika) ---
# Lokal: users.json. Deploy (Streamlit Cloud): bagian [[users]] di Secrets, karena users.json
# tidak ikut ke GitHub. Lihat users.example.json untuk bentuk datanya.
USERS_PATH = os.path.join(BASE_DIR, "users.json")


def _secret(nama):
    """Nilai dari Secrets Streamlit; None bila tidak ada secrets.toml / kuncinya."""
    try:
        return st.secrets[nama]
    except Exception:  # noqa: BLE001 - tidak ada secrets.toml saat jalan lokal
        return None


cookie_key = os.getenv("COOKIE_KEY") or _secret("COOKIE_KEY")

if not cookie_key:
    st.error("Missing required variable: COOKIE_KEY (.env lokal atau Secrets). See README for setup.")
    st.stop()
if len(cookie_key) < 32:
    st.error("COOKIE_KEY must be at least 32 characters long.")
    st.stop()

if os.path.exists(USERS_PATH):
    try:
        with open(USERS_PATH, "r", encoding="utf-8") as f:
            app_users = json.load(f)
    except json.JSONDecodeError as e:
        st.error(f"users.json is not valid JSON: {e}")
        st.stop()
elif _secret("users"):
    app_users = [json.loads(json.dumps(dict(u), default=list)) for u in _secret("users")]
else:
    st.error("Akun pengguna tidak ditemukan: buat users.json (lihat users.example.json) "
             "atau isi [[users]] di Secrets.")
    st.stop()

invalid_roles = sorted({u.get("role") for u in app_users if u.get("role") not in ("mahasiswa", "civitas_akademika")})
if invalid_roles:
    st.error(f"users.json has invalid role(s): {invalid_roles}. Allowed: mahasiswa, civitas_akademika.")
    st.stop()

credentials = {
    "usernames": {
        u["username"]: {"name": u["name"], "password": u["password"]}
        for u in app_users
    }
}
username_to_role = {u["username"]: u["role"] for u in app_users}
username_to_nim = {u["username"]: u["nim"] for u in app_users if u.get("nim")}
username_to_bimbingan = {u["username"]: [str(n) for n in u.get("bimbingan", [])] for u in app_users}

authenticator = stauth.Authenticate(
    credentials,
    cookie_name="itb_chatbot_cookie",
    cookie_key=cookie_key,
    cookie_expiry_days=7,
)

# --- Determine identity: logged-in user, guest, or not yet decided ---
if "guest_mode" not in st.session_state:
    st.session_state.guest_mode = False

user_role = None
user_name = None
user_nim = None
user_bimbingan = []

if st.session_state.guest_mode:
    user_role = "guest"
    user_name = "Guest"
else:
    # Judul di atas form masuk. Dihapus lagi setelah berhasil masuk.
    login_header = st.empty()
    with login_header.container():
        st.title("Chatbot Informasi Akademik Program Doktor (S3) ITB")
        st.caption("Silakan masuk untuk melanjutkan.")

    try:
        authenticator.login(fields=LOGIN_FIELDS)
    except LoginError:
        authenticator.cookie_controller.delete_cookie()
        st.warning("Sesi ini sudah berakhir. Silakan masuk kembali.")
        st.rerun()
    auth_status = st.session_state.get("authentication_status")

    if auth_status is False:
        st.error("Username/Password anda salah. Silakan coba lagi.")
    elif auth_status is None:
        st.info("Masukkan username dan kata sandi Anda.")
        st.divider()
        st.caption("Bukan mahasiswa atau staf?")
        if st.button("Lanjutkan sebagai Guest"):
            st.session_state.guest_mode = True
            st.rerun()
    elif auth_status:
        login_header.empty()
        user_name = st.session_state.get("name")
        user_role = username_to_role.get(st.session_state.get("username"))
        user_nim = username_to_nim.get(st.session_state.get("username"))
        if user_role == "civitas_akademika":
            user_bimbingan = username_to_bimbingan.get(st.session_state.get("username"), [])

# --- Pasang latar sesuai kondisi: belum masuk atau sudah masuk ---
if user_role is None:
    set_background(LOGIN_BG_PATH, overlay_opacity=0.35, pakai_kartu=True)
else:
    set_background(APP_BG_PATH, overlay_opacity=0.0, pakai_kartu=False)

# Reset riwayat chat dan pilihan menu setiap kali identitas pengguna berganti,
# supaya orang berikutnya di komputer yang sama tidak melihat data orang sebelumnya.
if user_role == "guest":
    identity_key = "guest"
elif user_role is not None:
    identity_key = f"user:{st.session_state.get('username')}"
else:
    identity_key = None

if identity_key is not None and st.session_state.get("_chat_identity") != identity_key:
    reset_chat()
    st.session_state.pop("nav_page", None)
    st.session_state.pop("nim_bimbingan", None)
    st.session_state["_chat_identity"] = identity_key


# --- Halaman-halaman ---
def render_profil_saya(nim):
    st.title("📊 Profil Akademik Saya")
    render_student_profile(get_profile(nim))

def render_profil_bimbingan(nim):
    st.title("👥 Profil Mahasiswa Bimbingan")
    if nim is None:
        st.info("Belum ada mahasiswa bimbingan yang terdaftar untuk akun ini.")
        return
    render_student_profile(get_profile(nim))

def render_kemajuan(nim, pengguna, nim_diizinkan):
    st.title("🧭 Kemajuan Penelitian")
    if nim is None:
        st.info("Belum ada mahasiswa yang bisa ditampilkan untuk akun ini.")
        return
    try:
        render_pemantauan(nim, get_profile(nim), pengguna, nim_diizinkan=nim_diizinkan)
    except PenyimpananGagal as e:  # pesan ini disusun sendiri (tanpa token), aman ditampilkan
        st.error(f"Data tidak dapat disimpan: {e}")

def _label_mahasiswa(nim):
    p = get_profile(nim)
    return f"{p['mahasiswa'].get('nama')} ({nim})" if p else f"{nim} (data belum tersedia)"

FEEDBACK_PATH = os.path.join(BASE_DIR, "logs", "feedback.jsonl")
MAKS_RIWAYAT = 6  # jumlah pesan terakhir yang dikirim sebagai konteks pertanyaan lanjutan
_JUDUL = re.compile(r"^(BAB\s+[IVX]+.*|Pasal\s+\d+.*|[IVX]+\.\d+.*)$", re.I)

# Contoh pertanyaan per peran, ditampilkan saat percakapan masih kosong.
CONTOH_PERTANYAAN = {
    "guest": [
        "Apa syarat kelulusan Program Doktor?",
        "Berapa lama maksimal masa studi S3?",
        "Bagaimana ketentuan ujian kualifikasi?",
    ],
    "mahasiswa": [
        "Berapa SKS yang sudah saya lulus?",
        "Apa syarat mengikuti sidang tertutup?",
        "Berapa lama maksimal masa studi S3?",
    ],
    "civitas_akademika": [
        "Siapa saja mahasiswa bimbingan saya?",
        "Apa tugas promotor dalam Program Doktor?",
        "Bagaimana ketentuan ujian kualifikasi?",
    ],
}

CHAT_CSS = """
<style>
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(30, 90, 160, 0.15);
    border-radius: 16px; padding: 0.85rem 1.1rem;
    box-shadow: 0 4px 16px rgba(15, 42, 74, 0.08);
}
[data-testid="stChatInput"] {border-radius: 16px; box-shadow: 0 6px 22px rgba(15, 42, 74, 0.15);}
[data-testid="stExpander"] {border-radius: 12px; background: rgba(255, 255, 255, 0.55);}
.stButton > button {border-radius: 12px; transition: all .18s ease;}
.stButton > button:hover {transform: translateY(-2px); box-shadow: 0 6px 16px rgba(30, 90, 160, 0.25);}
.src-item {border-left: 3px solid #1E5AA0; padding: 0.15rem 0.7rem; margin: 0.5rem 0;}
</style>
"""


def judul_bagian(teks: str) -> str:
    """Judul BAB/Pasal/subbab dari baris pertama chunk (chunker menaruh heading di awal), atau ''."""
    baris = teks.strip().split("\n", 1)[0].strip()
    return baris[:120] if _JUDUL.match(baris) else ""


def simpan_umpan_balik(idx: int):
    """Catat 👍/👎 ke logs/feedback.jsonl (tanpa nama/NIM pengguna, hanya peran)."""
    nilai = st.session_state.get(f"fb_{idx}")
    pesan = st.session_state.get("messages", [])
    if nilai is None or idx >= len(pesan):
        return
    try:
        os.makedirs(os.path.dirname(FEEDBACK_PATH), exist_ok=True)
        with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "waktu": datetime.now().isoformat(timespec="seconds"),
                "peran": st.session_state.get("_chat_identity", "").split(":")[0],
                "pertanyaan": pesan[idx - 1]["content"] if idx > 0 else "",
                "jawaban": pesan[idx]["content"],
                "nilai": "bagus" if nilai == 1 else "buruk",
            }, ensure_ascii=False) + "\n")
        st.toast("Terima kasih atas umpan baliknya!", icon="🙏")
    except OSError:
        pass


def tampilkan_sumber(sources: list[dict]):
    """Daftar sumber ringkas: dokumen yang sama digabung, lengkap dengan judul BAB/Pasal."""
    if not sources:
        return
    gabung: dict[str, list[dict]] = {}
    for item in sources:
        gabung.setdefault(item["source"], []).append(item)
    with st.expander(f"📚 Sumber ({len(gabung)} dokumen)"):
        for nama, items in gabung.items():
            bagian = list(dict.fromkeys(j for j in (judul_bagian(i["text"]) for i in items) if j))
            daftar = "".join(f"<li>{html.escape(j)}</li>" for j in bagian[:6])
            st.markdown(
                f'<div class="src-item"><b>{html.escape(nama)}</b>'
                + (f"<ul style='margin:0.2rem 0'>{daftar}</ul>" if daftar else "")
                + "</div>",
                unsafe_allow_html=True,
            )
            with st.popover("Lihat kutipan"):
                st.caption(items[0]["text"][:600])


def render_chat(role, nim, bimbingan):
    st.markdown(CHAT_CSS, unsafe_allow_html=True)
    st.title("Curriculum Assistant untuk Informasi Akademik Program Doktor ITB")
    st.caption("Silakan ajukan pertanyaan mengenai peraturan akademik dan persyaratan Program Doktor (S3) di ITB!")

    with st.spinner("Loading AI Chat Assistant..."):
        index, bm25, chunks, embedder, groq_client, reranker = load_rag_components()

    st.session_state.setdefault("messages", [])

    # Percakapan kosong: tampilkan contoh pertanyaan yang bisa diklik.
    prompt = None
    if not st.session_state.messages:
        st.markdown("**Coba tanyakan:**")
        for i, contoh in enumerate(CONTOH_PERTANYAAN[role]):
            if st.button(contoh, key=f"contoh_{i}", width="stretch"):
                prompt = contoh

    # Riwayat percakapan (sumber ikut disimpan sehingga tidak hilang saat dirender ulang)
    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"], avatar="🧑‍🎓" if message["role"] == "user" else "🎓"):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                tampilkan_sumber(message.get("sources", []))
                st.feedback("thumbs", key=f"fb_{idx}", on_change=simpan_umpan_balik, args=(idx,))

    prompt = st.chat_input("Silakan ajukan pertanyaan...") or prompt
    if not prompt:
        return

    # Riwayat sebelum pertanyaan ini, dipakai untuk memahami pertanyaan lanjutan.
    riwayat = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages][-MAKS_RIWAYAT:]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🎓"):
        sumber = []
        try:
            with st.spinner("Mencari di dokumen peraturan..."):
                aliran, sources = rag_query_stream(
                    question=prompt,
                    embedder=embedder,
                    index=index,
                    chunks=chunks,
                    top_k=TOP_K,
                    groq_client=groq_client,
                    groq_model=GROQ_MODEL,
                    bm25=bm25,
                    role=role,
                    nim=nim,
                    advisee_nims=bimbingan,
                    reranker=reranker,
                    history=riwayat,
                )
            answer = st.write_stream(aliran)  # teks tampil saat dihasilkan model
            sumber = [{"source": c.get("source", c["doc_name"]), "text": c["text"]} for c in sources]
        except APIStatusError as e:
            if e.status_code in (413, 429):
                answer = ("Maaf, batas penggunaan layanan AI sedang tercapai. "
                          "Tunggu sekitar satu menit, lalu kirim ulang pertanyaanmu.")
            else:
                answer = f"Maaf, terjadi kesalahan pada layanan AI (kode {e.status_code})."
            st.markdown(answer)
        except Exception as e:  # noqa: BLE001 - gangguan lain (jaringan, dll.)
            answer = ("Maaf, terjadi gangguan saat memproses pertanyaan Anda. "
                      "Silakan coba lagi sebentar lagi.")
            st.markdown(answer)
            st.toast(type(e).__name__, icon="⚠️")
        tampilkan_sumber(sumber)

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sumber})
        idx = len(st.session_state.messages) - 1
        st.feedback("thumbs", key=f"fb_{idx}", on_change=simpan_umpan_balik, args=(idx,))


# --- Sidebar menu + routing halaman (hanya setelah identitas diketahui) ---
# --- Sidebar menu + routing halaman (hanya setelah identitas diketahui) ---
if user_role is not None:
    if user_role == "mahasiswa":
        pages = [PAGE_KEMAJUAN, PAGE_PROFIL_SAYA, PAGE_CHAT]
    elif user_role == "civitas_akademika":
        pages = [PAGE_KEMAJUAN, PAGE_PROFIL_BIMBINGAN, PAGE_CHAT]
    else:  # guest hanya bisa chat
        pages = [PAGE_CHAT]

    pengguna = {"username": st.session_state.get("username"), "nama": user_name, "peran": user_role}
    nim_terpilih = None

    with st.sidebar:
        st.markdown(f"### {user_name}")
        st.caption(ROLE_LABELS[user_role])
        st.divider()

        if len(pages) > 1:
            current_page = st.radio("Menu", pages, key="nav_page")
        else:
            current_page = pages[0]

        # Dosen memilih mahasiswa sekali di sidebar; dipakai bersama oleh
        # halaman Kemajuan Penelitian dan Profil Mahasiswa Bimbingan.
        if user_role == "civitas_akademika" and user_bimbingan and current_page != PAGE_CHAT:
            st.divider()
            nim_terpilih = st.selectbox(
                f"Mahasiswa bimbingan ({len(user_bimbingan)} orang)",
                user_bimbingan, format_func=_label_mahasiswa, key="nim_bimbingan",
            )

        st.divider()
        if current_page == PAGE_CHAT and st.button("🗑️ Hapus percakapan", width="stretch",
                                                    disabled=not st.session_state.get("messages")):
            reset_chat()
            st.rerun()
        if st.session_state.guest_mode:
            if st.button("Keluar dari Mode Guest", width="stretch"):
                st.session_state.guest_mode = False
                st.rerun()
        else:
            authenticator.logout("Keluar", "sidebar", use_container_width=True)
        st.divider()
        st.caption("Jawaban dibuat AI dari dokumen peraturan akademik. Selalu periksa sumber dan "
                   "konfirmasi hal penting ke pihak program studi.")

    if current_page == PAGE_KEMAJUAN:
        if user_role == "mahasiswa":
            render_kemajuan(user_nim, pengguna, nim_diizinkan=[user_nim] if user_nim else [])
        else:
            render_kemajuan(nim_terpilih, pengguna, nim_diizinkan=user_bimbingan)
    elif current_page == PAGE_PROFIL_SAYA:
        render_profil_saya(user_nim)
    elif current_page == PAGE_PROFIL_BIMBINGAN:
        render_profil_bimbingan(nim_terpilih)
    else:
        render_chat(user_role, user_nim, user_bimbingan)