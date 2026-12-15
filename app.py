"""
Streamlit UI for the RAG chatbot.
"""
import os
import json
import base64
import streamlit as st
from dotenv import load_dotenv
from groq import APIStatusError
load_dotenv()

from src.config import FAISS_INDEX_PATH, CHUNKS_PATH, TOP_K, EMBED_MODEL_NAME, RERANKER_MODEL_NAME, GROQ_MODEL, BASE_DIR
from src.vector_store import load_vector_db
from src.embedder import get_embedder
from src.reranker import get_reranker
from src.groq_llm import get_groq_client
from src.rag_chain import rag_query
from src.mhs_store import get_profile
from src.mhs_tampilan import render_student_profile
from src.monitoring_tampilan import render_pemantauan
import streamlit_authenticator as stauth
from streamlit_authenticator.utilities.exceptions import LoginError

st.set_page_config(page_title="S3 ITB Curriculum Assistant", layout="wide")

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
def load_rag_components():
    index, bm25, chunks = load_vector_db(FAISS_INDEX_PATH, CHUNKS_PATH)
    embedder = get_embedder(EMBED_MODEL_NAME)
    groq_client = get_groq_client()
    reranker = get_reranker(RERANKER_MODEL_NAME)
    return index, bm25, chunks, embedder, groq_client, reranker


# --- Load & validate registered users (mahasiswa / civitas akademika) ---
USERS_PATH = os.path.join(BASE_DIR, "users.json")
cookie_key = os.getenv("COOKIE_KEY")

if not cookie_key:
    st.error("Missing required .env variable: COOKIE_KEY. See README for setup.")
    st.stop()
if len(cookie_key) < 32:
    st.error("COOKIE_KEY in .env must be at least 32 characters long.")
    st.stop()

if not os.path.exists(USERS_PATH):
    st.error(f"{USERS_PATH} not found. Copy users.example.json to users.json and fill in accounts.")
    st.stop()

try:
    with open(USERS_PATH, "r", encoding="utf-8") as f:
        app_users = json.load(f)
except json.JSONDecodeError as e:
    st.error(f"users.json is not valid JSON: {e}")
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
        authenticator.login()
    except LoginError:
        authenticator.cookie_controller.delete_cookie()
        st.warning("Sesi ini sudah berakhir. Silakan masuk kembali.")
        st.rerun()
    auth_status = st.session_state.get("authentication_status")

    if auth_status is False:
        st.error("Username/Password anda salah. Silakan coba lagi.")
    elif auth_status is None:
        st.warning("Please enter your username and password")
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
    st.session_state.messages = []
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
    render_pemantauan(nim, get_profile(nim), pengguna, nim_diizinkan=nim_diizinkan)

def _label_mahasiswa(nim):
    p = get_profile(nim)
    return f"{p['mahasiswa'].get('nama')} ({nim})" if p else f"{nim} (data belum tersedia)"

def render_chat(role, nim, bimbingan):
    st.title("Curriculum Assistant untuk Informasi Akademik Program Doktor ITB")
    st.caption("Silakan ajukan pertanyaan mengenai peraturan akademik dan persyaratan Program Doktor (S3) di ITB!")

    with st.spinner("Loading AI Chat Assistant..."):
        index, bm25, chunks, embedder, groq_client, reranker = load_rag_components()

    st.session_state.setdefault("messages", [])

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input("Silakan ajukan pertanyaan..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer, sources = rag_query(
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
                    )
                except APIStatusError as e:
                    if e.status_code in (413, 429):
                        answer = ("Maaf, batas penggunaan layanan AI sedang tercapai. "
                                  "Tunggu sekitar satu menit, lalu kirim ulang pertanyaanmu.")
                    else:
                        answer = f"Maaf, terjadi kesalahan pada layanan AI (kode {e.status_code})."
                    sources = []
                st.write(answer)

                if sources:
                    with st.expander("View Sources"):
                        for chunk in sources:
                            source = chunk.get("source", chunk["doc_name"])
                            st.markdown(f"- **{source}**")
                            st.caption(chunk["text"][:200] + "...")
                            st.divider()

        st.session_state.messages.append({"role": "assistant", "content": answer})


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
        if st.session_state.guest_mode:
            if st.button("Keluar dari Mode Guest"):
                st.session_state.guest_mode = False
                st.rerun()
        else:
            authenticator.logout("Keluar", "sidebar")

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