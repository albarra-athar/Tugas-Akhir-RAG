"""
Simple Streamlit UI for the RAG chatbot.
"""
import os
import json
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from src.config import FAISS_INDEX_PATH, CHUNKS_PATH, TOP_K, EMBED_MODEL_NAME, RERANKER_MODEL_NAME, GROQ_MODEL, BASE_DIR
from src.vector_store import load_vector_db
from src.embedder import get_embedder
from src.reranker import get_reranker
from src.groq_llm import get_groq_client
from src.rag_chain import rag_query
from src.mhs_store import get_profile
from src.mhs_tampilan import render_student_profile
import streamlit_authenticator as stauth
from streamlit_authenticator.utilities.exceptions import LoginError

st.set_page_config(page_title="S3 ITB Curriculum Assistant", layout="centered")

ROLE_LABELS = {
    "civitas_akademika": "Civitas Akademika",
    "mahasiswa": "Mahasiswa",
    "guest": "Guest",
}

# --- Load & validate registered users (mahasiswa / civitas akademika) ---
# Accounts live in users.json (a JSON array), not .env, so they're easy to
# manage without touching secrets. See users.example.json for the format.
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
# Dosen (civitas_akademika) only: list of advisee NIMs they're allowed to see.
username_to_bimbingan = {u["username"]: [str(n) for n in u.get("bimbingan", [])] for u in app_users}

authenticator = stauth.Authenticate(
    credentials,
    cookie_name="iba_chatbot_cookie",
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
    try:
        authenticator.login()
    except LoginError:
        # Stale login cookie from a previous run (e.g. an account or
        # COOKIE_KEY that no longer exists). Drop it and ask for a fresh login.
        authenticator.cookie_controller.delete_cookie()
        st.warning("Your session expired or is no longer valid. Please log in again.")
        st.rerun()
    auth_status = st.session_state.get("authentication_status")

    if auth_status is False:
        st.error("Username/password is incorrect")
    elif auth_status is None:
        st.warning("Please enter your username and password")
        st.divider()
        st.caption("Not a student or staff member?")
        if st.button("Continue as Guest"):
            st.session_state.guest_mode = True
            st.rerun()
    elif auth_status:
        user_name = st.session_state.get("name")
        user_role = username_to_role.get(st.session_state.get("username"))
        user_nim = username_to_nim.get(st.session_state.get("username"))
        if user_role == "civitas_akademika":
            user_bimbingan = username_to_bimbingan.get(st.session_state.get("username"), [])

# Chat history lives in session_state, which persists across logout/login
# in the same browser session. Without this check, logging out and a
# different person logging back in (e.g. on a shared computer) would still
# show the previous person's chat - including anything sensitive like
# transcript answers. Reset it whenever the logged-in identity changes.
if user_role == "guest":
    identity_key = "guest"
elif user_role is not None:
    identity_key = f"user:{st.session_state.get('username')}"
else:
    identity_key = None

if identity_key is not None and st.session_state.get("_chat_identity") != identity_key:
    st.session_state.messages = []
    st.session_state["_chat_identity"] = identity_key

# --- Chat interface (only once we know who's asking) ---
if user_role is not None:
    with st.sidebar:
        if st.session_state.guest_mode:
            if st.button("Exit Guest Mode"):
                st.session_state.guest_mode = False
                st.rerun()
        else:
            authenticator.logout("Logout", "sidebar")

    st.write(f"Welcome, {user_name} ({ROLE_LABELS[user_role]})")

    if user_role == "mahasiswa":
        with st.expander("📊 Profil Akademik"):
            render_student_profile(get_profile(user_nim))
    elif user_role == "civitas_akademika" and user_bimbingan:
        with st.expander(f"👥 Mahasiswa Bimbingan ({len(user_bimbingan)})"):
            def _label(nim):
                p = get_profile(nim)
                return f"{p['mahasiswa'].get('nama')} ({nim})" if p else f"{nim} (data belum tersedia)"
            selected_nim = st.selectbox("Pilih mahasiswa", user_bimbingan, format_func=_label)
            render_student_profile(get_profile(selected_nim))

    st.title("Chatbot Informasi Akademik Program Doktor ITB")
    st.caption("Silakan ajukan pertanyaan mengenai peraturan akademik dan persyaratan Program Doktor (S3) di ITB!")

    # Load resources once (cached)
    @st.cache_resource
    def load_rag_components():
        index, bm25, chunks = load_vector_db(FAISS_INDEX_PATH, CHUNKS_PATH)
        embedder = get_embedder(EMBED_MODEL_NAME)
        groq_client = get_groq_client()
        reranker = get_reranker(RERANKER_MODEL_NAME)
        return index, bm25, chunks, embedder, groq_client, reranker

    # Load components
    with st.spinner("Loading AI system..."):
        index, bm25, chunks, embedder, groq_client, reranker = load_rag_components()

    # Chat interface
    st.session_state.setdefault("messages", [])

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # User input
    if prompt := st.chat_input("Ask about admissions, deadlines, or fees..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = rag_query(
                    question=prompt,
                    embedder=embedder,
                    index=index,
                    chunks=chunks,
                    top_k=TOP_K,
                    groq_client=groq_client,
                    groq_model=GROQ_MODEL,
                    bm25=bm25,
                    role=user_role,
                    nim=user_nim,
                    advisee_nims=user_bimbingan,
                    reranker=reranker,
                )
                st.write(answer)

                with st.expander("View Sources"):
                    for chunk in sources:
                        source = chunk.get("source", chunk["doc_name"])
                        st.markdown(f"- **{source}**")
                        st.caption(chunk["text"][:200] + "...")
                        st.divider()

        # Add assistant message to history
        st.session_state.messages.append({"role": "assistant", "content": answer})
