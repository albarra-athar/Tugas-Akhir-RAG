import os

# Project root (folder containing this src/ package), so paths below work
# regardless of the current working directory the script is run from.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path of folder containing data
DATA_DIR = os.path.join(BASE_DIR, "data")

# Local Vector DB paths
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vectordb")
FAISS_INDEX_PATH = os.path.join(VECTOR_DB_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(VECTOR_DB_DIR, "chunks.json")

# Chunking
CHUNK_SIZE = 900 #characters per chunk about 150 to 200 words,
                # because the used embed model max seq length is 256 tokens
CHUNK_OVERLAP = 150 #characters overlap between chunks, calculated to 10-20% of chunk size


# Retrieval
TOP_K = 7

# Embeddings. Multilingual: documents and questions are in Indonesian, which the
# English-only all-MiniLM-L6-v2 matches poorly. Changing this requires
# re-running build_index.py (vectors from different models can't be mixed).
EMBED_MODEL_NAME = "BAAI/bge-m3"
# Sebelumnya: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" (batas 128 token,
# lemah untuk parafrase). bge-m3: multibahasa, konteks panjang. Index lama ada di
# _backup_vectordb_minilm/.

# Reranker (cross-encoder): kandidat hasil hybrid diurutkan ulang terhadap pertanyaan.
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
RERANK_CANDIDATES = 20   # jumlah kandidat yang direranking, lalu diambil TOP_K teratas

# Groq model
GROQ_MODEL = "openai/gpt-oss-120b"

# Roles
ROLES = ["guest", "mahasiswa", "civitas_akademika"]

# Per-document access control: maps a document filename (doc_name, as stored
# during indexing) to the list of roles allowed to see chunks from it.
# A document not listed here defaults to DEFAULT_DOCUMENT_ROLES (open to all),
# except .xlsx transcripts which default to DEFAULT_TRANSCRIPT_ROLES (logged-in
# users only - guests never see personal student data).
DOCUMENT_ACCESS = {
    # "some-internal-only-file.pdf": ["civitas_akademika"],
}
DEFAULT_DOCUMENT_ROLES = ROLES
DEFAULT_TRANSCRIPT_ROLES = ["mahasiswa", "civitas_akademika"]


def get_allowed_roles(doc_name: str) -> list[str]:
    """Returns the roles allowed to access chunks from the given document."""
    if doc_name in DOCUMENT_ACCESS:
        return DOCUMENT_ACCESS[doc_name]
    if doc_name.lower().endswith(".xlsx"):
        return DEFAULT_TRANSCRIPT_ROLES
    return DEFAULT_DOCUMENT_ROLES

#BUILD PROFILE FOR MAHASISWA
STUDENT_DATA_DIR = os.path.join(DATA_DIR, "mahasiswa")          # input: transkrip CSV
STUDENT_PROFILE_DIR = os.path.join(VECTOR_DB_DIR, "mahasiswa")  # output: profil JSON

# Pemantauan penelitian (logbook, revisi, temuan, publikasi) per mahasiswa
MONITORING_DIR = os.path.join(DATA_DIR, "pemantauan")