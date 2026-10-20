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
TOP_K = 4

# Embeddings
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Groq model
GROQ_MODEL = "openai/gpt-oss-120b"

# Roles
ROLES = ["guest", "mahasiswa", "civitas_akademika"]

# Per-document access control: maps a document filename (doc_name, as stored
# during indexing) to the list of roles allowed to see chunks from it.
# A document not listed here defaults to DEFAULT_DOCUMENT_ROLES (open to all).
DOCUMENT_ACCESS = {
    # "some-internal-only-file.pdf": ["civitas_akademika"],
}
DEFAULT_DOCUMENT_ROLES = ROLES


def get_allowed_roles(doc_name: str) -> list[str]:
    """Returns the roles allowed to access chunks from the given document."""
    return DOCUMENT_ACCESS.get(doc_name, DEFAULT_DOCUMENT_ROLES)

#BUILD PROFILE FOR MAHASISWA
STUDENT_DATA_DIR = os.path.join(DATA_DIR, "mahasiswa")          # input: transkrip CSV
STUDENT_PROFILE_DIR = os.path.join(VECTOR_DB_DIR, "mahasiswa")  # output: profil JSON
