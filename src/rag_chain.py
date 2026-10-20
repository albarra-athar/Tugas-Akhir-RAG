from src.retriever import retrieve_top_k
from src.groq_llm import groq_answer
from src.mhs_tools import blok_prompt

def rag_query(question: str, embedder, index, chunks, top_k: int, groq_client, groq_model, bm25=None, role=None):
    """
    End-to-end RAG pipeline:
    1. Retrieve relevant chunks using Hybrid Search (filtered by role, if given).
    2. Generate answer using Groq.

    Returns: (answer_text, list_of_retrieved_chunks)
    """

    # Retrieve relevant chunks
    relevant_chunks = retrieve_top_k(question, embedder, index, chunks, top_k, bm25=bm25, role=role)

    context_texts = [f"[REGULASI]\n{c['text']}" for c in relevant_chunks]

    profil = blok_prompt()
    if profil:
        context_texts.append(f"[DATA AKADEMIK MAHASISWA]\n{profil}")

    if not context_texts:
        return "Saya tidak menemukan informasi tersebut dalam dokumen yang tersedia.", []

    answer = groq_answer(groq_client, groq_model, question, context_texts)
    return answer, relevant_chunks

'''
    if not relevant_chunks:
        return "Tidak ada informasi terkait yang ditemukan dalam buku aturan.", []
    
    # Step 2: Extract text from chunk objects for the LLM
    context_texts = [f"[REGULASI]\n{c['text']}" for c in relevant_chunks]
    
    # Step 3: Send to LLM with context
    answer = groq_answer(groq_client, groq_model, question, context_texts)
    
    # Step 4: Return answer and context
    return answer, relevant_chunks

    # Section 5: profil mahasiswa selalu disertakan
    profil = blok_prompt()
    if profil:
        context_texts.append(f"[DATA AKADEMIK MAHASISWA]\n{profil}")

    if not context_texts:
        return "Saya tidak menemukan informasi tersebut dalam dokumen yang tersedia.", []

    answer = groq_answer(groq_client, groq_model, question, context_texts)
    return answer, relevant_chunks
'''