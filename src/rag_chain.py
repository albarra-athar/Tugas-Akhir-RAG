from src.retriever import retrieve_top_k
from src.groq_llm import groq_answer
from src.mhs_tools import blok_prompt


def rag_query(question: str, embedder, index, chunks, top_k: int, groq_client, groq_model, bm25=None, role=None, nim=None):
    """
    End-to-end RAG pipeline:
    1. Retrieve relevant chunks using Hybrid Search (filtered by role/nim, if given).
    2. Add the logged-in student's own academic profile (mahasiswa only).
    3. Generate answer using Groq.

    Returns: (answer_text, list_of_retrieved_chunks)
    """
    relevant_chunks = retrieve_top_k(question, embedder, index, chunks, top_k, bm25=bm25, role=role, nim=nim)
    context_texts = [f"[REGULASI]\n{c['text']}" for c in relevant_chunks]

    # Only a student sees their own profile; guests and staff never get one.
    if role == "mahasiswa":
        profil = blok_prompt(nim)
        if profil:
            context_texts.append(f"[DATA AKADEMIK MAHASISWA]\n{profil}")

    if not context_texts:
        return "Saya tidak menemukan informasi tersebut dalam dokumen yang tersedia.", []

    answer = groq_answer(groq_client, groq_model, question, context_texts)
    return answer, relevant_chunks

'''
relevant_chunks = retrieve_top_k(question, embedder, index, chunks, top_k, bm25=bm25, role=role, nim=nim)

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