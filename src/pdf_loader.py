import os
import re
from pypdf import PdfReader

# Baris daftar isi
DOT_LINE = re.compile(r"^.*\.{5,}.*$\n?", re.M)

# Salah baca OCR yang sering muncul pada PDF hasil scan
OCR_FIXES = {
    "jumal": "jurnal", "intemasional": "internasional", "keluamya": "keluarnya",
    "Kornisi": "Komisi", "1TB": "ITB", "W akil": "Wakil", "bi dang": "bidang",
    "Ketola": "Kelola", "Sasarnn": "Sasaran", "lll.": "III.", "DekanFIS": "Dekan F/S", "KomisiFIS": "Komisi F/S",
    "FIS": "F/S", "danIatau": "dan/atau",
}

def load_pdf_text(pdf_path: str) -> str:
    """
    Reads a single PDF file and extracts all text from it.
    Returns the full text as one string.
    """
    reader = PdfReader(pdf_path)

    pages = []
    for page in reader.pages:
        text = page.extract_text() or "" # Get text from each page
        text = DOT_LINE.sub("", text).strip() # Remove table of contents lines
        for wrong, right in OCR_FIXES.items(): # Fix common OCR errors
            text = text.replace(wrong, right)
        if text:
            pages.append(text)

    return "\n".join(pages) # Join all pages into a single string

def load_all_pdfs_from_folder(folder_path: str):
    """
    Returns list of dictionaries:
    [
      {"doc_name": "paper1.pdf", "text": "..."},
      {"doc_name": "paper2.pdf", "text": "..."}
    ]
    """
    pdfs = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, filename)
            text = load_pdf_text(full_path)
            if text.strip():
                pdfs.append({
                    "doc_name": filename, 
                    "text": text,
                    "source": filename # Store source
                })
    return pdfs
