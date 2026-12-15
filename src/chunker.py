import re
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

HEADING = re.compile(
    r"^[ \t]*(BAB\s*[IVX1]+\b.*|Pasal\s+\d+\b.*"
    r"|(?:[IVX]+|1{1,3})\s*\.\s*\d+(?:\.\d+)*\.?\s+[A-Z].*)$",
    re.M,
    )

def _clean_heading(heading: str) -> str:
    """Fixes OCR-damaged headings, e.g. "11.1" -> "II.1", "BABV" -> "BAB V"."""
    heading = re.sub(r"^BAB\s*", "BAB ", heading.strip())
    heading = re.sub(r"^(1{1,3})(?=\s*\.)", lambda m: "I" * len(m.group(1)), heading)
    return re.sub(r"^([IVX]+)\s*\.\s*", r"\1.", heading)

MAX_PREFIX = 150  # batas panjang label heading di awal chunk

def chunk_sections(text: str, chunk_size: int, overlap: int):
    """
    Splits a document per BAB/subbab/Pasal, and starts every chunk with its
    heading so that retrieval and citations know which section it came from.
    """
    parts = HEADING.split(text)
    chunks = chunk_text(parts[0], chunk_size, overlap) if parts[0].strip() else []
    bab = ""
    for i in range(1, len(parts) - 1, 2):
        heading, body = _clean_heading(parts[i]), parts[i + 1]
        if heading.startswith("BAB"):
            bab = heading
            prefix = heading
        else:
            prefix = f"{bab} | {heading}" if bab else heading
        prefix = prefix[:MAX_PREFIX]

        if not body.strip():
            continue

        body_size = chunk_size - len(prefix) - 1
        body_overlap = min(overlap, body_size // 3)
        for c in chunk_text(body, body_size, body_overlap):
            chunks.append(f"{prefix}\n{c}")
    return chunks

# Table-of-contents lines look like "PASAL 8 SKEMA ........ 18": a long run of
# dots followed by a page number. Form fields ("Nama: ........") have no page
# number, so they are not matched.
_TOC_LINE = re.compile(r"\.{8,}\s*\d{1,3}\b")
_DOT_LEADER = re.compile(r"\.{5,}")

def is_toc_chunk(text: str) -> bool:
    """True if the chunk is (part of) a table of contents, which only repeats
    article titles and would outrank the real article text in search."""
    return bool(_TOC_LINE.search(text))

def strip_dot_leaders(text: str) -> str:
    """Replaces long runs of dots (leader lines / blank form fields) with a space."""
    return _DOT_LEADER.sub(" ", text)

@lru_cache(maxsize=None)
def _splitter(chunk_size: int, overlap: int) -> RecursiveCharacterTextSplitter:
    """One splitter per (size, overlap): chunk_sections calls chunk_text once per section."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )

def chunk_text(text: str, chunk_size: int, overlap: int):
    """
    Splits a long text into smaller overlapping pieces using RecursiveCharacterTextSplitter.
    This respects paragraph and sentence boundaries better than simple splitting.
    """
    return _splitter(chunk_size, overlap).split_text(text)
