import os
import re
import pandas as pd


def _extract_field(cell_value: str, label: str) -> str | None:
    """Extracts the value after 'Label:' in a cell like 'NIM: 33210001'."""
    match = re.match(rf"\s*{label}\s*:\s*(.+)", str(cell_value), re.IGNORECASE)
    return match.group(1).strip() if match else None


def load_transcript_xlsx(file_path: str) -> dict | None:
    """
    Reads a single student transcript (.xlsx) file in the IBA format:
    a few header rows with "NIM:", "Nama:", "Fakultas:", "Program Studi:",
    followed by a course table with a "MATA KULIAH" header row.

    Returns a dict: {"doc_name", "text", "source", "nim"} or None if the
    expected structure isn't found (so it's skipped rather than indexed
    incorrectly).
    """
    df = pd.read_excel(file_path, sheet_name=0, header=None)

    nim = nama = fakultas = prodi = None
    header_row_idx = None

    for i, row in df.iterrows():
        first_cell = row[0]
        if pd.isna(first_cell):
            continue
        if nim is None and (v := _extract_field(first_cell, "NIM")):
            nim = v
        elif nama is None and (v := _extract_field(first_cell, "Nama")):
            nama = v
        elif fakultas is None and (v := _extract_field(first_cell, "Fakultas")):
            fakultas = v
        elif prodi is None and (v := _extract_field(first_cell, "Program Studi")):
            prodi = v
        elif str(first_cell).strip().upper() == "NO" and "MATA KULIAH" in [str(c).strip().upper() for c in row]:
            header_row_idx = i
            break

    if nim is None or header_row_idx is None:
        return None

    columns = [str(c).strip() for c in df.iloc[header_row_idx]]
    table = df.iloc[header_row_idx + 1:].copy()
    table.columns = columns
    table = table.dropna(subset=["MATA KULIAH"])

    course_lines = []
    for _, row in table.iterrows():
        tahun = row.get("TAHUN", "")
        semester = row.get("SEMESTER", "")
        kode = row.get("KODE", "")
        mk = row.get("MATA KULIAH", "")
        sks = row.get("SKS", "")
        nilai = row.get("NILAI", "")
        course_lines.append(f"- [{tahun} Semester {semester}] {kode} {mk} ({sks} SKS) - Nilai: {nilai}")

    header_lines = [
        "Transkrip Mahasiswa",
        f"NIM: {nim}",
        f"Nama: {nama}",
        f"Fakultas: {fakultas}",
        f"Program Studi: {prodi}",
    ]
    text = "\n".join(header_lines + ["", "Daftar Mata Kuliah:"] + course_lines)
    doc_name = os.path.basename(file_path)

    return {
        "doc_name": doc_name,
        "text": text,
        "source": doc_name,
        "nim": nim,
        "header_lines": header_lines,
        "course_lines": course_lines,
    }


def chunk_transcript(doc: dict, rows_per_chunk: int = 10) -> list[str]:
    """
    Splits a transcript doc (from load_transcript_xlsx) into chunks of
    `rows_per_chunk` courses each, repeating the student identity header
    (NIM, Nama, Fakultas, Program Studi) in every chunk. This keeps each
    chunk self-contained (unlike generic text splitting, which would only
    keep the header in the first chunk) and short enough to embed well.
    """
    header = "\n".join(doc["header_lines"])
    course_lines = doc["course_lines"]

    if not course_lines:
        return [header]

    chunks = []
    for i in range(0, len(course_lines), rows_per_chunk):
        batch = course_lines[i:i + rows_per_chunk]
        chunks.append(header + "\n\nDaftar Mata Kuliah:\n" + "\n".join(batch))
    return chunks


def load_all_transcripts_from_folder(folder_path: str) -> list[dict]:
    """
    Returns a list of transcript dicts (see load_transcript_xlsx) for every
    .xlsx file in the given folder.
    """
    docs = []
    if not os.path.exists(folder_path):
        return docs

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".xlsx"):
            full_path = os.path.join(folder_path, filename)
            doc = load_transcript_xlsx(full_path)
            if doc:
                docs.append(doc)
            else:
                print(f"Skipped {filename}: doesn't match expected transcript format.")
    return docs
