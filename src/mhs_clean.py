"""Membaca file transkrip csv dan menghasilkan (metadata, DataFrame bersih)."""
import csv
from pathlib import Path
import pandas as pd

COLUMN_MAP = {
    "NO": "no", "TAHUN": "tahun", "SEMESTER": "semester", "SEMKUR": "semkur",
    "NO URUT KUR": "no_urut_kur", "KODE": "kode", "MATA KULIAH": "mata_kuliah",
    "SKS": "sks", "NILAI": "nilai", "MASUK TRANSKRIP": "masuk_transkrip",
}

META_KEYS = {"NIM": "nim", "Nama": "nama", "Fakultas": "fakultas", "Program Studi": "prodi"}


def _find_header_row(raw: pd.DataFrame) -> int:
    for idx, row in raw.iterrows():
        values = {str(v).strip().upper() for v in row if pd.notna(v)}
        if {"KODE", "MATA KULIAH"} <= values:
            return idx
    raise ValueError("Header tabel (KODE / MATA KULIAH) tidak ditemukan")


def _parse_metadata(raw: pd.DataFrame, header_row: int) -> dict:
    meta = {}
    for val in raw.iloc[:header_row, 0].dropna():
        text = str(val).strip()
        if ":" not in text:
            continue
        label, value = text.split(":", 1)
        key = META_KEYS.get(label.strip())
        if key:
            meta[key] = value.strip()
    return meta

def _read_raw_csv(path: Path) -> pd.DataFrame:
    """Baca CSV mentah. Delimiter (, ; tab) dideteksi otomatis, baris pendek di-pad."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        dialect = csv.Sniffer().sniff(f.read(4096), delimiters=",;\t")
        f.seek(0)
        rows = list(csv.reader(f, dialect))
    width = max(len(r) for r in rows)
    rows = [r + [None] * (width - len(r)) for r in rows]
    return pd.DataFrame(rows, dtype=object).replace({"": None})

def load_transcript(path: str | Path) -> tuple[dict, pd.DataFrame]:
    path = Path(path)
    raw = _read_raw_csv(path)

    header_row = _find_header_row(raw)
    meta = _parse_metadata(raw, header_row)
    meta["source_file"] = path.name

    df = raw.iloc[header_row + 1:].copy()
    df.columns = [str(c).strip().upper() for c in raw.iloc[header_row]]
    df = df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]
    df = df.dropna(subset=["kode", "mata_kuliah"], how="all")

    for col in ["no", "tahun", "semester", "semkur", "no_urut_kur", "sks"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["kode"] = df["kode"].astype(str).str.strip().str.upper()
    df["mata_kuliah"] = df["mata_kuliah"].astype(str).str.strip()
    df["nilai"] = df["nilai"].map(lambda v: str(v).strip().upper() if pd.notna(v) else None)
    df["masuk_transkrip"] = df["masuk_transkrip"].map(
        lambda v: pd.notna(v) and str(v).strip().upper() == "X"
    )
    return meta, df.reset_index(drop=True)