"""Perhitungan akademik dan pemformatan profil untuk konteks LLM."""
import pandas as pd

from src.mhs_store import get_profile


def _df(profile: dict) -> pd.DataFrame:
    """Ambil tabel transkrip dari profil. Sesuaikan nama key bila berbeda."""
    return pd.DataFrame(profile["transkrip"])


def ringkasan() -> dict | None:
    p = get_profile()
    if p is None:
        return None

    df = _df(p)
    lulus = df[df["status"] == "lulus"]
    total_sks = int(lulus["sks"].sum())
    ipk = round(float(lulus["mutu"].sum() / total_sks), 2) if total_sks else 0.0

    return {
        "nim": p.get("nim", ""),
        "nama": p.get("nama", ""),
        "prodi": p.get("prodi", ""),
        "fakultas": p.get("fakultas", ""),
        "total_sks_lulus": total_sks,
        "ipk": ipk,
        "mk_lulus": len(lulus),
        "mk_berjalan": int((df["status"] == "berjalan").sum()),
        "periode_terakhir": str(df["periode"].iloc[-1]) if len(df) else "-",
    }


def blok_prompt(max_baris: int = 50) -> str | None:
    """Teks profil yang disisipkan ke konteks LLM."""
    p = get_profile()
    if p is None:
        return None

    r = ringkasan()
    df = _df(p)

    kolom = [k for k in ["periode", "kode", "mata_kuliah", "sks", "nilai", "status"]
             if k in df.columns]
    tabel = df[kolom].head(max_baris).to_markdown(index=False)

    return (
        f"Nama: {r['nama']}\n"
        f"NIM: {r['nim']}\n"
        f"Program Studi: {r['prodi']}\n"
        f"Total SKS lulus: {r['total_sks_lulus']}\n"
        f"IPK kumulatif: {r['ipk']}\n"
        f"Mata kuliah lulus: {r['mk_lulus']}\n"
        f"Mata kuliah sedang berjalan: {r['mk_berjalan']}\n"
        f"Periode terakhir: {r['periode_terakhir']}\n\n"
        f"Rincian transkrip:\n{tabel}"
    )