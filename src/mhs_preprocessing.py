"""Preprocessing transkrip -> profil mahasiswa (dict/JSON + teks ringkas untuk LLM)."""
import json
from pathlib import Path
import pandas as pd

from src.mhs_clean import load_transcript

GRADE_POINTS = {"A": 4.0, "AB": 3.5, "B": 3.0, "BC": 2.5, "C": 2.0, "D": 1.0, "E": 0.0}
GRADE_STATUS = {"P": "lulus", "F": "tidak_lulus", "T": "tunda", "E": "tidak_lulus", "D": "lulus"}


def _status(nilai):
    if nilai is None or pd.isna(nilai):
        return "berjalan"
    if nilai in GRADE_STATUS:
        return GRADE_STATUS[nilai]
    if nilai in GRADE_POINTS:
        return "lulus"
    return "tidak_dikenal"


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["periode"] = df["tahun"].astype(str) + "/" + df["semester"].astype(str)
    df["bobot"] = df["nilai"].map(GRADE_POINTS)
    df["status"] = df["nilai"].map(_status)
    df["mutu"] = df["bobot"] * df["sks"]
    df = df.sort_values(["tahun", "semester", "no"])
    df["percobaan_ke"] = df.groupby("kode").cumcount() + 1
    return df.reset_index(drop=True)


def _ip(frame: pd.DataFrame):
    graded = frame[frame["bobot"].notna()]
    sks = int(graded["sks"].sum())
    return (round(float(graded["mutu"].sum()) / sks, 2) if sks else None), sks


def build_profile(meta: dict, df: pd.DataFrame) -> dict:
    df = preprocess(df)
    transkrip = df[df["masuk_transkrip"]]
    ipk, sks_berbobot = _ip(transkrip)

    per_semester = []
    for periode, grp in df.groupby("periode", sort=False):
        ips, sks_ips = _ip(grp[grp["masuk_transkrip"]])
        per_semester.append({"periode": periode, "sks_diambil": int(grp["sks"].sum()),
                             "sks_berbobot": sks_ips, "ips": ips, "jumlah_mk": len(grp)})

    terakhir = df.groupby("kode").tail(1)
    mengulang = (df.groupby(["kode", "mata_kuliah"]).size()
                 .reset_index(name="jumlah_ambil").query("jumlah_ambil > 1"))

    return {
        "mahasiswa": meta,
        "ringkasan": {
            "ipk": ipk,
            "sks_berbobot": sks_berbobot,
            "sks_lulus": int(transkrip[transkrip["status"] == "lulus"]["sks"].sum()),
            "jumlah_mk_transkrip": int(transkrip["kode"].nunique()),
            "semester_aktif": df["periode"].nunique(),
            "periode_terakhir": df["periode"].iloc[-1],
        },
        "distribusi_nilai": transkrip["nilai"].value_counts().to_dict(),
        "per_semester": per_semester,
        "sedang_diambil": terakhir[terakhir["status"] == "berjalan"][
            ["kode", "mata_kuliah", "sks"]].to_dict("records"),
        "belum_tuntas": terakhir[terakhir["status"].isin(["tunda", "tidak_lulus"])][
            ["kode", "mata_kuliah", "sks", "nilai", "periode"]].to_dict("records"),
        "mengulang": mengulang.to_dict("records"),
        "riwayat": df[["periode", "kode", "mata_kuliah", "sks", "nilai", "bobot",
                       "status", "masuk_transkrip", "percobaan_ke"]]
                   .astype(object).where(df.notna(), None).to_dict("records"),
    }


def profile_to_text(p: dict) -> str:
    m, r = p["mahasiswa"], p["ringkasan"]
    lines = [
        f"Profil mahasiswa: {m.get('nama')} (NIM {m.get('nim')}), {m.get('prodi')}.",
        f"IPK {r['ipk']} dari {r['sks_berbobot']} SKS berbobot; SKS lulus {r['sks_lulus']}; "
        f"{r['semester_aktif']} semester tercatat, terakhir {r['periode_terakhir']}.",
        "IPS per semester: " + ", ".join(
            f"{s['periode']}={s['ips'] if s['ips'] is not None else '-'}" for s in p["per_semester"]),
    ]
    if p["sedang_diambil"]:
        lines.append("Sedang diambil: " + ", ".join(
            f"{x['kode']} {x['mata_kuliah']} ({x['sks']} SKS)" for x in p["sedang_diambil"]))
    if p["mengulang"]:
        lines.append("MK yang pernah diulang: " + ", ".join(
            f"{x['kode']} {x['mata_kuliah']} ({x['jumlah_ambil']}x)" for x in p["mengulang"]))
    return "\n".join(lines)


def build_all(input_dir, output_dir) -> list[dict]:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    profiles = []
    for f in sorted(input_dir.glob("*.csv")):
        if f.name.startswith("~$"):   
            continue
        try:
            prof = build_profile(*load_transcript(f))
        except Exception as e:
            print(f"[SKIP] {f.name}: {e}")
            continue
        nim = prof["mahasiswa"].get("nim", f.stem)
        (output_dir / f"{nim}.json").write_text(
            json.dumps(prof, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        profiles.append(prof)
        print(f"[OK] {f.name} -> {nim}.json (IPK {prof['ringkasan']['ipk']})")
    return profiles


def load_profile(nim: str, output_dir) -> dict | None:
    path = Path(output_dir) / f"{nim}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None