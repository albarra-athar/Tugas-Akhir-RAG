"""Unggah data pemantauan lokal (data/pemantauan/*.json) ke branch data di GitHub.

Jalankan sekali dari laptop setelah GITHUB_TOKEN dan GITHUB_REPO tersedia (mis. di .env):
    python seed_pemantauan.py
"""
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src import penyimpanan_github as pg  # noqa: E402
from src.config import MONITORING_DIR  # noqa: E402

if __name__ == "__main__":
    if not pg.aktif():
        sys.exit("GITHUB_TOKEN dan GITHUB_REPO belum diatur (.env atau environment).")
    berkas = sorted(Path(MONITORING_DIR).glob("*.json"))
    if not berkas:
        sys.exit(f"Tidak ada file di {MONITORING_DIR}.")
    for f in berkas:
        pg.simpan(f.stem, json.loads(f.read_text(encoding="utf-8")))
        print(f"[OK] {f.name} -> branch '{pg._branch()}'")
