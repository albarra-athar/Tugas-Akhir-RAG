"""Memuat profil mahasiswa yang sudah dibangun dari CSV."""
import json
from functools import lru_cache
from pathlib import Path

PROFILE_PATH = Path("vectordb/mahasiswa/33210001.json")

@lru_cache(maxsize=1)
def get_profile() -> dict | None:
    if not PROFILE_PATH.exists():
        return None
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))