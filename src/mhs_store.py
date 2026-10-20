"""Memuat profil mahasiswa yang sudah dibangun dari CSV."""
import json
from pathlib import Path

from src.config import STUDENT_PROFILE_DIR


def get_profile(nim: str | None) -> dict | None:
    if not nim:
        return None
    path = Path(STUDENT_PROFILE_DIR) / f"{nim}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
