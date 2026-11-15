"""Memvalidasi golden dataset terhadap vectordb/chunks.json.

Setiap entri `evidence` adalah daftar grup; satu grup = frasa-frasa yang
semuanya harus muncul dalam SATU chunk. Chunk yang cocok dianggap "relevan".
Karena dicocokkan lewat teks (bukan chunk id), dataset tetap valid setelah
index dibangun ulang.

Jalankan: python eval/validate_golden.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def main() -> int:
    chunks = json.loads((ROOT / "vectordb" / "chunks.json").read_text(encoding="utf-8"))
    texts = [norm(c["text"]) for c in chunks]
    golden = json.loads((ROOT / "eval" / "golden_dataset.json").read_text(encoding="utf-8"))

    problems = 0
    for item in golden:
        if not item["answerable"]:
            continue
        for group in item["evidence"]:
            hits = [i for i, t in enumerate(texts) if all(norm(p) in t for p in group)]
            if not hits:
                print(f"[GAGAL] {item['id']}: tidak ada chunk memuat {group}")
                problems += 1
            elif len(hits) > 3:
                print(f"[LONGGAR] {item['id']}: frasa terlalu umum ({len(hits)} chunk) {group}")

    answerable = sum(1 for g in golden if g["answerable"])
    print(f"\n{len(golden)} entri ({answerable} answerable, {len(golden) - answerable} out-of-scope)")
    print("Semua bukti ditemukan." if not problems else f"{problems} grup bukti bermasalah.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
