"""Pemformatan profil mahasiswa untuk konteks LLM."""
from src.mhs_preprocessing import profile_to_text
from src.mhs_store import get_profile


def blok_prompt(nim: str | None, max_baris: int = 50) -> str | None:
    """Teks profil yang disisipkan ke konteks LLM, atau None jika tidak ada."""
    p = get_profile(nim)
    if p is None:
        return None

    baris = [
        f"- {r['periode']} {r['kode']} {r['mata_kuliah']} ({r['sks']} SKS) "
        f"nilai {r['nilai'] or '-'} [{r['status']}]"
        for r in p["riwayat"][:max_baris]
    ]
    return profile_to_text(p) + "\n\nRincian transkrip:\n" + "\n".join(baris)
