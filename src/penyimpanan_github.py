"""Penyimpanan permanen data pemantauan di sebuah branch repo GitHub.

Kenapa: disk Streamlit Community Cloud bersifat sementara (hilang saat restart/deploy ulang).
Data per mahasiswa disimpan sebagai file JSON di branch khusus (bukan branch yang di-deploy),
sehingga commit data tidak memicu Streamlit me-restart aplikasi.

Aktif hanya bila variabel berikut ada (environment / Secrets Streamlit):
  GITHUB_TOKEN        token fine-grained dengan izin Contents: Read and write pada repo itu
  GITHUB_REPO         mis. "albarra-athar/Tugas-Akhir-RAG"
  GITHUB_DATA_BRANCH  (opsional) default "data-pemantauan"
Tanpa itu, monitoring_store memakai file lokal seperti biasa.
"""
import base64
import json
import os
import time

import requests

API = "https://api.github.com"
FOLDER = "pemantauan"
TTL_CACHE = 4.0  # detik; data dibaca bersama oleh mahasiswa dan dosen, jadi cache dibuat pendek

_cache: dict[str, tuple[float, dict | None, str | None]] = {}
_branch_siap = False


class PenyimpananGagal(RuntimeError):
    """Gagal membaca/menulis ke GitHub."""


def _detail(r) -> str:
    """Pesan dari GitHub (mis. 'Resource not accessible by personal access token'); tidak memuat token."""
    try:
        return f"{r.status_code} - {r.json().get('message', '')}".strip(" -")
    except Exception:  # noqa: BLE001
        return str(r.status_code)


def _secret(nama: str) -> str | None:
    nilai = os.getenv(nama)
    if nilai:
        return nilai
    try:  # Secrets Streamlit (lokal dengan secrets.toml); modul ini tidak wajib bergantung pada streamlit
        import streamlit as st
        return st.secrets.get(nama)
    except Exception:  # noqa: BLE001
        return None


def aktif() -> bool:
    return bool(_secret("GITHUB_TOKEN") and _secret("GITHUB_REPO"))


def _branch() -> str:
    return _secret("GITHUB_DATA_BRANCH") or "data-pemantauan"


def _req(metode: str, jalur: str, **kw):
    headers = {"Authorization": f"Bearer {_secret('GITHUB_TOKEN')}",
               "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    try:
        return requests.request(metode, f"{API}/repos/{_secret('GITHUB_REPO')}{jalur}",
                                headers=headers, timeout=20, **kw)
    except requests.RequestException as e:
        raise PenyimpananGagal(f"Tidak bisa menghubungi GitHub: {e}") from e


def _pastikan_branch():
    """Buat branch data (dari branch bawaan repo) bila belum ada."""
    global _branch_siap
    if _branch_siap:
        return
    if _req("GET", f"/branches/{_branch()}").status_code == 200:
        _branch_siap = True
        return
    repo = _req("GET", "")
    if repo.status_code != 200:
        raise PenyimpananGagal(f"Repo tidak bisa diakses (HTTP {_detail(repo)}). Cek GITHUB_TOKEN dan GITHUB_REPO di Secrets.")
    dasar = repo.json()["default_branch"]
    ref = _req("GET", f"/git/ref/heads/{dasar}")
    if ref.status_code != 200:
        raise PenyimpananGagal(f"Branch {dasar} tidak ditemukan (HTTP {_detail(ref)}).")
    buat = _req("POST", "/git/refs", json={"ref": f"refs/heads/{_branch()}", "sha": ref.json()["object"]["sha"]})
    if buat.status_code not in (201, 422):  # 422 = sudah ada (dibuat sesi lain bersamaan)
        raise PenyimpananGagal(f"Gagal membuat branch data (HTTP {_detail(buat)}). Token perlu izin Contents: Read and write pada repo ini.")
    _branch_siap = True


def _ambil_mentah(nim: str) -> tuple[dict | None, str | None]:
    r = _req("GET", f"/contents/{FOLDER}/{nim}.json", params={"ref": _branch()})
    if r.status_code == 404:
        return None, None
    if r.status_code != 200:
        raise PenyimpananGagal(f"Gagal membaca data {nim} (HTTP {_detail(r)}).")
    j = r.json()
    return json.loads(base64.b64decode(j["content"]).decode("utf-8")), j["sha"]


def ambil(nim: str) -> dict | None:
    """Data mahasiswa dari GitHub, atau None bila belum pernah disimpan."""
    sekarang = time.monotonic()
    hit = _cache.get(nim)
    if hit and sekarang - hit[0] < TTL_CACHE:
        return hit[1]
    data, sha = _ambil_mentah(nim) if _branch_ada() else (None, None)
    _cache[nim] = (sekarang, data, sha)
    return data


def _branch_ada() -> bool:
    """Bacaan tidak membuat branch; bila branch belum ada, datanya memang belum ada."""
    if _branch_siap:
        return True
    return _req("GET", f"/branches/{_branch()}").status_code == 200


def simpan(nim: str, data: dict):
    """Tulis (commit) data ke branch data. Mencoba ulang sekali bila sha bentrok (409/422)."""
    _pastikan_branch()
    isi = base64.b64encode(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")).decode()
    for percobaan in (1, 2):
        _, sha = _ambil_mentah(nim)  # sha terbaru; None untuk file baru
        body = {"message": f"pemantauan: perbarui {nim}", "content": isi, "branch": _branch()}
        if sha:
            body["sha"] = sha
        r = _req("PUT", f"/contents/{FOLDER}/{nim}.json", json=body)
        if r.status_code in (200, 201):
            _cache[nim] = (time.monotonic(), data, r.json()["content"]["sha"])
            return
        if r.status_code not in (409, 422) or percobaan == 2:
            raise PenyimpananGagal(f"Gagal menyimpan data {nim} ke GitHub (HTTP {_detail(r)}).")
