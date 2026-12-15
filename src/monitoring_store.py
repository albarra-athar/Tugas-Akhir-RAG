"""Penyimpanan data pemantauan penelitian per mahasiswa.

Satu file JSON per NIM di MONITORING_DIR. Mahasiswa dan dosen pembimbingnya
membaca dan menulis file yang sama, jadi keduanya selalu melihat data terbaru.
Setiap perubahan revisi, temuan, publikasi, dan kemajuan juga dicatat otomatis
ke logbook supaya riwayatnya bisa dipantau bersama.
"""
import json
import os
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src import penyimpanan_github
from src.config import MONITORING_DIR

_LOCK = threading.Lock()
_TZ = ZoneInfo("Asia/Jakarta")

PERAN_LABEL = {"mahasiswa": "Mahasiswa", "civitas_akademika": "Pembimbing"}

STATUS_REVISI = ["Belum dikerjakan", "Sudah direvisi", "Disetujui", "Perlu revisi ulang"]
SUMBER_REVISI = ["Bimbingan rutin", "Seminar Kemajuan I", "Seminar Kemajuan II",
                 "Seminar Kemajuan III", "Penelaahan disertasi", "Lainnya"]

JENIS_TEMUAN = ["Kebaruan (novelty)", "Inisiatif"]

JENIS_UTAMA = "Jurnal internasional bereputasi"
JENIS_PUBLIKASI = [JENIS_UTAMA, "Konferensi internasional", "Jurnal nasional",
                   "Karya seni atau perancangan desain"]
KUARTIL = ["Q1", "Q2", "Q3", "Q4", "Tidak terindeks"]
STATUS_PUBLIKASI = ["Draft", "Submitted", "Under Review", "Revisi", "Accepted", "Published", "Ditolak"]
# Urutan mengikuti skala Form #304.3 (Draft 1 sampai Accepted 5), Published di atasnya.
_PERINGKAT = {"Ditolak": 0, "Draft": 1, "Submitted": 2, "Under Review": 3,
              "Revisi": 4, "Accepted": 5, "Published": 6}

# Tahapan Program Doktor (P3D Tabel 1.1), dicocokkan ke nama mata kuliah di transkrip.
TAHAPAN = [
    ("Ujian Kualifikasi", r"kualifikasi|ujian persiapan"),
    ("Penyusunan Proposal", r"proposal"),
    ("Penelitian dan Seminar Kemajuan I", r"seminar kemajuan\s+i\b"),
    ("Penelitian dan Seminar Kemajuan II", r"seminar kemajuan\s+ii\b"),
    ("Penelitian dan Seminar Kemajuan III", r"seminar kemajuan\s+iii\b"),
    ("Penulisan Disertasi", r"penulisan disertasi"),
    ("Sidang Doktor", r"sidang doktor"),
]


def _now() -> str:
    return datetime.now(_TZ).strftime("%Y-%m-%d %H:%M")


def _id() -> str:
    return uuid.uuid4().hex[:8]


def _nama(pengguna: dict) -> str:
    return f"{pengguna['nama']} ({PERAN_LABEL.get(pengguna['peran'], pengguna['peran'])})"


def _path(nim: str) -> Path:
    return Path(MONITORING_DIR) / f"{nim}.json"


def _kosong(nim: str) -> dict:
    return {"nim": nim, "kemajuan": [], "logbook": [], "revisi": [], "temuan": [], "publikasi": []}


def load(nim: str) -> dict:
    data = None
    if penyimpanan_github.aktif():  # deploy: sumber utama = GitHub (disk cloud sementara)
        data = penyimpanan_github.ambil(nim)
    if data is None:
        p = _path(nim)
        if not p.exists():
            return _kosong(nim)
        data = json.loads(p.read_text(encoding="utf-8"))
    for k, v in _kosong(nim).items():
        data.setdefault(k, v)
    return data


def _save(data: dict):
    p = _path(data["nim"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)  # tulis atomik: file tidak pernah setengah jadi
    if penyimpanan_github.aktif():  # salin permanen ke GitHub; gagal -> error jelas, bukan hilang diam-diam
        penyimpanan_github.simpan(data["nim"], data)


def _ubah(nim: str, fn):
    """Baca, ubah, simpan dalam satu kunci supaya dua sesi yang menulis bersamaan tidak saling menimpa."""
    with _LOCK:
        data = load(nim)
        hasil = fn(data)
        _save(data)
        return hasil


def _log_sistem(data: dict, pengguna: dict, teks: str):
    data["logbook"].append({
        "id": _id(), "jenis": "sistem", "waktu": _now(), "tanggal": _now()[:10],
        "oleh": _nama(pengguna), "kegiatan": teks, "hasil": "", "kendala": "", "rencana": "",
        "komentar": [],
    })


def _cari(daftar: list, item_id: str) -> dict:
    for item in daftar:
        if item["id"] == item_id:
            return item
    raise KeyError(item_id)


# ---------- Kemajuan ----------

def tahapan_dari_transkrip(profile: dict) -> list[dict]:
    hasil = []
    for tahap, pola in TAHAPAN:
        status_baris = [r.get("status") for r in profile.get("riwayat", [])
                        if re.search(pola, str(r.get("mata_kuliah", "")).lower())]
        if "lulus" in status_baris:
            status = "lulus"
        elif "berjalan" in status_baris:
            status = "berjalan"
        elif status_baris:
            status = "belum lulus"
        else:
            status = "belum diambil"
        hasil.append({"tahap": tahap, "status": status})
    return hasil


def set_kemajuan(nim, pengguna, persen: int, catatan: str):
    def fn(d):
        d["kemajuan"].append({"waktu": _now(), "oleh": _nama(pengguna), "persen": persen, "catatan": catatan})
        _log_sistem(d, pengguna, f"Menilai kemajuan penelitian: {persen}% terhadap rencana proposal. {catatan}".strip())
    _ubah(nim, fn)


# ---------- Logbook ----------

def tambah_logbook(nim, pengguna, tanggal: str, kegiatan: str, hasil: str, kendala: str, rencana: str):
    def fn(d):
        d["logbook"].append({
            "id": _id(), "jenis": "catatan", "waktu": _now(), "tanggal": tanggal,
            "oleh": _nama(pengguna), "kegiatan": kegiatan, "hasil": hasil,
            "kendala": kendala, "rencana": rencana, "komentar": [],
        })
    _ubah(nim, fn)


def komentari_logbook(nim, pengguna, entri_id: str, teks: str):
    _ubah(nim, lambda d: _cari(d["logbook"], entri_id)["komentar"].append(
        {"waktu": _now(), "oleh": _nama(pengguna), "teks": teks}))


# ---------- Revisi ----------

def tambah_revisi(nim, pengguna, sumber: str, uraian: str, tenggat: str):
    def fn(d):
        d["revisi"].append({
            "id": _id(), "dibuat": _now(), "oleh": _nama(pengguna), "sumber": sumber,
            "uraian": uraian, "tenggat": tenggat, "status": "Belum dikerjakan", "riwayat": [],
        })
        _log_sistem(d, pengguna, f"Memberi revisi baru ({sumber}): {uraian}")
    _ubah(nim, fn)


def tanggapi_revisi(nim, pengguna, revisi_id: str, status: str, catatan: str, tautan: str = ""):
    def fn(d):
        r = _cari(d["revisi"], revisi_id)
        r["status"] = status
        r["riwayat"].append({"waktu": _now(), "oleh": _nama(pengguna), "status": status,
                             "catatan": catatan, "tautan": tautan})
        _log_sistem(d, pengguna, f"Revisi \"{r['uraian'][:60]}\" diubah menjadi {status}. {catatan}".strip())
    _ubah(nim, fn)


# ---------- Temuan baru ----------

def tambah_temuan(nim, pengguna, jenis: str, judul: str, uraian: str, bukti: str):
    def fn(d):
        d["temuan"].append({
            "id": _id(), "waktu": _now(), "oleh": _nama(pengguna), "jenis": jenis, "judul": judul,
            "uraian": uraian, "bukti": bukti, "diakui": None, "tanggapan": [],
        })
        _log_sistem(d, pengguna, f"Melaporkan {jenis.lower()}: {judul}")
    _ubah(nim, fn)


def tanggapi_temuan(nim, pengguna, temuan_id: str, diakui: bool, catatan: str):
    def fn(d):
        t = _cari(d["temuan"], temuan_id)
        t["diakui"] = diakui
        t["tanggapan"].append({"waktu": _now(), "oleh": _nama(pengguna), "diakui": diakui, "catatan": catatan})
        label = "diakui" if diakui else "belum diakui"
        _log_sistem(d, pengguna, f"Menanggapi temuan \"{t['judul']}\": {label}. {catatan}".strip())
    _ubah(nim, fn)


# ---------- Publikasi ----------

def tambah_publikasi(nim, pengguna, judul, venue, jenis, kuartil, penulis_pertama: bool,
                     afiliasi_itb_pertama: bool, status, tautan):
    def fn(d):
        d["publikasi"].append({
            "id": _id(), "dibuat": _now(), "oleh": _nama(pengguna), "judul": judul, "venue": venue,
            "jenis": jenis, "kuartil": kuartil, "penulis_pertama": penulis_pertama,
            "afiliasi_itb_pertama": afiliasi_itb_pertama, "status": status, "tautan": tautan,
            "riwayat": [{"waktu": _now(), "oleh": _nama(pengguna), "status": status, "catatan": "Dicatat"}],
        })
        _log_sistem(d, pengguna, f"Mencatat publikasi \"{judul}\" ({status}) di {venue}")
    _ubah(nim, fn)


def ubah_status_publikasi(nim, pengguna, pub_id: str, status: str, catatan: str):
    def fn(d):
        p = _cari(d["publikasi"], pub_id)
        p["status"] = status
        p["riwayat"].append({"waktu": _now(), "oleh": _nama(pengguna), "status": status, "catatan": catatan})
        _log_sistem(d, pengguna, f"Status publikasi \"{p['judul']}\" menjadi {status}. {catatan}".strip())
    _ubah(nim, fn)


def memenuhi_kriteria(p: dict) -> bool:
    """Kriteria P3D: jurnal internasional bereputasi, penulis pertama, ITB afiliasi pertama."""
    return p["jenis"] == JENIS_UTAMA and p["penulis_pertama"] and p["afiliasi_itb_pertama"]


def cek_syarat_publikasi(publikasi: list) -> dict:
    layak = [p for p in publikasi if memenuhi_kriteria(p)]
    terbaik = max((_PERINGKAT[p["status"]] for p in layak), default=0)
    return {
        # P3D IV.2.1: penelaahan disertasi minimal berstatus under review
        "penelaahan": terbaik >= _PERINGKAT["Under Review"],
        # P3D IV.3.1 / V.2: sidang doktor minimal berstatus accepted
        "sidang": terbaik >= _PERINGKAT["Accepted"],
        "jumlah_layak": len(layak),
    }