"""Pemformatan profil mahasiswa dan data pemantauan untuk konteks LLM."""
from src import monitoring_store as ms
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


def _pendek(teks: str, batas: int = 400) -> str:
    teks = " ".join(str(teks or "").split())
    return teks if len(teks) <= batas else teks[:batas] + "..."


def blok_pemantauan(nim: str | None, maks_logbook: int = 10, maks_item: int = 10) -> str | None:
    """Ringkasan data pemantauan (kemajuan, revisi, logbook, temuan, publikasi)
    untuk konteks LLM, atau None jika belum ada isinya."""
    if not nim:
        return None
    d = ms.load(nim)
    if not any(d[k] for k in ("kemajuan", "logbook", "revisi", "temuan", "publikasi")):
        return None

    p = get_profile(nim)
    nama = p["mahasiswa"].get("nama") if p else None
    out = [f"Mahasiswa: {nama} (NIM {nim})" if nama else f"Mahasiswa: NIM {nim}"]

    # Kemajuan
    if d["kemajuan"]:
        k = d["kemajuan"][-1]
        out.append(f"Kemajuan penelitian: {k['persen']}% terhadap rencana proposal "
                   f"(dinilai {k['oleh']}, {k['waktu']}). Catatan: {_pendek(k['catatan']) or '-'}")
    else:
        out.append("Kemajuan penelitian: belum dinilai pembimbing.")

    # Revisi: yang belum selesai didahulukan
    if d["revisi"]:
        out.append("\nRevisi dari pembimbing:")
        urutan = {"Perlu revisi ulang": 0, "Belum dikerjakan": 1, "Sudah direvisi": 2, "Disetujui": 3}
        for r in sorted(d["revisi"], key=lambda r: urutan.get(r["status"], 9))[:maks_item]:
            out.append(f"- [{r['status']}] {r['sumber']}, ditulis {r['oleh']} pada {r['dibuat'][:10]}, "
                       f"tenggat {r['tenggat'] or '-'}: {_pendek(r['uraian'])}")
            for h in r["riwayat"][-3:]:
                out.append(f"    tanggapan {h['oleh']} ({h['waktu'][:10]}): {h['status']}. {_pendek(h['catatan'], 250)}")

    # Logbook: catatan manual terbaru beserta komentarnya
    catatan = [e for e in d["logbook"] if e["jenis"] == "catatan"][-maks_logbook:]
    if catatan:
        out.append("\nLogbook (terbaru di atas):")
        for e in reversed(catatan):
            bagian = [f"kegiatan: {_pendek(e['kegiatan'])}"]
            for label, kunci in (("hasil", "hasil"), ("kendala", "kendala"), ("rencana", "rencana")):
                if e[kunci]:
                    bagian.append(f"{label}: {_pendek(e[kunci], 250)}")
            out.append(f"- {e['tanggal']}, ditulis {e['oleh']}; " + "; ".join(bagian))
            for kom in e["komentar"][-3:]:
                out.append(f"    komentar {kom['oleh']} ({kom['waktu'][:10]}): {_pendek(kom['teks'], 250)}")

    # Temuan baru
    if d["temuan"]:
        out.append("\nTemuan baru:")
        status = {None: "menunggu tanggapan", True: "diakui pembimbing", False: "belum diakui pembimbing"}
        for t in d["temuan"][-maks_item:]:
            out.append(f"- [{t['jenis']}, {status[t['diakui']]}] {t['judul']}: {_pendek(t['uraian'])}")
            for h in t["tanggapan"][-2:]:
                out.append(f"    tanggapan {h['oleh']}: {_pendek(h['catatan'], 250)}")

    # Publikasi dan status syarat
    if d["publikasi"]:
        out.append("\nPublikasi (dicatat pengguna, belum diverifikasi):")
        for pub in d["publikasi"][-maks_item:]:
            kriteria = "memenuhi kriteria" if ms.memenuhi_kriteria(pub) else "tidak memenuhi kriteria"
            out.append(f"- [{pub['status']}] {pub['judul']}, {pub['venue']} ({pub['jenis']}, {pub['kuartil']}), "
                       f"penulis pertama: {'ya' if pub['penulis_pertama'] else 'tidak'}, "
                       f"ITB afiliasi pertama: {'ya' if pub['afiliasi_itb_pertama'] else 'tidak'}, {kriteria}")
    s = ms.cek_syarat_publikasi(d["publikasi"])
    out.append(f"Syarat publikasi penelaahan disertasi (minimal Under Review): "
               f"{'TERPENUHI' if s['penelaahan'] else 'BELUM TERPENUHI'} menurut data pemantauan")
    out.append(f"Syarat publikasi Sidang Doktor (minimal Accepted): "
               f"{'TERPENUHI' if s['sidang'] else 'BELUM TERPENUHI'} menurut data pemantauan")
    return "\n".join(out)
