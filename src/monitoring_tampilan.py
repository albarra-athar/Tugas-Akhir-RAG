"""Tampilan pemantauan penelitian untuk mahasiswa dan dosen pembimbingnya."""
from datetime import date

import pandas as pd
import streamlit as st

from src import monitoring_store as ms

BAGIAN = ["Kemajuan", "Logbook", "Revisi", "Temuan Baru", "Publikasi"]
_IKON_TAHAP = {"lulus": "✅", "berjalan": "🔄", "belum lulus": "⚠️", "belum diambil": "⬜"}
_IKON_REVISI = {"Belum dikerjakan": "🔴", "Sudah direvisi": "🟡", "Disetujui": "🟢", "Perlu revisi ulang": "🟠"}


def _dosen(pengguna: dict) -> bool:
    return pengguna["peran"] == "civitas_akademika"


def _syarat_publikasi(data: dict):
    s = ms.cek_syarat_publikasi(data["publikasi"])
    st.markdown("**Syarat publikasi (PER 43/2026)**")
    st.markdown(f"{'✅' if s['penelaahan'] else '⬜'} Penelaahan disertasi: minimal 1 artikel jurnal "
                "internasional bereputasi berstatus Under Review")
    st.markdown(f"{'✅' if s['sidang'] else '⬜'} Sidang Doktor: minimal 1 artikel berstatus Accepted")
    st.caption(f"{s['jumlah_layak']} publikasi memenuhi kriteria (penulis pertama dan ITB sebagai afiliasi "
               "pertama). Ekuivalensi luaran non-publikasi perlu persetujuan Komisi Fakultas/Sekolah, "
               "jadi tidak dihitung otomatis.")


# ---------- Kemajuan ----------

def _kemajuan(nim, profile, data, pengguna):
    st.markdown("**Tahapan Program Doktor (dari transkrip)**")
    if profile is None:
        st.caption("Transkrip belum tersedia, tahapan belum bisa dihitung.")
    else:
        tahapan = ms.tahapan_dari_transkrip(profile)
        selesai = sum(t["status"] == "lulus" for t in tahapan)
        st.progress(selesai / len(tahapan), text=f"{selesai} dari {len(tahapan)} tahapan lulus")
        for t in tahapan:
            st.markdown(f"{_IKON_TAHAP[t['status']]} {t['tahap']}: {t['status']}")

    st.divider()
    st.markdown("**Kemajuan penelitian terhadap rencana proposal**")
    terakhir = data["kemajuan"][-1] if data["kemajuan"] else None
    if terakhir:
        st.metric("Persentase", f"{terakhir['persen']}%")
        st.caption(f"Dinilai {terakhir['oleh']} pada {terakhir['waktu']}. {terakhir['catatan']}")
    else:
        st.caption("Belum ada penilaian kemajuan dari pembimbing.")

    if _dosen(pengguna):
        with st.form(f"kemajuan_{nim}", clear_on_submit=True):
            persen = st.slider("Kemajuan (%)", 0, 100, terakhir["persen"] if terakhir else 0, step=5)
            catatan = st.text_input("Catatan penilaian")
            if st.form_submit_button("Simpan penilaian"):
                ms.set_kemajuan(nim, pengguna, persen, catatan)
                st.rerun()

    st.divider()
    revisi_terbuka = sum(r["status"] != "Disetujui" for r in data["revisi"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Catatan logbook", sum(e["jenis"] == "catatan" for e in data["logbook"]))
    c2.metric("Revisi terbuka", revisi_terbuka)
    c3.metric("Temuan baru", len(data["temuan"]))
    _syarat_publikasi(data)


# ---------- Logbook ----------

def _logbook(nim, data, pengguna):
    with st.form(f"logbook_{nim}", clear_on_submit=True):
        st.markdown("**Tambah catatan logbook**")
        tanggal = st.date_input("Tanggal", value=date.today())
        kegiatan = st.text_area("Kegiatan", placeholder="Contoh: bimbingan bab 3, eksperimen model X")
        hasil = st.text_area("Hasil")
        kendala = st.text_area("Kendala")
        rencana = st.text_area("Rencana berikutnya")
        if st.form_submit_button("Simpan catatan"):
            if not kegiatan.strip():
                st.warning("Kegiatan wajib diisi.")
            else:
                ms.tambah_logbook(nim, pengguna, tanggal.isoformat(), kegiatan, hasil, kendala, rencana)
                st.rerun()

    tampil_sistem = st.toggle("Tampilkan catatan otomatis (revisi, publikasi, temuan)", value=True,
                              key=f"logsistem_{nim}")
    entri = [e for e in reversed(data["logbook"]) if tampil_sistem or e["jenis"] == "catatan"]
    if not entri:
        st.caption("Logbook masih kosong.")
    for e in entri:
        with st.container(border=True):
            if e["jenis"] == "sistem":
                st.caption(f"🤖 {e['waktu']} · {e['oleh']}")
                st.write(e["kegiatan"])
                continue
            st.markdown(f"**{e['tanggal']}** · {e['oleh']}")
            st.write(e["kegiatan"])
            for label, kunci in (("Hasil", "hasil"), ("Kendala", "kendala"), ("Rencana", "rencana")):
                if e[kunci]:
                    st.markdown(f"*{label}:* {e[kunci]}")
            for k in e["komentar"]:
                st.caption(f"💬 {k['oleh']} ({k['waktu']}): {k['teks']}")
            with st.form(f"komentar_{nim}_{e['id']}", clear_on_submit=True, border=False):
                c1, c2 = st.columns([5, 1])
                teks = c1.text_input("Komentar", label_visibility="collapsed", placeholder="Tulis komentar")
                if c2.form_submit_button("Kirim") and teks.strip():
                    ms.komentari_logbook(nim, pengguna, e["id"], teks)
                    st.rerun()


# ---------- Revisi ----------

def _revisi(nim, data, pengguna):
    if _dosen(pengguna):
        with st.form(f"revisi_baru_{nim}", clear_on_submit=True):
            st.markdown("**Beri revisi baru**")
            sumber = st.selectbox("Sumber", ms.SUMBER_REVISI)
            uraian = st.text_area("Uraian revisi")
            tenggat = st.date_input("Tenggat", value=None)
            if st.form_submit_button("Kirim revisi"):
                if not uraian.strip():
                    st.warning("Uraian revisi wajib diisi.")
                else:
                    ms.tambah_revisi(nim, pengguna, sumber, uraian, tenggat.isoformat() if tenggat else "")
                    st.rerun()

    if not data["revisi"]:
        st.caption("Belum ada revisi.")
        return

    hari_ini = date.today().isoformat()
    urutan = {s: i for i, s in enumerate(["Perlu revisi ulang", "Belum dikerjakan", "Sudah direvisi", "Disetujui"])}
    for r in sorted(data["revisi"], key=lambda r: (urutan[r["status"]], r["tenggat"] or "9999")):
        with st.container(border=True):
            terlambat = r["tenggat"] and r["tenggat"] < hari_ini and r["status"] != "Disetujui"
            st.markdown(f"{_IKON_REVISI[r['status']]} **{r['status']}** · {r['sumber']}"
                        + (f" · tenggat {r['tenggat']}" if r["tenggat"] else "")
                        + (" · ⏰ lewat tenggat" if terlambat else ""))
            st.write(r["uraian"])
            st.caption(f"Diberikan {r['oleh']} pada {r['dibuat']}")
            for h in r["riwayat"]:
                tautan = f" · [tautan]({h['tautan']})" if h.get("tautan") else ""
                st.caption(f"↳ {h['waktu']} · {h['oleh']}: {h['status']}. {h['catatan']}{tautan}")

            # Mahasiswa melaporkan revisi selesai; dosen memverifikasi.
            if not _dosen(pengguna) and r["status"] in ("Belum dikerjakan", "Perlu revisi ulang"):
                with st.form(f"rev_mhs_{nim}_{r['id']}", clear_on_submit=True, border=False):
                    catatan = st.text_input("Apa yang sudah diperbaiki?")
                    tautan = st.text_input("Tautan dokumen (opsional)")
                    if st.form_submit_button("Tandai sudah direvisi"):
                        ms.tanggapi_revisi(nim, pengguna, r["id"], "Sudah direvisi", catatan, tautan)
                        st.rerun()
            elif _dosen(pengguna) and r["status"] == "Sudah direvisi":
                with st.form(f"rev_dosen_{nim}_{r['id']}", clear_on_submit=True, border=False):
                    catatan = st.text_input("Catatan verifikasi")
                    c1, c2 = st.columns(2)
                    setuju = c1.form_submit_button("Setujui")
                    ulang = c2.form_submit_button("Perlu revisi ulang")
                    if setuju or ulang:
                        ms.tanggapi_revisi(nim, pengguna, r["id"], "Disetujui" if setuju else "Perlu revisi ulang", catatan)
                        st.rerun()


# ---------- Temuan baru ----------

def _temuan(nim, data, pengguna):
    if not _dosen(pengguna):
        with st.form(f"temuan_baru_{nim}", clear_on_submit=True):
            st.markdown("**Laporkan kebaruan atau inisiatif**")
            jenis = st.radio("Jenis", ms.JENIS_TEMUAN, horizontal=True)
            judul = st.text_input("Judul singkat")
            uraian = st.text_area("Uraian: apa yang baru dan mengapa penting")
            bukti = st.text_input("Bukti atau tautan (opsional)")
            if st.form_submit_button("Laporkan"):
                if not judul.strip() or not uraian.strip():
                    st.warning("Judul dan uraian wajib diisi.")
                else:
                    ms.tambah_temuan(nim, pengguna, jenis, judul, uraian, bukti)
                    st.rerun()

    if not data["temuan"]:
        st.caption("Belum ada temuan yang dilaporkan.")
    for t in reversed(data["temuan"]):
        with st.container(border=True):
            status = {None: "⏳ Menunggu tanggapan", True: "✅ Diakui", False: "↩️ Belum diakui"}[t["diakui"]]
            st.markdown(f"**{t['judul']}** · {t['jenis']} · {status}")
            st.write(t["uraian"])
            if t["bukti"]:
                st.caption(f"Bukti: {t['bukti']}")
            st.caption(f"Dilaporkan {t['oleh']} pada {t['waktu']}")
            for h in t["tanggapan"]:
                st.caption(f"↳ {h['waktu']} · {h['oleh']}: {h['catatan']}")
            if _dosen(pengguna):
                with st.form(f"temuan_dosen_{nim}_{t['id']}", clear_on_submit=True, border=False):
                    catatan = st.text_input("Tanggapan")
                    c1, c2 = st.columns(2)
                    akui = c1.form_submit_button("Akui sebagai temuan")
                    tolak = c2.form_submit_button("Belum diakui")
                    if akui or tolak:
                        ms.tanggapi_temuan(nim, pengguna, t["id"], akui, catatan)
                        st.rerun()


# ---------- Publikasi ----------

def _publikasi(nim, data, pengguna):
    _syarat_publikasi(data)
    st.divider()

    with st.form(f"pub_baru_{nim}", clear_on_submit=True):
        st.markdown("**Catat publikasi**")
        judul = st.text_input("Judul artikel")
        venue = st.text_input("Nama jurnal atau konferensi")
        c1, c2, c3 = st.columns(3)
        jenis = c1.selectbox("Jenis", ms.JENIS_PUBLIKASI)
        kuartil = c2.selectbox("Kuartil (Scimago/Web of Science)", ms.KUARTIL)
        status = c3.selectbox("Status", ms.STATUS_PUBLIKASI)
        penulis_pertama = st.checkbox("Mahasiswa sebagai penulis pertama", value=True)
        afiliasi = st.checkbox("ITB sebagai afiliasi pertama", value=True)
        tautan = st.text_input("Tautan atau DOI (opsional)")
        if st.form_submit_button("Simpan publikasi"):
            if not judul.strip() or not venue.strip():
                st.warning("Judul dan nama jurnal wajib diisi.")
            else:
                ms.tambah_publikasi(nim, pengguna, judul, venue, jenis, kuartil, penulis_pertama, afiliasi, status, tautan)
                st.rerun()

    if not data["publikasi"]:
        st.caption("Belum ada publikasi yang dicatat.")
        return

    st.dataframe(
        pd.DataFrame([{
            "Judul": p["judul"], "Venue": p["venue"], "Kuartil": p["kuartil"], "Status": p["status"],
            "Memenuhi kriteria": ms.memenuhi_kriteria(p),
        } for p in data["publikasi"]]),
        hide_index=True, width="stretch",
        column_config={"Memenuhi kriteria": st.column_config.CheckboxColumn()},
    )

    for p in data["publikasi"]:
        with st.container(border=True):
            st.markdown(f"**{p['judul']}** · {p['status']}")
            st.caption(f"{p['venue']} · {p['jenis']} · {p['kuartil']}"
                       + (f" · {p['tautan']}" if p["tautan"] else ""))
            for h in p["riwayat"]:
                st.caption(f"↳ {h['waktu']} · {h['oleh']}: {h['status']}. {h['catatan']}")
            with st.form(f"pub_status_{nim}_{p['id']}", clear_on_submit=True, border=False):
                c1, c2, c3 = st.columns([2, 3, 1])
                status_baru = c1.selectbox("Status baru", ms.STATUS_PUBLIKASI,
                                           index=ms.STATUS_PUBLIKASI.index(p["status"]))
                catatan = c2.text_input("Catatan", placeholder="Contoh: mendapat 2 reviewer")
                if c3.form_submit_button("Perbarui") and status_baru != p["status"]:
                    ms.ubah_status_publikasi(nim, pengguna, p["id"], status_baru, catatan)
                    st.rerun()


# ---------- Titik masuk ----------

def render_pemantauan(nim: str, profile: dict | None, pengguna: dict, nim_diizinkan: list[str]):
    """pengguna = {"username", "nama", "peran"}; nim_diizinkan = NIM yang boleh dilihat pengguna."""
    if nim not in nim_diizinkan:
        st.error("Anda tidak memiliki akses ke data mahasiswa ini.")
        return

    data = ms.load(nim)
    # segmented_control dipakai (bukan st.tabs) supaya bagian yang aktif tidak
    # kembali ke tab pertama setiap kali form disimpan dan halaman dimuat ulang.
    bagian = st.segmented_control("Bagian", BAGIAN, default="Kemajuan", key=f"bagian_{nim}",
                                  label_visibility="collapsed") or "Kemajuan"

    if bagian == "Kemajuan":
        _kemajuan(nim, profile, data, pengguna)
    elif bagian == "Logbook":
        _logbook(nim, data, pengguna)
    elif bagian == "Revisi":
        _revisi(nim, data, pengguna)
    elif bagian == "Temuan Baru":
        _temuan(nim, data, pengguna)
    else:
        _publikasi(nim, data, pengguna)