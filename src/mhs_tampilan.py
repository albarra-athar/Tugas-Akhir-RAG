from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from src import monitoring_store as ms

STATUS_LABEL = {
    "lulus": "Lulus",
    "tidak_lulus": "Tidak lulus",
    "tunda": "Tunda",
    "berjalan": "Sedang berjalan",
    "tidak_dikenal": "-",
}

WARNA_TEKS = "#0F2A4A"
WARNA_GARIS = "rgba(15, 42, 74, 0.15)"
WARNA_GRAFIK = "#1E5AA0"

TABLE_CSS = """
<style>
.tabel-transparan {
    width: 100%;
    border-collapse: collapse;
    background: transparent;
    color: #0F2A4A;
    font-size: 0.95rem;
}
.tabel-transparan th {
    text-align: left !important;
    font-weight: 600;
    padding: 0.6rem 0.8rem;
    border-bottom: 2px solid rgba(15, 42, 74, 0.35);
}
.tabel-transparan td {
    padding: 0.55rem 0.8rem;
    border-bottom: 1px solid rgba(15, 42, 74, 0.15);
}
.tabel-transparan tr:hover td { background: rgba(255, 255, 255, 0.25); }

/* Tabel riwayat: latar putih tembus pandang, bisa digulir */
.wadah-riwayat {
    background: rgba(255, 255, 255, 0.45);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.6);
    border-radius: 12px;
    max-height: 520px;
    overflow: auto;
}
.wadah-riwayat .tabel-transparan th {
    position: sticky;
    top: 0;
    background: rgba(255, 255, 255, 0.85);
    z-index: 1;
}
.wadah-riwayat .tabel-transparan td.selesai { text-align: center; }
</style>
"""


def _inject_css():
    st.markdown(TABLE_CSS, unsafe_allow_html=True)


def _ke_html(df: pd.DataFrame) -> str:
    """Ubah DataFrame menjadi tabel HTML satu baris (tanpa baris baru, supaya tidak dibaca sebagai markdown)."""
    df = df.astype(object).where(df.notna(), "-")
    html = df.to_html(index=False, escape=True, border=0, classes="tabel-transparan")
    return html.replace("\n", "")


def _gaya_grafik(chart):
    return (
        chart.properties(height=300, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=WARNA_TEKS,
            titleColor=WARNA_TEKS,
            gridColor=WARNA_GARIS,
            domainColor=WARNA_GARIS,
            tickColor=WARNA_GARIS,
        )
    )


def _info_mahasiswa(p: dict):
    m = p["mahasiswa"]
    st.subheader("Informasi Mahasiswa")
    col1, col2 = st.columns(2)
    col1.markdown(f"**Nama**  \n{m.get('nama', '-')}")
    col1.markdown(f"**NIM**  \n{m.get('nim', '-')}")
    col2.markdown(f"**Fakultas**  \n{m.get('fakultas', '-')}")
    col2.markdown(f"**Program Studi**  \n{m.get('prodi', '-')}")


def _ringkasan(p: dict):
    r = p["ringkasan"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("IPK", f"{r['ipk']:.2f}" if r["ipk"] is not None else "-")
    c2.metric("SKS Lulus", r["sks_lulus"])
    c3.metric("Semester Tercatat", r["semester_aktif"])
    c4.metric("Periode Terakhir", r["periode_terakhir"])


def _grafik(p: dict):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**IPS per Semester**")
        ips = pd.DataFrame(p["per_semester"]).dropna(subset=["ips"])
        if ips.empty:
            st.caption("Belum ada IPS berbobot.")
        else:
            chart = alt.Chart(ips).mark_line(point=True, color=WARNA_GRAFIK, strokeWidth=2.5).encode(
                x=alt.X("periode:N", title="Periode", sort=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(
                    "ips:Q",
                    title="IPS",
                    scale=alt.Scale(domain=[0, 4], nice=False, clamp=True, zero=True),
                    axis=alt.Axis(values=[0, 1, 2, 3, 4], format=".0f"),
                ),
                tooltip=[
                    alt.Tooltip("periode:N", title="Periode"),
                    alt.Tooltip("ips:Q", title="IPS", format=".2f"),
                ],
            )
            st.altair_chart(_gaya_grafik(chart), use_container_width=True)

    with col2:
        st.markdown("**Distribusi Nilai**")
        dist = pd.Series(p["distribusi_nilai"], name="jumlah")
        if dist.empty:
            st.caption("Belum ada nilai.")
        else:
            df_dist = dist.rename_axis("nilai").reset_index()
            batas_atas = int(df_dist["jumlah"].max()) + 1

            # Kalau jumlahnya sedikit, tampilkan semua bilangan bulat. Kalau banyak, biarkan Altair memilih jaraknya.
            if batas_atas <= 10:
                sumbu_y = alt.Axis(values=list(range(0, batas_atas + 1)), format="d")
            else:
                sumbu_y = alt.Axis(tickMinStep=1, format="d")

            chart = alt.Chart(df_dist).mark_bar(
                color=WARNA_GRAFIK, cornerRadiusTopLeft=4, cornerRadiusTopRight=4
            ).encode(
                x=alt.X("nilai:N", title="Nilai", sort=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(
                    "jumlah:Q",
                    title="Jumlah Mata Kuliah",
                    scale=alt.Scale(domain=[0, batas_atas], nice=False, zero=True),
                    axis=sumbu_y,
                ),
                tooltip=[
                    alt.Tooltip("nilai:N", title="Nilai"),
                    alt.Tooltip("jumlah:Q", title="Jumlah"),
                ],
            )
            st.altair_chart(_gaya_grafik(chart), use_container_width=True)


def _tabel(rows: list, columns: dict, empty_msg: str):
    if not rows:
        st.caption(empty_msg)
        return
    df = pd.DataFrame(rows)[list(columns)].rename(columns=columns)
    st.markdown(_ke_html(df), unsafe_allow_html=True)


def _tabel_status(p: dict):
    tab1, tab2, tab3 = st.tabs(["Sedang Diambil", "Belum Tuntas", "Pernah Diulang"])
    with tab1:
        _tabel(p["sedang_diambil"],
               {"kode": "Kode", "mata_kuliah": "Mata Kuliah", "sks": "SKS"},
               "Tidak ada mata kuliah yang sedang diambil.")
    with tab2:
        _tabel(p["belum_tuntas"],
               {"kode": "Kode", "mata_kuliah": "Mata Kuliah", "sks": "SKS",
                "nilai": "Nilai", "periode": "Periode"},
               "Semua mata kuliah sudah tuntas.")
    with tab3:
        _tabel(p["mengulang"],
               {"kode": "Kode", "mata_kuliah": "Mata Kuliah", "jumlah_ambil": "Jumlah Ambil"},
               "Tidak ada mata kuliah yang diulang.")


def _riwayat(p: dict):
    st.subheader("Riwayat Mata Kuliah")
    if not p.get("riwayat"):
        st.caption("Belum ada riwayat mata kuliah.")
        return

    df = pd.DataFrame(p["riwayat"])
    df["status"] = df["status"].map(STATUS_LABEL)

    col1, col2 = st.columns(2)
    periode = col1.multiselect("Filter periode", df["periode"].unique().tolist())
    hanya_transkrip = col2.checkbox("Hanya yang masuk transkrip", value=False)

    if periode:
        df = df[df["periode"].isin(periode)]
    if hanya_transkrip:
        df = df[df["masuk_transkrip"]]

    df = df[["periode", "kode", "mata_kuliah", "sks", "nilai", "status", "masuk_transkrip"]].copy()
    df["masuk_transkrip"] = df["masuk_transkrip"].map(lambda x: "✓" if x else "")
    df = df.rename(columns={
        "periode": "Periode",
        "kode": "Kode",
        "mata_kuliah": "Mata Kuliah",
        "sks": "SKS",
        "nilai": "Nilai",
        "status": "Status",
        "masuk_transkrip": "Transkrip",
    })

    st.markdown(f'<div class="wadah-riwayat">{_ke_html(df)}</div>', unsafe_allow_html=True)


def render_student_profile(profile: dict | None):
    if profile is None:
        st.warning("Data transkrip untuk akun ini belum tersedia.")
        return
    _inject_css()
    _info_mahasiswa(profile)
    st.divider()
    _ringkasan(profile)
    st.divider()
    _grafik(profile)
    st.divider()
    _tabel_status(profile)
    st.divider()
    _riwayat(profile)