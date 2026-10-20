import pandas as pd
import streamlit as st
import altair as alt

STATUS_LABEL = {
    "lulus": "Lulus",
    "tidak_lulus": "Tidak lulus",
    "tunda": "Tunda",
    "berjalan": "Sedang berjalan",
    "tidak_dikenal": "-",
}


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
            st.line_chart(ips.set_index("periode")["ips"], y_label="IPS")

    with col2:
        st.markdown("**Distribusi Nilai**")
        dist = pd.Series(p["distribusi_nilai"], name="jumlah")
        if dist.empty:
            st.caption("Belum ada nilai.")
        else:
            st.bar_chart(dist, y_label="Jumlah MK")


def _tabel(rows: list, columns: dict, empty_msg: str):
    if not rows:
        st.caption(empty_msg)
        return
    df = pd.DataFrame(rows)[list(columns)].rename(columns=columns)
    st.dataframe(df, hide_index=True, width="stretch")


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
    df = pd.DataFrame(p["riwayat"])
    df["status"] = df["status"].map(STATUS_LABEL)

    col1, col2 = st.columns(2)
    periode = col1.multiselect("Filter periode", df["periode"].unique().tolist())
    hanya_transkrip = col2.checkbox("Hanya yang masuk transkrip", value=False)

    if periode:
        df = df[df["periode"].isin(periode)]
    if hanya_transkrip:
        df = df[df["masuk_transkrip"]]

    st.dataframe(
        df[["periode", "kode", "mata_kuliah", "sks", "nilai", "status", "masuk_transkrip"]],
        hide_index=True,
        width="stretch",
        column_config={
            "periode": "Periode",
            "kode": "Kode",
            "mata_kuliah": st.column_config.TextColumn("Mata Kuliah", width="large"),
            "sks": "SKS",
            "nilai": "Nilai",
            "status": "Status",
            "masuk_transkrip": st.column_config.CheckboxColumn("Transkrip"),
        },
    )


def render_student_profile(profile: dict | None):
    if profile is None:
        st.warning("Data transkrip untuk akun ini belum tersedia.")
        return
    _info_mahasiswa(profile)
    st.divider()
    _ringkasan(profile)
    st.divider()
    _grafik(profile)
    st.divider()
    _tabel_status(profile)
    st.divider()
    _riwayat(profile)