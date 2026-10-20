import streamlit as st
from src.config import STUDENT_PROFILE_DIR
from src.mhs_preprocessing import load_profile
from src.mhs_tampilan import render_student_profile

st.set_page_config(page_title="Profil Mahasiswa", layout="wide")
nim = st.text_input("NIM", value="33210001")
render_student_profile(load_profile(nim, STUDENT_PROFILE_DIR))