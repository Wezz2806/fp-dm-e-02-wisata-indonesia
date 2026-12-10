"""Entrypoint multipage Streamlit dashboard (CRISP-DM Klasifikasi Destinasi Wisata Indonesia)."""

from __future__ import annotations

import streamlit as st

from utils.cache import get_artifacts, get_best_model

st.set_page_config(
    page_icon=":material/explore:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

artifacts, used_fallback_data = get_artifacts()
_, used_fallback_model = get_best_model()

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Overview & data",
            icon=":material/dashboard:",
            url_path="overview",
            default=True,
            help=(
                "Ringkasan 437 destinasi wisata, sebaran kota dan kategori, peta lokasi "
                "Pulau Jawa, serta hasil audit kualitas data sebelum pemodelan."
            ),
        ),
        st.Page(
            "app_pages/methodology.py",
            title="Metodologi CRISP-DM",
            icon=":material/account_tree:",
            url_path="metodologi",
            help=(
                "Alur CRISP-DM enam tahap, skala pengukuran atribut, matriks korelasi "
                "khusus data latih, dan protokol pencegahan kebocoran data."
            ),
        ),
        st.Page(
            "app_pages/evaluation.py",
            title="Evaluasi model",
            icon=":material/analytics:",
            url_path="evaluasi",
            help=(
                "Perbandingan multi-model pada data uji (n = 110), Confusion Matrix, kurva "
                "tuning hyperparameter, simulasi threshold, dan daftar hidden gems."
            ),
        ),
        st.Page(
            "app_pages/simulator.py",
            title="Simulator prediksi",
            icon=":material/tune:",
            url_path="simulator",
            help=(
                "Simulasi klasifikasi destinasi wisata baru memakai Decision Tree terbaik "
                "beserta alur aturan if-then dan distribusi probabilitas kelas."
            ),
        ),
    ],
    position="top",
)

eval_df = artifacts["eval"]
best_row = eval_df[eval_df["Is_Best"]].iloc[0]

st.title(page.title, icon=page.icon, anchor=False)
st.caption(
    f"Final Project Data Mining, Kelompok 02, Kelas E, UPN \"Veteran\" Jawa Timur · "
    f"Model terbaik: {best_row['Model']} (CV F1 {best_row['CV_F1_Mean']:.4f}, Test F1 {best_row['Test_F1']:.4f})"
)

show_fallback_banner = used_fallback_data or (
    used_fallback_model and "Split" not in artifacts["dataset"].columns
)
if show_fallback_banner:
    st.info(
        "Artefak di `data/processed/` belum lengkap atau perlu disesuaikan, sehingga dashboard "
        "membangun ulang pipeline secara otomatis dari data mentah (`random_state=42`, `stratify=y`).",
        title="Mode fallback aktif",
        icon=":material/info:",
    )

page.run()
