"""Halaman Metodologi CRISP-DM, skala atribut, seleksi korelasi, dan pembagian data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.cache import get_artifacts
from utils.charts import correlation_heatmap_option
from utils.data_pipeline import CORR_CANDIDATES, FINAL_FEATURES, NUM_FEATURES, CAT_FEATURES

artifacts, _ = get_artifacts()
df_all = artifacts["dataset"]
train_df = df_all[df_all["Split"] == "Train"]
test_df = df_all[df_all["Split"] == "Test"]

with st.grid(4, gap="medium"):
    st.metric(
        "Kerangka kerja",
        "CRISP-DM",
        delta="6 tahap berurutan",
        delta_color="off",
        border=True,
        height="stretch",
        help="Standar proses data mining dari pemahaman bisnis sampai deployment.",
    )
    st.metric(
        "Fitur terpilih (X)",
        f"{len(FINAL_FEATURES)} fitur",
        delta=f"{len(NUM_FEATURES)} numerik/biner, {len(CAT_FEATURES)} kategorikal",
        delta_color="off",
        border=True,
        height="stretch",
        help="Jumlah kolom prediktor setelah seleksi korelasi khusus data latih.",
    )
    st.metric(
        "Pembagian data",
        "75% / 25%",
        delta=f"{len(train_df)} latih, {len(test_df)} uji",
        delta_color="off",
        border=True,
        height="stretch",
        help="Stratified split menjaga rasio kelas Unggulan sekitar 30% di kedua partisi.",
    )
    st.metric(
        "Protokol validasi",
        "5-Fold CV",
        delta="Pipeline pasca-split",
        delta_color="off",
        border=True,
        height="stretch",
        help="Imputasi median dan scaling hanya dihitung dari lipatan data latih.",
    )

with st.container(border=True):
    st.subheader("Alur kerja CRISP-DM (6 tahap)", anchor=False)
    st.caption("Urutan tahapan pengerjaan proyek dari perumusan target hingga deployment.")
    crisp_steps = [
        ("01", "Business understanding", "Klasifikasi biner destinasi Unggulan (Rating >= 4,6) untuk membantu kurasi paket wisata."),
        ("02", "Data understanding", "Audit 4 tabel, skala pengukuran atribut, statistik deskriptif (ddof=0), dan 4 dimensi kualitas data."),
        ("03", "Data preparation", "Cleaning, agregasi user dan rating, integrasi paket, split 75/25 sebelum seleksi korelasi dan scaling."),
        ("04", "Modeling", "Pipeline anti-leakage untuk Dummy Baseline, KNN, Decision Tree, dan Naive Bayes pada 5-Fold CV."),
        ("05", "Evaluation", "Evaluasi adil pada X_test yang sama, Confusion Matrix, simulasi threshold, dan Feature Importance."),
        ("06", "Deployment", "Ekspor model terbaik (best_model.joblib) beserta artefak evaluasi ke dashboard interaktif."),
    ]
    with st.grid(3, gap="medium"):
        for num, title, desc in crisp_steps:
            with st.container(border=True, height="stretch"):
                st.badge(f"Tahap {num}", color="primary")
                st.markdown(f"**{title}**")
                st.caption(desc)

with st.container(border=True):
    st.subheader("Pemetaan empat skala pengukuran atribut", anchor=False)
    st.caption("Penentuan teknik encoding dan scaling tiap kolom berdasarkan skala pengukurannya.")
    schema_df = pd.DataFrame(
        [
            ("Category", "tourism_with_id", "Nominal", "Diskrit", "Dipakai di X (One-Hot Encoding)"),
            ("City", "tourism_with_id", "Nominal", "Diskrit", "Dipakai di X (One-Hot Encoding)"),
            ("Is_Free, In_Tour_Package, Has_Time_Info", "Rekayasa fitur", "Nominal (Biner)", "Diskrit", "Dipakai di X (indikator 0/1)"),
            ("Price", "tourism_with_id", "Rasio", "Diskrit/Kontinu", "Dipakai di X (nol mutlak = gratis, tanpa scaling untuk DT)"),
            ("Time_Minutes", "tourism_with_id", "Rasio", "Kontinu", "Dipakai di X (imputasi median di dalam Pipeline)"),
            ("Total_Reviews", "Agregasi rating", "Rasio", "Diskrit", "Dipakai di X (jumlah ulasan unik)"),
            ("Avg_Visitor_Age", "Agregasi user", "Rasio", "Kontinu", "Dipakai di X (rata-rata usia pengunjung)"),
            ("Lat, Long", "tourism_with_id", "Interval", "Kontinu", "Dibuang dari X (anomali Batam dan diwakili City)"),
            ("Rating, Place_Ratings", "Master dan log", "Interval / Ordinal", "Kontinu / Diskrit", "Dibuang dari X (sumber target, anti-leakage)"),
            ("Target_Label (Reguler < Unggulan)", "Diskritisasi pd.cut", "Ordinal (Biner)", "Diskrit", "Variabel target (y): 0 = Reguler, 1 = Unggulan"),
        ],
        columns=["Atribut", "Sumber", "Skala pengukuran", "Sifat", "Peran dalam pemodelan"],
    )
    st.dataframe(
        schema_df,
        hide_index=True,
        alt="Pemetaan atribut dataset ke skala pengukuran Nominal, Ordinal, Interval, dan Rasio",
    )

col_corr, col_leak = st.columns([1.35, 1])
with col_corr.container(border=True, height="stretch"):
    st.subheader("Heatmap korelasi fitur kandidat (data latih)", anchor=False)
    st.caption(
        "Dihitung khusus pada data latih (n = 327). Sel Time_Minutes x Has_Time_Info kosong karena Has_Time_Info konstan = 1 pada baris terisi."
    )
    corr_mat = train_df[CORR_CANDIDATES].corr(numeric_only=True)
    st.echarts_chart(
        correlation_heatmap_option(corr_mat),
        height=440,
        alt="Korelasi Pearson antar 11 fitur kandidat dan Target pada 327 data latih",
    )

with col_leak.container(border=True, height="stretch"):
    st.subheader("Pencegahan kebocoran data dan ringkasan split", anchor=False)
    st.caption("Aturan pemisahan data latih (75%) dan data uji (25%) secara stratified.")
    st.info(
        "Split dilakukan sebelum seleksi korelasi fitur maupun fitting imputer dan scaler. "
        "Seluruh parameter transformasi dipelajari dari lipatan data latih pada 5-Fold CV.",
        title="Protokol zero data leakage",
        icon=":material/verified_user:",
    )
    st.markdown(
        """
1. Kolom `Rating` dan seluruh nilai `Place_Ratings` dikeluarkan dari `X` agar tidak terjadi kebocoran target.
2. Pada partisi data latih, fitur redundan `Package_Count` (`r = 0,80` dengan `In_Tour_Package`) dan `Unique_Visitor_Locations` (`r = 0,72` dengan `Total_Reviews`) disisihkan, bersama `Lat` dan `Long` yang terwakili oleh `City`.
3. KNN dan GaussianNB memakai `StandardScaler` di dalam `Pipeline`, sedangkan Decision Tree menjaga satuan asli Rupiah dan menit agar aturan mudah dibaca.
4. Stratified split (`random_state=42`) mempertahankan proporsi kelas `Unggulan` sekitar 30% di data latih dan data uji.
"""
    )
    split_tbl = pd.DataFrame(
        {
            "Partisi": ["Total dataset", "Data latih (75%)", "Data uji (25%)"],
            "Baris": [len(df_all), len(train_df), len(test_df)],
            "Reguler (0)": [
                int((df_all["Target"] == 0).sum()),
                int((train_df["Target"] == 0).sum()),
                int((test_df["Target"] == 0).sum()),
            ],
            "Unggulan (1)": [
                int((df_all["Target"] == 1).sum()),
                int((train_df["Target"] == 1).sum()),
                int((test_df["Target"] == 1).sum()),
            ],
            "Unggulan (%)": [
                round(float(df_all["Target"].mean()), 4),
                round(float(train_df["Target"].mean()), 4),
                round(float(test_df["Target"].mean()), 4),
            ],
        }
    )
    st.dataframe(
        split_tbl,
        hide_index=True,
        column_config={
            "Unggulan (%)": st.column_config.NumberColumn("Unggulan (%)", format="percent"),
        },
        alt="Jumlah dan proporsi kelas pada dataset penuh, data latih (75%), dan data uji (25%)",
    )
