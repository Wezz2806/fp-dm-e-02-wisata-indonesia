"""Halaman Simulator prediksi destinasi wisata baru dengan Decision Tree terbaik."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from utils.cache import get_artifacts, get_best_model
from utils.charts import probability_bar_option
from utils.data_pipeline import FINAL_FEATURES, explain_decision_path

artifacts, _ = get_artifacts()
best_model, _ = get_best_model()
df_all = artifacts["dataset"]
eval_df = artifacts["eval"]
best_row = eval_df[eval_df["Is_Best"]].iloc[0]

PRESETS: dict[str, dict[str, Any]] = {
    "Wisata religi gratis": {
        "city": "Bandung",
        "category": "Tempat Ibadah",
        "price": 0,
        "has_time": False,
        "time_min": 60,
        "reviews": 22,
        "age": 28.5,
        "in_pkg": False,
    },
    "Museum budaya premium": {
        "city": "Yogyakarta",
        "category": "Budaya",
        "price": 100000,
        "has_time": True,
        "time_min": 120,
        "reviews": 25,
        "age": 29.0,
        "in_pkg": False,
    },
    "Taman hiburan menengah": {
        "city": "Semarang",
        "category": "Taman Hiburan",
        "price": 25000,
        "has_time": True,
        "time_min": 90,
        "reviews": 24,
        "age": 29.5,
        "in_pkg": True,
    },
}

DEFAULT_PRESET = "Wisata religi gratis"
if "sim_city" not in st.session_state:
    p = PRESETS[DEFAULT_PRESET]
    st.session_state.sim_city = p["city"]
    st.session_state.sim_category = p["category"]
    st.session_state.sim_price = p["price"]
    st.session_state.sim_has_time = p["has_time"]
    st.session_state.sim_time = p["time_min"]
    st.session_state.sim_reviews = p["reviews"]
    st.session_state.sim_age = p["age"]
    st.session_state.sim_in_pkg = p["in_pkg"]


def apply_preset(preset_name: str) -> None:
    """Isi state input form sesuai profil contoh yang dipilih pengguna."""
    p = PRESETS[preset_name]
    st.session_state.sim_city = p["city"]
    st.session_state.sim_category = p["category"]
    st.session_state.sim_price = p["price"]
    st.session_state.sim_has_time = p["has_time"]
    st.session_state.sim_time = p["time_min"]
    st.session_state.sim_reviews = p["reviews"]
    st.session_state.sim_age = p["age"]
    st.session_state.sim_in_pkg = p["in_pkg"]


with st.grid(4, gap="medium"):
    st.metric(
        "Model aktif",
        "Decision Tree",
        delta="max_depth=3, balanced",
        delta_color="off",
        border=True,
        height="stretch",
        help="Pipeline Decision Tree yang dimuat dari best_model.joblib.",
    )
    st.metric(
        "Definisi unggulan",
        "Rating >= 4,6",
        delta="Sekitar 30% data teratas",
        delta_color="off",
        border=True,
        height="stretch",
        help="Target klasifikasi biner pada dataset wisata.",
    )
    st.metric(
        "Skema fitur input",
        f"{len(FINAL_FEATURES)} fitur",
        delta="Is_Free otomatis dari Price",
        delta_color="off",
        border=True,
        height="stretch",
        help="Prediktor yang diterima Pipeline sebelum OneHotEncoder.",
    )
    st.metric(
        "Performa data uji",
        f"F1 {best_row['Test_F1']:.4f}",
        delta=f"Recall {best_row['Test_Recall']*100:.1f}%, CV {best_row['CV_F1_Mean']:.4f}",
        delta_color="off",
        border=True,
        height="stretch",
        help="Skor model aktif pada 110 data uji.",
    )

city_opts = sorted(df_all["City"].unique().tolist())
cat_opts = sorted(df_all["Category"].unique().tolist())

with st.container(border=True):
    st.subheader("Profil contoh dan parameter input destinasi", anchor=False)
    st.caption("Pilih profil contoh atau sesuaikan parameter di bawah lalu klik Jalankan prediksi.")

    with st.container(horizontal=True):
        for preset_name in PRESETS:
            st.button(
                preset_name,
                key=f"sim_preset_{preset_name}",
                on_click=apply_preset,
                args=(preset_name,),
            )

    with st.form("prediction_form", border=False):
        fc1, fc2 = st.columns(2)
        with fc1:
            in_city = st.selectbox("Kota destinasi (City)", options=city_opts, key="sim_city")
            in_cat = st.selectbox("Kategori wisata (Category)", options=cat_opts, key="sim_category")
            in_price = st.number_input(
                "Harga tiket masuk (Price, Rp)",
                min_value=0,
                max_value=1_000_000,
                step=5000,
                key="sim_price",
                help="Masukkan 0 jika destinasi gratis (Is_Free dihitung otomatis).",
            )
            in_pkg = st.checkbox("Sudah masuk dalam paket wisata (In_Tour_Package)", key="sim_in_pkg")
        with fc2:
            in_has_time = st.checkbox(
                "Estimasi durasi kunjungan diketahui (Has_Time_Info)",
                key="sim_has_time",
                help="Jika tidak dicentang, Time_Minutes dikirim sebagai NaN dan diimputasi median di dalam Pipeline.",
            )
            in_time = st.slider(
                "Estimasi durasi kunjungan (Time_Minutes, menit)",
                min_value=10,
                max_value=360,
                step=5,
                key="sim_time",
                help="Dipakai jika Has_Time_Info dicentang; jika tidak dicentang, model mengirim NaN untuk diimputasi median.",
            )
            in_reviews = st.slider(
                "Perkiraan jumlah ulasan unik (Total_Reviews)",
                min_value=1,
                max_value=60,
                key="sim_reviews",
            )
            in_age = st.slider(
                "Perkiraan rata-rata usia pengunjung (Avg_Visitor_Age, tahun)",
                min_value=18.0,
                max_value=40.0,
                step=0.1,
                key="sim_age",
            )

        submitted = st.form_submit_button("Jalankan prediksi", type="primary", icon=":material/play_arrow:")

if submitted or "sim_last_input" in st.session_state:
    if submitted:
        st.session_state.sim_last_input = {
            "Price": int(in_price),
            "Time_Minutes": float(in_time) if in_has_time else np.nan,
            "Is_Free": 1 if int(in_price) == 0 else 0,
            "Total_Reviews": int(in_reviews),
            "Avg_Visitor_Age": float(in_age),
            "In_Tour_Package": 1 if in_pkg else 0,
            "Has_Time_Info": 1 if in_has_time else 0,
            "Category": in_cat,
            "City": in_city,
        }

    input_df = pd.DataFrame([st.session_state.sim_last_input])
    pred_cls = int(best_model.predict(input_df)[0])
    proba_vec = best_model.predict_proba(input_df)[0]
    prob_reg, prob_ung = float(proba_vec[0]), float(proba_vec[1])
    path_steps = explain_decision_path(best_model, input_df)

    res_c1, res_c2 = st.columns([1.15, 1])
    with res_c1.container(border=True, height="stretch"):
        st.subheader("Hasil klasifikasi dan alur keputusan pohon", anchor=False)
        st.caption("Jalur aturan if-then yang dilalui oleh profil destinasi input.")
        if pred_cls == 1:
            st.success(
                f"Model memprediksi destinasi ini berpotensi meraih Rating >= 4,6 dengan probabilitas "
                f"{prob_ung*100:.1f}%, sehingga layak diprioritaskan pada kurasi paket wisata.",
                title="Prediksi: Destinasi Unggulan (Kelas 1)",
                icon=":material/check_circle:",
            )
        else:
            st.info(
                f"Model memprediksi destinasi ini berada di segmen Reguler (Rating < 4,6) dengan "
                f"probabilitas Reguler {prob_reg*100:.1f}% dan Unggulan {prob_ung*100:.1f}%.",
                title="Prediksi: Destinasi Reguler (Kelas 0)",
                icon=":material/info:",
            )

        st.table(
            {f"Langkah {idx}": step for idx, step in enumerate(path_steps, start=1)},
            border="horizontal",
            alt="Urutan aturan keputusan Decision Tree yang dilalui oleh input simulasi",
        )

    with res_c2.container(border=True, height="stretch"):
        st.subheader("Distribusi probabilitas dan vektor input", anchor=False)
        st.caption("Skor probabilitas tiap kelas beserta tabel fitur yang dikirim ke Pipeline.")
        st.echarts_chart(
            probability_bar_option(prob_reg, prob_ung),
            height=220,
            alt=f"Peluang prediksi destinasi masuk kelas Reguler ({prob_reg*100:.1f}%) dibanding Unggulan ({prob_ung*100:.1f}%)",
        )
        exp_vec = st.expander(
            "Lihat vektor fitur input (skema Pipeline)",
            key="sim_exp_vec",
            on_change="rerun",
        )
        if exp_vec.open:
            with exp_vec:
                st.dataframe(
                    input_df,
                    hide_index=True,
                    alt="Vektor satu baris fitur input yang dikirim ke Pipeline model",
                )
