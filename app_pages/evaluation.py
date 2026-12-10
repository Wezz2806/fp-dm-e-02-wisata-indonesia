"""Halaman Evaluasi multi-model, tuning hyperparameter, threshold, dan hidden gems."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.cache import get_artifacts
from utils.charts import (
    COLOR_ACCENT,
    COLOR_PRIMARY,
    confusion_matrix_option,
    dt_tuning_option,
    feature_importance_option,
    knn_tuning_option,
    model_comparison_option,
    threshold_curve_option,
)
from utils.data_pipeline import build_threshold_curve, compute_threshold_metrics, safe_col_name

artifacts, _ = get_artifacts()
df_all = artifacts["dataset"]
eval_df = artifacts["eval"]
depth_df = artifacts["depth"]
cv_df = artifacts["cv"]
fi_df = artifacts["fi"]
test_preds_df = artifacts["test_preds"]

best_row = eval_df[eval_df["Is_Best"]].iloc[0]
dummy_row = eval_df[eval_df["Model"].str.startswith("Dummy")].iloc[0]
knn_row = eval_df[eval_df["Model"].str.startswith("KNN")].iloc[0]

with st.grid(4, gap="medium"):
    st.metric(
        "Model terbaik",
        "Decision Tree",
        delta="max_depth=3, balanced",
        delta_color="off",
        border=True,
        height="stretch",
        help="Terpilih berdasarkan CV F1 dan Test F1 tertinggi serta aturan if-then yang transparan.",
    )
    st.metric(
        "Test F1-Score",
        f"{best_row['Test_F1']:.4f}",
        delta=f"CV F1 {best_row['CV_F1_Mean']:.4f} (Dummy 0.0000)",
        delta_color="off",
        border=True,
        height="stretch",
        help="Keseimbangan Precision dan Recall untuk kelas Unggulan pada X_test.",
    )
    st.metric(
        "Test Recall (DT)",
        f"{best_row['Test_Recall']*100:.1f}%",
        delta=f"{int(best_row['TP'])} dari 33 destinasi Unggulan",
        delta_color="off",
        border=True,
        height="stretch",
        help="Proporsi destinasi Unggulan aktual pada data uji yang berhasil terjaring.",
    )
    st.metric(
        "Pembanding KNN",
        f"Prec {knn_row['Test_Precision']*100:.1f}%",
        delta=f"F1 {knn_row['Test_F1']:.4f}, AUC {knn_row['Test_ROC_AUC']:.4f}",
        delta_color="off",
        border=True,
        height="stretch",
        help="Alternatif lebih konservatif dengan Precision dan ROC-AUC tertinggi.",
    )

with st.container(border=True):
    st.subheader("Perbandingan multi-metrik seluruh model (data uji n = 110)", anchor=False)
    st.caption("Menilai CV F1, Precision, Recall, dan Test F1 secara berdampingan untuk menghindari jebakan akurasi.")
    st.info(
        f"DummyClassifier mencapai Test Accuracy {dummy_row['Test_Accuracy']*100:.2f}% hanya dengan menebak "
        f"semua data sebagai Reguler, namun Recall dan F1-nya 0,00%. Sebaliknya, Decision Tree (depth=3, Balanced) "
        f"menangkap {best_row['Test_Recall']*100:.1f}% destinasi Unggulan (Test F1 {best_row['Test_F1']:.4f}), "
        f"sedangkan KNN (k=3, StandardScaler) unggul pada Precision ({knn_row['Test_Precision']*100:.1f}%) "
        f"dan ROC-AUC ({knn_row['Test_ROC_AUC']:.4f}).",
        title="Bukti accuracy trap pada data tidak seimbang",
        icon=":material/analytics:",
    )
    st.dataframe(
        eval_df,
        hide_index=True,
        column_config={
            "CV_Accuracy_Mean": st.column_config.NumberColumn("CV Acc", format="percent"),
            "CV_Accuracy_Std": st.column_config.NumberColumn("CV Acc Std", format="%.4f"),
            "CV_F1_Mean": st.column_config.NumberColumn("CV F1", format="%.4f"),
            "CV_F1_Std": st.column_config.NumberColumn("CV F1 Std", format="%.4f"),
            "Test_Accuracy": st.column_config.NumberColumn("Test Acc", format="percent"),
            "Test_Precision": st.column_config.NumberColumn("Precision", format="percent"),
            "Test_Recall": st.column_config.NumberColumn("Recall", format="percent"),
            "Test_F1": st.column_config.NumberColumn("Test F1", format="%.4f"),
            "Test_ROC_AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "Is_Best": st.column_config.CheckboxColumn("Terbaik"),
        },
        alt="Evaluasi lima model klasifikasi pada cross-validation dan data uji (n = 110)",
    )
    st.echarts_chart(
        model_comparison_option(eval_df),
        height=360,
        alt="Perbandingan CV F1, Test Accuracy, Precision, Recall, dan F1-Score di seluruh lima model",
    )


@st.fragment
def confusion_matrix_fragment() -> None:
    """Fragment interaktif Confusion Matrix agar pemilihan model tidak me-rerun halaman penuh."""
    with st.container(border=True, height="stretch"):
        st.subheader("Confusion matrix pada data uji (n = 110)", anchor=False)
        st.caption("Pilih model untuk memeriksa distribusi True Positive, False Positive, dan False Negative.")
        model_opts = eval_df["Model"].tolist()
        best_idx = int(np.where(eval_df["Is_Best"].values)[0][0])
        sel_cm_model = st.selectbox(
            "Model evaluasi",
            options=model_opts,
            index=best_idx,
            key="ev_cm_model",
        )
        sel_row = eval_df[eval_df["Model"] == sel_cm_model].iloc[0]
        tn_v, fp_v, fn_v, tp_v = int(sel_row["TN"]), int(sel_row["FP"]), int(sel_row["FN"]), int(sel_row["TP"])

        st.echarts_chart(
            confusion_matrix_option(tn_v, fp_v, fn_v, tp_v),
            height=300,
            key="ev_cm_chart",
            alt=f"Sebaran prediksi benar dan keliru {sel_cm_model}: TN={tn_v}, FP={fp_v}, FN={fn_v}, TP={tp_v}",
        )
        st.caption(
            f"Dampak kesalahan pada {sel_cm_model}: FP = {fp_v} destinasi Reguler ikut tertandai Unggulan, "
            f"sedangkan FN = {fn_v} destinasi Unggulan terlewat."
        )


@st.fragment
def tuning_curve_fragment() -> None:
    """Fragment interaktif kurva eksperimen hyperparameter Decision Tree dan KNN."""
    with st.container(border=True, height="stretch"):
        st.subheader("Kurva tuning hyperparameter (5-Fold CV)", anchor=False)
        st.caption("Validasi silang di data latih untuk memilih kedalaman pohon dan nilai k optimal.")
        curve_choice = st.segmented_control(
            "Algoritma tuning",
            options=["Decision Tree (max_depth)", "KNN (nilai k & scaler)"],
            default="Decision Tree (max_depth)",
            required=True,
            key="ev_tune_algo",
        )
        if curve_choice == "Decision Tree (max_depth)":
            cw_choice = st.segmented_control(
                "Bobot kelas (class_weight)",
                options=["balanced", "None"],
                default="balanced",
                required=True,
                key="ev_dt_cw",
            )
            st.echarts_chart(
                dt_tuning_option(depth_df, cw_choice),
                height=265,
                key="ev_dt_chart",
                alt=f"Perbandingan Train F1 dan Validation F1 Decision Tree untuk class_weight={cw_choice} dari depth 2 hingga None",
            )
            st.caption(
                "Pada mode balanced, max_depth=3 mencapai puncak optimal (Val F1 = 0,5244, gap 0,0784), "
                "sedangkan max_depth=None mengalami overfitting ekstrem (Train F1 = 1,0000)."
            )
        else:
            st.echarts_chart(
                knn_tuning_option(cv_df),
                height=310,
                key="ev_knn_chart",
                alt="Perbandingan 5-Fold CV F1-Score KNN antara StandardScaler dan MinMaxScaler untuk k=3 sampai 15",
            )
            st.caption(
                "StandardScaler unggul di seluruh nilai k karena outlier harga hingga Rp900rb. "
                "Konfigurasi terbaik berada pada k = 3 dengan StandardScaler (CV F1 = 0,4369)."
            )


c_left, c_right = st.columns([1.05, 1.2])
with c_left:
    confusion_matrix_fragment()
with c_right:
    tuning_curve_fragment()

with st.container(border=True):
    st.subheader("Tabel detail cross-validation dan eksperimen max_depth", anchor=False)
    st.caption("Data lengkap percobaan KNN, Naive Bayes (cv_results.csv), dan Decision Tree (eksperimen_max_depth.csv).")
    exp_tables = st.expander(
        "Tampilkan tabel detail CV dan max_depth",
        key="ev_exp_tables",
        on_change="rerun",
        icon=":material/table_view:",
    )
    if exp_tables.open:
        with exp_tables:
            t_c1, t_c2 = st.columns(2)
            with t_c1:
                st.markdown("**Hasil 5-Fold CV KNN & Naive Bayes**")
                st.dataframe(
                    cv_df,
                    hide_index=True,
                    alt="Detail hasil 5-Fold CV seluruh konfigurasi KNN dan GaussianNB",
                )
            with t_c2:
                st.markdown("**Hasil eksperimen max_depth Decision Tree**")
                st.dataframe(
                    depth_df,
                    hide_index=True,
                    alt="Detail eksperimen max_depth dan class_weight pada Decision Tree",
                )


@st.fragment
def threshold_simulator_fragment() -> None:
    """Fragment simulasi pergeseran threshold probabilitas pada data uji."""
    with st.container(border=True):
        st.subheader("Simulasi interaktif threshold probabilitas", anchor=False)
        st.caption("Geser ambang probabilitas untuk mengamati perubahan keseimbangan Precision dan Recall.")
        thr_models = [
            m for m in eval_df["Model"].tolist() if not m.startswith("Dummy") and m != "Decision Tree (depth=4, Default)"
        ]
        default_thr_idx = thr_models.index(str(best_row["Model"])) if str(best_row["Model"]) in thr_models else 0
        t_left, t_right = st.columns([1, 1.55])
        with t_left:
            sel_thr_model = st.selectbox(
                "Model untuk simulasi threshold",
                options=thr_models,
                index=default_thr_idx,
                key="ev_thr_model",
            )
            thr_val = st.slider(
                "Ambang probabilitas kelas Unggulan",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                key="ev_thr_slider",
            )
            y_true_arr = test_preds_df["y_true"].to_numpy()
            prob_col = f"prob_{safe_col_name(sel_thr_model)}"
            probs_arr = test_preds_df[prob_col].to_numpy()
            metrics = compute_threshold_metrics(y_true_arr, probs_arr, thr_val)

            with st.grid(2, gap="small"):
                st.metric("F1-Score", f"{metrics['F1-Score']:.4f}", delta=f"t = {thr_val:.2f}", delta_color="off", border=True, height="stretch")
                st.metric("Accuracy", f"{metrics['Accuracy']*100:.1f}%", delta=f"{metrics['TP'] + metrics['TN']} dari {len(y_true_arr)} benar", delta_color="off", border=True, height="stretch")
                st.metric("Precision", f"{metrics['Precision']*100:.1f}%", delta=f"FP = {metrics['FP']}", delta_color="off", border=True, height="stretch")
                st.metric("Recall", f"{metrics['Recall']*100:.1f}%", delta=f"TP = {metrics['TP']}, FN = {metrics['FN']}", delta_color="off", border=True, height="stretch")

        with t_right:
            curve_df = build_threshold_curve(y_true_arr, probs_arr)
            st.echarts_chart(
                threshold_curve_option(curve_df, thr_val),
                height=345,
                key="ev_thr_chart",
                alt=f"Perubahan Precision, Recall, F1-Score, dan Accuracy {sel_thr_model} dengan penanda pada threshold {thr_val:.2f}",
            )


threshold_simulator_fragment()

@st.fragment
def hidden_gems_fragment() -> None:
    """Fragment filter kota hidden gems agar tidak memicu rerun seluruh halaman."""
    hg_df = (
        df_all[(df_all["Target"] == 1) & (df_all["Pred_Best_Model"] == 1) & (df_all["In_Tour_Package"] == 0)]
        .sort_values(["Rating", "Prob_Unggulan", "Total_Reviews"], ascending=[False, False, False])
    )
    hg_cities = sorted(hg_df["City"].unique().tolist())
    sel_hg_city = st.pills(
        "Filter kota hidden gems",
        options=hg_cities,
        selection_mode="multi",
        key="ev_hg_city",
        help="Kosongkan untuk menampilkan seluruh kota hidden gems.",
    )
    hg_filtered = hg_df[hg_df["City"].isin(sel_hg_city)] if sel_hg_city else hg_df
    hg_display = hg_filtered[
        ["Place_Name", "City", "Category", "Price", "Rating", "Avg_Visitor_Age", "Total_Reviews", "Prob_Unggulan"]
    ].head(15)
    st.caption(f"Menampilkan {len(hg_display)} dari {len(hg_filtered)} kandidat hidden gems yang sesuai filter (maksimal 15 baris teratas).")
    st.dataframe(
        hg_display,
        hide_index=True,
        column_config={
            "Place_Name": st.column_config.TextColumn("Nama destinasi", pinned=True),
            "City": st.column_config.TextColumn("Kota"),
            "Category": st.column_config.TextColumn("Kategori"),
            "Price": st.column_config.NumberColumn("Harga tiket", format="Rp%,d"),
            "Rating": st.column_config.NumberColumn("Rating", format="%.1f"),
            "Avg_Visitor_Age": st.column_config.NumberColumn("Rata-rata usia", format="%.1f"),
            "Total_Reviews": st.column_config.NumberColumn("Ulasan", format="%d"),
            "Prob_Unggulan": st.column_config.ProgressColumn(
                "Prob. unggulan",
                min_value=0.0,
                max_value=1.0,
                format="percent",
            ),
        },
        alt="Daftar hingga 15 kandidat teratas destinasi Unggulan (hidden gems) yang belum masuk paket wisata",
    )


with st.container(border=True):
    st.subheader("Feature importance dan rekomendasi paket wisata", anchor=False)
    st.caption("Kontribusi fitur penggerak pada Decision Tree terbaik dan kandidat destinasi Unggulan yang belum masuk paket.")
    fi_c1, fi_c2 = st.columns(2)
    with fi_c1:
        st.markdown("**Gini feature importance (agregasi)**")
        st.echarts_chart(
            feature_importance_option(fi_df, "Gini_Importance_Agg", "Gini Importance", color=COLOR_PRIMARY),
            height=315,
            alt="Peringkat kontribusi fitur Gini Importance pada Decision Tree terbaik, dipimpin oleh Price (0,582)",
        )
    with fi_c2:
        st.markdown("**Permutation importance pada X_test (penurunan F1)**")
        st.echarts_chart(
            feature_importance_option(fi_df, "Perm_Importance_Mean", "Mean Penurunan F1", color=COLOR_ACCENT),
            height=315,
            alt="Peringkat penurunan F1-Score saat fitur diacak pada data uji (Permutation Importance)",
        )

    st.info(
        "Price menyumbang Gini Importance terbesar (58,2%) dengan pola efek harga berbentuk U "
        "(gratis atau murah <= Rp5.500 serta premium non-taman hiburan > Rp45.000 paling berpeluang Unggulan). "
        "Dari sisi kurasi paket, 44 dari 130 destinasi Unggulan (33,8%) belum tercantum di package_tourism.csv "
        "dan model terbaik menjaring 32 kandidat hidden gems.",
        title="Temuan bisnis utama",
        icon=":material/lightbulb:",
    )

    hidden_gems_fragment()
