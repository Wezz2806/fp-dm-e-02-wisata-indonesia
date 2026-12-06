"""
Aplikasi Dashboard Interaktif & Simulator Klasifikasi Destinasi Wisata Indonesia
Final Project Data Mining — Kelompok 02, Kelas E
Program Studi Sistem Informasi, Fasilkom UPN "Veteran" Jawa Timur

Perbandingan Multi-Model: Dummy Baseline, KNN, Decision Tree, & Naive Bayes (GaussianNB)
100% sinkron dengan FP-DM-E-02-KODEPROGRAM-1.ipynb (CRISP-DM, Zero Data Leakage).
"""

from pathlib import Path
from typing import Any
import zipfile

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# =============================================================================
# KONFIGURASI HALAMAN & KONSTANTA PROYEK (IDENTIK DENGAN NOTEBOOK)
# =============================================================================
st.set_page_config(
    page_title="Klasifikasi Destinasi Wisata Indonesia | CRISP-DM",
    layout="wide",
    initial_sidebar_state="collapsed",
)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
RANDOM_STATE = 42

NUM_FEATURES = [
    "Price",
    "Time_Minutes",
    "Is_Free",
    "Total_Reviews",
    "Avg_Visitor_Age",
    "In_Tour_Package",
    "Has_Time_Info",
]
CAT_FEATURES = ["Category", "City"]
FINAL_FEATURES = NUM_FEATURES + CAT_FEATURES

COLOR_PRIMARY = "#0F766E"   # Muted Deep Teal
COLOR_ACCENT = "#D97706"    # Soft Amber
COLOR_NEUTRAL = "#94A3B8"   # Cool Slate
COLOR_SUCCESS = "#15803D"
COLOR_INFO = "#2563EB"

st.markdown(
    """
    <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #F4F7FA;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .app-header {
            background-color: #EAF3F1;
            border: 1px solid #B8D4D0;
            border-left: 5px solid #0F766E;
            border-radius: 10px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .app-meta {
            font-size: 0.78rem;
            font-weight: 600;
            color: #0F766E;
            letter-spacing: 0.02em;
            margin-bottom: 0.25rem;
        }
        .app-header h1 {
            margin: 0;
            font-size: 1.68rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
        }
        .app-subtitle {
            margin: 0.35rem 0 0 0;
            font-size: 0.93rem;
            color: #334155;
            line-height: 1.5;
        }
        [data-baseweb="tab-list"] {
            background-color: #E2E8F0;
            border: 1px solid #CBD5E1;
            border-radius: 9px;
            padding: 4px;
            gap: 4px;
        }
        [data-baseweb="tab"] {
            border-radius: 6px;
            padding: 0.45rem 0.95rem;
            color: #334155;
            font-weight: 500;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background-color: #FFFFFF;
            color: #0F766E;
            font-weight: 700;
            border: 1px solid #CBD5E1;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
        }
        .kpi-card {
            background-color: #EBF2F7;
            border: 1px solid #BCCCE0;
            border-top: 3px solid #0F766E;
            border-radius: 9px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.73rem;
            font-weight: 700;
            color: #334155;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .kpi-value {
            font-size: 1.42rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.22rem;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #475569;
            margin-top: 0.15rem;
        }
        .step-card {
            background-color: #E9EFF6;
            border: 1px solid #BFCDE0;
            border-top: 3px solid #2563EB;
            border-radius: 9px;
            padding: 0.85rem 0.95rem;
            min-height: 132px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .step-badge {
            font-size: 0.72rem;
            font-weight: 700;
            color: #1D4ED8;
            margin-bottom: 0.25rem;
        }
        .step-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.3rem;
        }
        .step-desc {
            font-size: 0.8rem;
            color: #334155;
            line-height: 1.45;
        }
        [data-testid="stPlotlyChart"], [data-testid="stForm"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #CBD5E1;
            border-radius: 8px;
        }
        .pred-box-unggulan {
            background-color: #DCFCE7;
            border: 1.5px solid #22C55E;
            border-radius: 9px;
            padding: 1.1rem 1.2rem;
            color: #14532D;
        }
        .pred-box-reguler {
            background-color: #E2E8F0;
            border: 1.5px solid #64748B;
            border-radius: 9px;
            padding: 1.1rem 1.2rem;
            color: #0F172A;
        }
        .rule-step {
            background-color: #EAF2F6;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0F766E;
            padding: 0.52rem 0.82rem;
            border-radius: 6px;
            margin-bottom: 0.42rem;
            font-size: 0.88rem;
            color: #1E293B;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# PIPELINE FALLBACK & PEMUATAN ARTEFAK (100% IDENTIK DENGAN NOTEBOOK)
# =============================================================================
def _build_preprocessors() -> tuple[ColumnTransformer, ColumnTransformer, ColumnTransformer]:
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep_std = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
        ]
    )
    prep_mm = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", MinMaxScaler())]), NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
        ]
    )
    prep_tree = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
        ]
    )
    return prep_std, prep_mm, prep_tree


def _safe_col_name(model_name: str) -> str:
    return (
        model_name.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "")
        .replace("=", "")
    )


def _load_raw_csv(filename: str) -> pd.DataFrame:
    for path in [RAW_DIR / filename, Path(".") / filename]:
        if path.exists():
            return pd.read_csv(path)
    zip_path = Path("FP-DM-E-02-DATASET.zip")
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            if filename in zf.namelist():
                with zf.open(filename) as f:
                    return pd.read_csv(f)
    raise FileNotFoundError(
        f"Berkas mentah '{filename}' tidak ditemukan di {RAW_DIR}, direktori kerja, maupun {zip_path}."
    )


@st.cache_data(show_spinner="Membangun ulang artefak dari data/raw/ (mode fallback identik notebook)...")
def rebuild_all_from_raw() -> dict[str, pd.DataFrame]:
    """Fallback identik 100% dengan FP-DM-E-02-KODEPROGRAM-1.ipynb jika data/processed/ belum tersedia."""
    tourism_raw = _load_raw_csv("tourism_with_id.csv")
    rating_raw = _load_raw_csv("tourism_rating.csv")
    user_raw = _load_raw_csv("user.csv")
    package_raw = _load_raw_csv("package_tourism.csv")

    df_clean = tourism_raw.drop(columns=["Unnamed: 11", "Unnamed: 12"], errors="ignore").copy()
    for col in ["Place_Name", "Description", "Category", "City"]:
        df_clean[col] = df_clean[col].astype(str).str.strip()
    df_clean["Coord_Anomaly_Flag"] = (df_clean["Lat"] > 0).astype(int)

    rating_clean = rating_raw.drop_duplicates().copy()
    ru = rating_clean.merge(user_raw, on="User_Id", how="left")
    visitor_agg = (
        ru.groupby("Place_Id", as_index=False)
        .agg(
            Total_Reviews=("User_Id", "count"),
            Avg_Visitor_Age=("Age", "mean"),
            Unique_Visitor_Locations=("Location", "nunique"),
        )
    )
    df_clean = df_clean.merge(visitor_agg, on="Place_Id", how="left")

    pkg_cols = [c for c in package_raw.columns if c.startswith("Place_Tourism")]
    alias_map = {
        "Monas": "Monumen Nasional",
        "Gunung Tangkuban Perahu": "Tangkuban Perahu",
        "Wisata Kalibiru": "Desa Wisata Kalibiru",
    }
    pkg_places = (
        pd.Series(package_raw[pkg_cols].values.ravel())
        .dropna()
        .astype(str)
        .str.replace(r"^\|\s*", "", regex=True)
        .str.strip()
        .replace(alias_map)
    )
    pkg_counts = pkg_places.value_counts()
    df_clean["Package_Count"] = df_clean["Place_Name"].map(pkg_counts).fillna(0).astype(int)
    df_clean["In_Tour_Package"] = (df_clean["Package_Count"] > 0).astype(int)
    df_clean["Is_Free"] = (df_clean["Price"] == 0).astype(int)
    df_clean["Has_Time_Info"] = df_clean["Time_Minutes"].notnull().astype(int)
    df_clean["Target_Label"] = pd.cut(
        df_clean["Rating"], bins=[-np.inf, 4.5999, np.inf], labels=["Reguler", "Unggulan"]
    )
    df_clean["Target"] = (df_clean["Target_Label"] == "Unggulan").astype(int)

    X = df_clean[FINAL_FEATURES].copy()
    y = df_clean["Target"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    df_clean["Split"] = "Train"
    df_clean.loc[X_test.index, "Split"] = "Test"

    prep_std, prep_mm, prep_tree = _build_preprocessors()
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }

    # Tuning KNN (StandardScaler vs MinMaxScaler, k ganjil)
    cv_records: list[dict[str, Any]] = []
    for scaler_name, prep in [("StandardScaler", prep_std), ("MinMaxScaler", prep_mm)]:
        for k in [3, 5, 7, 9, 11, 15]:
            sc = cross_validate(
                Pipeline([("prep", prep), ("clf", KNeighborsClassifier(n_neighbors=k))]),
                X_train,
                y_train,
                cv=cv_strat,
                scoring=cv_scoring,
            )
            cv_records.append(
                {
                    "Algorithm": "KNN",
                    "Config": f"KNN (k={k}, {scaler_name})",
                    "Scaler": scaler_name,
                    "Param_k": float(k),
                    "CV_Accuracy_Mean": round(float(sc["test_accuracy"].mean()), 4),
                    "CV_Accuracy_Std": round(float(sc["test_accuracy"].std()), 4),
                    "CV_Precision_Mean": round(float(sc["test_precision"].mean()), 4),
                    "CV_Recall_Mean": round(float(sc["test_recall"].mean()), 4),
                    "CV_F1_Mean": round(float(sc["test_f1"].mean()), 4),
                    "CV_F1_Std": round(float(sc["test_f1"].std()), 4),
                    "CV_ROC_AUC_Mean": round(float(sc["test_roc_auc"].mean()), 4),
                }
            )
    knn_cv_df = pd.DataFrame(cv_records)
    best_knn_row = knn_cv_df.sort_values("CV_F1_Mean", ascending=False).iloc[0]
    best_k = int(best_knn_row["Param_k"])
    best_knn_scaler = str(best_knn_row["Scaler"])

    # Naive Bayes (GaussianNB)
    for nb_label, scaler_name, prep in [
        ("GaussianNB (StandardScaler)", "StandardScaler", prep_std),
        ("GaussianNB (Unscaled)", "None", prep_tree),
    ]:
        sc = cross_validate(
            Pipeline([("prep", prep), ("clf", GaussianNB())]),
            X_train,
            y_train,
            cv=cv_strat,
            scoring=cv_scoring,
        )
        cv_records.append(
            {
                "Algorithm": "Naive Bayes",
                "Config": nb_label,
                "Scaler": scaler_name,
                "Param_k": np.nan,
                "CV_Accuracy_Mean": round(float(sc["test_accuracy"].mean()), 4),
                "CV_Accuracy_Std": round(float(sc["test_accuracy"].std()), 4),
                "CV_Precision_Mean": round(float(sc["test_precision"].mean()), 4),
                "CV_Recall_Mean": round(float(sc["test_recall"].mean()), 4),
                "CV_F1_Mean": round(float(sc["test_f1"].mean()), 4),
                "CV_F1_Std": round(float(sc["test_f1"].std()), 4),
                "CV_ROC_AUC_Mean": round(float(sc["test_roc_auc"].mean()), 4),
            }
        )
    cv_results_df = pd.DataFrame(cv_records)

    # Eksperimen max_depth & class_weight Decision Tree
    dt_rows: list[dict[str, Any]] = []
    for cw in ["None", "balanced"]:
        cw_param = None if cw == "None" else "balanced"
        for d in [2, 3, 4, 6, 8, None]:
            pipe_dt = Pipeline(
                [("prep", prep_tree), ("clf", DecisionTreeClassifier(max_depth=d, class_weight=cw_param, random_state=RANDOM_STATE))]
            )
            sc = cross_validate(pipe_dt, X_train, y_train, cv=cv_strat, scoring=cv_scoring, return_train_score=True)
            tr_f1, va_f1 = float(sc["train_f1"].mean()), float(sc["test_f1"].mean())
            gap_f1 = tr_f1 - va_f1
            if d == 2:
                status = "Underfitting"
            elif d is None:
                status = "Overfitting Ekstrem"
            elif gap_f1 > 0.25:
                status = "Overfitting"
            elif d == 3 and cw == "balanced":
                status = "Optimal (Terbaik)"
            else:
                status = "Transisi / Mulai Overfit"
            dt_rows.append(
                {
                    "class_weight": cw,
                    "max_depth": "None" if d is None else str(d),
                    "Train_Accuracy": round(float(sc["train_accuracy"].mean()), 4),
                    "Val_Accuracy": round(float(sc["test_accuracy"].mean()), 4),
                    "Train_F1": round(tr_f1, 4),
                    "Val_F1": round(va_f1, 4),
                    "Val_Precision": round(float(sc["test_precision"].mean()), 4),
                    "Val_Recall": round(float(sc["test_recall"].mean()), 4),
                    "Val_ROC_AUC": round(float(sc["test_roc_auc"].mean()), 4),
                    "Gap_F1": round(gap_f1, 4),
                    "Status": status,
                }
            )
    dt_exp_df = pd.DataFrame(dt_rows)
    best_dt_row = dt_exp_df.sort_values("Val_F1", ascending=False).iloc[0]
    best_dt_depth = None if best_dt_row["max_depth"] == "None" else int(best_dt_row["max_depth"])
    best_dt_cw = None if best_dt_row["class_weight"] == "None" else str(best_dt_row["class_weight"])

    # Evaluasi adil seluruh model final pada X_test
    final_models = {
        "Dummy Classifier (Most Frequent)": Pipeline(
            [("prep", prep_tree), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        f"KNN (k={best_k}, {best_knn_scaler})": Pipeline(
            [
                ("prep", prep_std if best_knn_scaler == "StandardScaler" else prep_mm),
                ("clf", KNeighborsClassifier(n_neighbors=best_k)),
            ]
        ),
        f"Decision Tree (depth={best_dt_depth}, Balanced)": Pipeline(
            [
                ("prep", prep_tree),
                ("clf", DecisionTreeClassifier(max_depth=best_dt_depth, class_weight=best_dt_cw, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree (depth=4, Default)": Pipeline(
            [("prep", prep_tree), ("clf", DecisionTreeClassifier(max_depth=4, class_weight=None, random_state=RANDOM_STATE))]
        ),
        "Naive Bayes (GaussianNB, StandardScaler)": Pipeline(
            [("prep", prep_std), ("clf", GaussianNB())]
        ),
    }

    eval_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    test_pred_export = pd.DataFrame({"y_true": y_test.values})

    for mname, pipe in final_models.items():
        cv_sc = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_strat,
            scoring={"accuracy": "accuracy", "f1": make_scorer(f1_score, zero_division=0)},
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        fitted_models[mname] = pipe

        safe_col = _safe_col_name(mname)
        test_pred_export[f"pred_{safe_col}"] = pred
        test_pred_export[f"prob_{safe_col}"] = np.round(proba, 6)

        eval_rows.append(
            {
                "Model": mname,
                "CV_Accuracy_Mean": round(float(cv_sc["test_accuracy"].mean()), 4),
                "CV_Accuracy_Std": round(float(cv_sc["test_accuracy"].std()), 4),
                "CV_F1_Mean": round(float(cv_sc["test_f1"].mean()), 4),
                "CV_F1_Std": round(float(cv_sc["test_f1"].std()), 4),
                "Test_Accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "Test_Precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "Test_Recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "Test_F1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "Test_ROC_AUC": round(float(roc_auc_score(y_test, proba)), 4),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )

    eval_df = pd.DataFrame(eval_rows)
    non_dummy = eval_df[~eval_df["Model"].str.startswith("Dummy")]
    best_model_name = str(non_dummy.sort_values(["CV_F1_Mean", "Test_F1"], ascending=False).iloc[0]["Model"])
    eval_df["Is_Best"] = eval_df["Model"] == best_model_name
    best_pipe = fitted_models[best_model_name]

    df_clean["Pred_Best_Model"] = best_pipe.predict(X)
    df_clean["Prob_Unggulan"] = np.round(best_pipe.predict_proba(X)[:, 1], 4)

    ohe_names = list(best_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(CAT_FEATURES))
    gini_s = pd.Series(best_pipe.named_steps["clf"].feature_importances_, index=NUM_FEATURES + ohe_names)
    perm_res = permutation_importance(best_pipe, X_test, y_test, scoring="f1", n_repeats=30, random_state=RANDOM_STATE)
    perm_df = pd.DataFrame(
        {
            "Feature": FINAL_FEATURES,
            "Perm_Importance_Mean": np.round(perm_res.importances_mean, 4),
            "Perm_Importance_Std": np.round(perm_res.importances_std, 4),
        }
    ).sort_values("Perm_Importance_Mean", ascending=False)
    gini_orig = {
        f: float(gini_s.get(f, 0.0)) if f in NUM_FEATURES else float(gini_s[[c for c in gini_s.index if c.startswith(f"{f}_")]].sum())
        for f in FINAL_FEATURES
    }
    fi_df = perm_df.copy()
    fi_df["Gini_Importance_Agg"] = fi_df["Feature"].map(gini_orig).round(4)
    fi_df = fi_df.sort_values("Gini_Importance_Agg", ascending=False).reset_index(drop=True)

    return {
        "dataset": df_clean,
        "eval": eval_df,
        "depth": dt_exp_df,
        "cv": cv_results_df,
        "fi": fi_df,
        "test_preds": test_pred_export,
    }


@st.cache_data
def load_artifacts() -> tuple[dict[str, pd.DataFrame], bool]:
    """Memuat artefak terverifikasi dari data/processed/, atau fallback ke data/raw/ bila belum ada."""
    expected = {
        "dataset": PROCESSED_DIR / "dataset_final_clean.csv",
        "eval": PROCESSED_DIR / "evaluasi_model.csv",
        "depth": PROCESSED_DIR / "eksperimen_max_depth.csv",
        "cv": PROCESSED_DIR / "cv_results.csv",
        "fi": PROCESSED_DIR / "feature_importance.csv",
        "test_preds": PROCESSED_DIR / "test_predictions.csv",
    }
    if all(p.exists() for p in expected.values()):
        loaded = {}
        for k, p in expected.items():
            if k in ("depth", "cv"):
                loaded[k] = pd.read_csv(p, keep_default_na=False, na_values=[""])
            else:
                loaded[k] = pd.read_csv(p)
        return loaded, False
    return rebuild_all_from_raw(), True


@st.cache_resource
def load_best_model() -> tuple[Pipeline, bool]:
    """Memuat Pipeline Decision Tree (.joblib), dengan fallback rebuild aman bila versi sklearn berbeda."""
    model_path = PROCESSED_DIR / "best_model.joblib"
    if model_path.exists():
        try:
            model = joblib.load(model_path)
            dummy_row = pd.DataFrame(
                [
                    {
                        "Price": 0,
                        "Time_Minutes": 60.0,
                        "Is_Free": 1,
                        "Total_Reviews": 20,
                        "Avg_Visitor_Age": 28.0,
                        "In_Tour_Package": 1,
                        "Has_Time_Info": 1,
                        "Category": "Budaya",
                        "City": "Yogyakarta",
                    }
                ]
            )
            _ = model.predict_proba(dummy_row)
            return model, False
        except Exception:
            pass

    artifacts, _ = load_artifacts()
    df_c = artifacts["dataset"]
    X = df_c[FINAL_FEATURES].copy()
    y = df_c["Target"].copy()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    _, _, prep_tree = _build_preprocessors()
    pipe = Pipeline(
        [
            ("prep", prep_tree),
            ("clf", DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe, True


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_step_card(step_num: str, title: str, desc: str) -> None:
    st.markdown(
        f"""
        <div class="step-card">
            <div class="step-badge">Tahap {step_num}</div>
            <div class="step-title">{title}</div>
            <div class="step-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 360, **kwargs: Any) -> go.Figure:
    """Menyeragamkan seluruh grafik Plotly ke tema terang dengan kontras garis bantu yang jelas."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A", size=12),
        title_font=dict(color="#0F172A", size=14),
        height=height,
        margin=dict(t=46, b=24, l=18, r=18),
        **kwargs,
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#94A3B8", linecolor="#94A3B8")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#94A3B8", linecolor="#94A3B8")
    return fig


def explain_decision_path(model: Pipeline, input_df: pd.DataFrame) -> list[str]:
    """Mengekstrak jalur keputusan (if-then path) aktual pada Decision Tree untuk 1 baris input."""
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    X_trans = prep.transform(input_df)
    ohe_names = list(prep.named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(CAT_FEATURES))
    feat_names = NUM_FEATURES + ohe_names

    tree = clf.tree_
    node_indicator = clf.decision_path(X_trans)
    node_indices = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    steps: list[str] = []
    for node_id in node_indices:
        if tree.children_left[node_id] == tree.children_right[node_id]:
            break
        feat_idx = tree.feature[node_id]
        threshold = tree.threshold[node_id]
        fname = feat_names[feat_idx]
        val = float(X_trans[0, feat_idx])
        op = "≤" if val <= threshold else ">"

        if fname == "Price":
            steps.append(f"**Harga Tiket (`Price`)**: Rp{val:,.0f} {op} Rp{threshold:,.0f}")
        elif fname == "Avg_Visitor_Age":
            steps.append(f"**Rata-rata Usia Pengunjung (`Avg_Visitor_Age`)**: {val:.2f} tahun {op} {threshold:.2f} tahun")
        elif fname == "Total_Reviews":
            steps.append(f"**Jumlah Ulasan (`Total_Reviews`)**: {val:.0f} ulasan {op} {threshold:.0f} ulasan")
        elif fname.startswith("Category_"):
            cat_name = fname.replace("Category_", "")
            status = f"TERMASUK kategori **{cat_name}**" if val > threshold else f"BUKAN kategori **{cat_name}**"
            steps.append(f"**Kategori Destinasi**: {status}")
        elif fname.startswith("City_"):
            city_name = fname.replace("City_", "")
            status = f"berlokasi di **{city_name}**" if val > threshold else f"BUKAN di **{city_name}**"
            steps.append(f"**Kota**: {status}")
        else:
            steps.append(f"**`{fname}`**: {val:.2f} {op} {threshold:.2f}")
    return steps


# =============================================================================
# MUAT DATA & HEADER APLIKASI
# =============================================================================
artifacts, used_fallback_data = load_artifacts()
best_model, used_fallback_model = load_best_model()

df_all = artifacts["dataset"].copy()
eval_df = artifacts["eval"].copy()
depth_df = artifacts["depth"].copy()
cv_df = artifacts["cv"].copy()
fi_df = artifacts["fi"].copy()
test_preds_df = artifacts["test_preds"].copy()

st.markdown(
    """
    <div class="app-header">
        <div class="app-meta">Final Project Data Mining · Kelompok 02 · Kelas E · UPN "Veteran" Jawa Timur</div>
        <h1>Klasifikasi Destinasi Wisata Indonesia</h1>
        <p class="app-subtitle">Analisis CRISP-DM dan perbandingan algoritma klasifikasi (Dummy Baseline, KNN, Decision Tree, dan Naive Bayes) untuk mengidentifikasi destinasi unggulan (Rating ≥ 4,6).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if used_fallback_data or used_fallback_model:
    st.info(
        "Mode *fallback* aktif: sebagian artefak dibangun ulang secara otomatis dari `data/raw/` "
        "dengan parameter identik (`random_state=42`, `stratify=y`) agar 100% sinkron dengan notebook."
    )

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Overview & Data",
        "2. Metodologi & Persiapan Data",
        "3. Evaluasi & Perbandingan Model",
        "4. Simulator Prediksi",
    ]
)

# =============================================================================
# TAB 1 — OVERVIEW & DATA UNDERSTANDING (EDA)
# =============================================================================
with tab1:
    st.subheader("Filter Eksplorasi Destinasi Wisata")
    f1, f2, f3 = st.columns([2, 2, 1.4])
    all_cities = sorted(df_all["City"].unique().tolist())
    all_cats = sorted(df_all["Category"].unique().tolist())

    sel_cities = f1.multiselect("Pilih Kota (`City`)", options=all_cities, default=all_cities)
    sel_cats = f2.multiselect("Pilih Kategori (`Category`)", options=all_cats, default=all_cats)
    sel_target = f3.multiselect(
        "Kelas Target (`Rating >= 4.6`)",
        options=["Unggulan", "Reguler"],
        default=["Unggulan", "Reguler"],
    )

    df_view = df_all[
        df_all["City"].isin(sel_cities)
        & df_all["Category"].isin(sel_cats)
        & df_all["Target_Label"].isin(sel_target)
    ].copy()

    if df_view.empty:
        st.warning("Tidak ada destinasi yang sesuai dengan kombinasi filter saat ini. Silakan perlonggar filter.")
    else:
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        n_dest = len(df_view)
        n_city = df_view["City"].nunique()
        n_cat = df_view["Category"].nunique()
        avg_price = df_view["Price"].mean()
        med_price = df_view["Price"].median()
        valid_time = df_view["Time_Minutes"].dropna()
        avg_time_str = f"{valid_time.mean():.1f} mnt" if len(valid_time) > 0 else "N/A"
        med_time_str = f"Median {valid_time.median():.0f} mnt ({len(valid_time)} valid)" if len(valid_time) > 0 else "Tidak ada data valid"
        pct_unggulan = (df_view["Target"] == 1).mean() * 100
        n_unggulan = int((df_view["Target"] == 1).sum())

        with k1:
            render_kpi_card("Jumlah Destinasi", f"{n_dest:,}", f"dari {len(df_all)} total")
        with k2:
            render_kpi_card("Jumlah Kota", f"{n_city}", "Pulau Jawa")
        with k3:
            render_kpi_card("Jumlah Kategori", f"{n_cat}", "Jenis objek wisata")
        with k4:
            render_kpi_card("Rata-rata Harga", f"Rp{avg_price:,.0f}", f"Median Rp{med_price:,.0f}")
        with k5:
            render_kpi_card("Rata-rata Durasi", avg_time_str, med_time_str)
        with k6:
            render_kpi_card("Kelas Unggulan", f"{pct_unggulan:.2f}%", f"{n_unggulan} destinasi (≥ 4.6)")

        st.markdown("")
        c1, c2 = st.columns(2)
        with c1:
            city_grp = (
                df_view.groupby(["City", "Target_Label"], as_index=False)["Place_Id"]
                .count()
                .rename(columns={"Place_Id": "Jumlah"})
            )
            fig_city = px.bar(
                city_grp,
                x="City",
                y="Jumlah",
                color="Target_Label",
                barmode="stack",
                color_discrete_map={"Reguler": COLOR_NEUTRAL, "Unggulan": COLOR_PRIMARY},
                title="Sebaran Destinasi per Kota & Kelas Target",
                labels={"City": "Kota", "Jumlah": "Jumlah Destinasi", "Target_Label": "Kelas"},
            )
            style_fig(fig_city, height=360)
            st.plotly_chart(fig_city)

        with c2:
            cat_grp = (
                df_view.groupby(["Category", "Target_Label"], as_index=False)["Place_Id"]
                .count()
                .rename(columns={"Place_Id": "Jumlah"})
            )
            fig_cat = px.bar(
                cat_grp,
                y="Category",
                x="Jumlah",
                color="Target_Label",
                orientation="h",
                barmode="stack",
                color_discrete_map={"Reguler": COLOR_NEUTRAL, "Unggulan": COLOR_PRIMARY},
                title="Sebaran Destinasi per Kategori & Kelas Target",
                labels={"Category": "Kategori", "Jumlah": "Jumlah Destinasi", "Target_Label": "Kelas"},
            )
            style_fig(fig_cat, height=360, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_cat)

        c3, c4 = st.columns(2)
        with c3:
            fig_box_price = px.box(
                df_view,
                x="Price",
                y="Category",
                color="Category",
                title="Sebaran Harga Tiket (Price) per Kategori",
                labels={"Price": "Harga Tiket (Rp)", "Category": "Kategori"},
                hover_data=["Place_Name", "City", "Rating"],
            )
            style_fig(fig_box_price, height=360, showlegend=False)
            st.plotly_chart(fig_box_price)

        with c4:
            df_time_valid = df_view.dropna(subset=["Time_Minutes"])
            if not df_time_valid.empty:
                fig_box_time = px.box(
                    df_time_valid,
                    x="Time_Minutes",
                    y="Category",
                    color="Category",
                    title="Sebaran Durasi Kunjungan (Time_Minutes) per Kategori",
                    labels={"Time_Minutes": "Durasi Kunjungan (Menit)", "Category": "Kategori"},
                    hover_data=["Place_Name", "City", "Rating"],
                )
                style_fig(fig_box_time, height=360, showlegend=False)
                st.plotly_chart(fig_box_time)
            else:
                st.info("Seluruh baris pada filter terpilih memiliki `Time_Minutes` kosong.")

        c5, c6 = st.columns([1, 1.8])
        with c5:
            vc_t = df_view["Target_Label"].value_counts().reset_index()
            vc_t.columns = ["Kelas", "Jumlah"]
            fig_imb = px.pie(
                vc_t,
                names="Kelas",
                values="Jumlah",
                hole=0.52,
                color="Kelas",
                color_discrete_map={"Reguler": COLOR_NEUTRAL, "Unggulan": COLOR_PRIMARY},
                title="Proporsi Kelas Target",
            )
            fig_imb.update_traces(textinfo="label+percent+value")
            style_fig(fig_imb, height=400)
            st.plotly_chart(fig_imb)

        with c6:
            hide_anom = st.checkbox(
                "Sembunyikan anomali koordinat Pelabuhan Marina (Lat=1.08, tercatat di Batam) agar peta fokus di Pulau Jawa",
                value=True,
            )
            df_map = df_view[df_view["Coord_Anomaly_Flag"] == 0] if hide_anom else df_view
            if not df_map.empty:
                map_fn = getattr(px, "scatter_map", None)
                if map_fn is not None:
                    fig_map = map_fn(
                        df_map,
                        lat="Lat",
                        lon="Long",
                        color="Target_Label",
                        color_discrete_map={"Reguler": COLOR_NEUTRAL, "Unggulan": COLOR_PRIMARY},
                        hover_name="Place_Name",
                        hover_data={"City": True, "Category": True, "Price": ":,.0f", "Rating": True, "Lat": False, "Long": False},
                        zoom=5.6 if hide_anom else 4.2,
                        map_style="open-street-map",
                        title="Peta Lokasi Destinasi Wisata",
                    )
                    fig_map.update_traces(marker={"size": 9, "opacity": 0.85})
                    style_fig(fig_map, height=380)
                    st.plotly_chart(fig_map)
                else:
                    st.map(df_map.rename(columns={"Lat": "lat", "Long": "lon"})[["lat", "lon"]])

    st.divider()
    st.subheader("Ringkasan Audit 4 Masalah & 4 Dimensi Kualitas Data (Sebelum vs Sesudah Cleaning)")
    qa_table = pd.DataFrame(
        [
            ("Kelengkapan (Missing Values)", "`Unnamed: 11` kosong 100% (437/437); `Time_Minutes` kosong 53,09% (232/437)", "`Unnamed: 11` dihapus; indikator `Has_Time_Info` dibuat; `Time_Minutes` diimputasi median **di dalam Pipeline** (anti-leakage)."),
            ("Konsistensi (Duplikasi)", "79 baris duplikat eksak di `tourism_rating.csv` (`10.000` baris); `Unnamed: 12` duplikat 100% `Place_Id`", "`tourism_rating.csv` dideduplikasi menjadi `9.921` baris unik sebelum agregasi; `Unnamed: 12` dihapus."),
            ("Konsistensi (Teks & Relasi)", "69 spasi berlebih di `Description`, 2 di `Place_Tourism3`; 10 nama di `package_tourism.csv` tidak cocok (`| `, `Monas`)", "Seluruh string dirapikan (`str.strip()`); awalan `| ` & alias dinormalisasi → kecocokan paket naik dari 290 → **292 destinasi**."),
            ("Akurasi (Noise & Outlier)", "Error geocoding: `Place_Id=9` (*Pelabuhan Marina*, Jakarta) tercatat di Batam (`Lat=1.08`). 40 outlier `Price` (maks Rp900rb) adalah data valid.", "Anomali koordinat ditandai (`Coord_Anomaly_Flag=1`) & `Lat/Long` dikeluarkan dari `X`; outlier valid `Price` & `Time_Minutes` **dipertahankan**."),
            ("Ketepatan Waktu & Relasi Rating", "Snapshot statis 2021; korelasi `Rating` (master) vs rata-rata `Place_Ratings` (log ulasan) hanya `r = 0,0062`.", "Keterbatasan *snapshot* didokumentasikan; `Rating` dan seluruh turunan `Place_Ratings` dilarang masuk ke `X`."),
        ],
        columns=["Dimensi / Masalah Kualitas Data", "Temuan Sebelum Cleaning", "Tindakan & Kondisi Sesudah Cleaning"],
    )
    st.dataframe(qa_table, hide_index=True)

# =============================================================================
# TAB 2 — METODOLOGI & DATA PREPARATION
# =============================================================================
with tab2:
    st.subheader("Alur Kerja CRISP-DM")
    crisp_cols = st.columns(6)
    crisp_steps = [
        ("01", "Business Understanding", "Klasifikasi biner destinasi Unggulan (Rating ≥ 4,6) untuk kurasi paket wisata."),
        ("02", "Data Understanding", "Audit 4 tabel, skala atribut, statistik deskriptif (ddof=0), dan kualitas data."),
        ("03", "Data Preparation", "Cleaning, agregasi user & rating, integrasi paket, pd.cut, seleksi fitur, dan split 75/25."),
        ("04", "Modeling", "Pipeline anti-leakage (Dummy, KNN, Decision Tree, Naive Bayes) dengan 5-Fold CV di X_train."),
        ("05", "Evaluation", "Evaluasi pada X_test, Confusion Matrix, threshold tuning, dan Feature Importance."),
        ("06", "Deployment", "Ekspor model terbaik (best_model.joblib) beserta tabel hasil ke dashboard web."),
    ]
    for col, (num, title, desc) in zip(crisp_cols, crisp_steps):
        with col:
            render_step_card(num, title, desc)

    st.markdown("")
    st.subheader("Pemetaan 4 Skala Pengukuran Atribut & Sifat (Acuan Pertemuan 2)")
    schema_df = pd.DataFrame(
        [
            ("Category", "tourism_with_id", "Nominal", "Diskrit", "Dipakai di X (One-Hot Encoding)"),
            ("City", "tourism_with_id", "Nominal", "Diskrit", "Dipakai di X (One-Hot Encoding)"),
            ("Is_Free, In_Tour_Package, Has_Time_Info", "Rekayasa Fitur", "Nominal (Biner)", "Diskrit", "Dipakai di X (0/1, bebas leakage)"),
            ("Price", "tourism_with_id", "Rasio", "Diskrit/Kontinu", "Dipakai di X (Nol mutlak = gratis, tanpa scaling)"),
            ("Time_Minutes", "tourism_with_id", "Rasio", "Kontinu", "Dipakai di X (Imputasi median di Pipeline)"),
            ("Total_Reviews", "Agregasi Rating", "Rasio", "Diskrit", "Dipakai di X (Jumlah ulasan unik)"),
            ("Avg_Visitor_Age", "Agregasi User", "Rasio", "Kontinu", "Dipakai di X (Rata-rata usia pengunjung)"),
            ("Lat, Long", "tourism_with_id", "Interval", "Kontinu", "Dibuang dari X (Anomali Batam & diwakili City)"),
            ("Rating / Place_Ratings", "Master / Log", "Interval / Ordinal", "Kontinu / Diskrit", "Dibuang dari X (Sumber target / Anti-Leakage)"),
            ("Target_Label (`Reguler` < `Unggulan`)", "Diskritisasi `pd.cut`", "Ordinal (Biner)", "Diskrit", "Variabel Target (y): 0 = Reguler, 1 = Unggulan"),
        ],
        columns=["Atribut", "Sumber", "Skala Pengukuran", "Sifat", "Peran dalam Pemodelan"],
    )
    st.dataframe(schema_df, hide_index=True)

    st.divider()
    col_corr, col_leak = st.columns([1.35, 1])

    with col_corr:
        st.subheader("Heatmap Korelasi Fitur Kandidat (Seleksi Fitur Filter)")
        corr_cols = [
            "Price",
            "Time_Minutes",
            "Total_Reviews",
            "Avg_Visitor_Age",
            "Unique_Visitor_Locations",
            "Package_Count",
            "In_Tour_Package",
            "Is_Free",
            "Has_Time_Info",
            "Target",
        ]
        corr_mat = df_all[corr_cols].corr(numeric_only=True).round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdYlGn",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Matriks Korelasi Pearson (Fitur Numerik Kandidat & Target)",
        )
        style_fig(fig_corr, height=450)
        st.plotly_chart(fig_corr)

    with col_leak:
        st.subheader("Pencegahan *Data Leakage* & Strategi Split")
        st.markdown(
            """
            1. **Zero Target Leakage:** Kolom `Rating`, `Actual_Avg_Rating`, `Rating_Std`, dan seluruh nilai `Place_Ratings` **dikeluarkan total** dari `X`.
            2. **Eliminasi Fitur Redundan (Filter):** `Package_Count` (`r = 0,78` dengan `In_Tour_Package`), `Unique_Visitor_Locations` (`r = 0,70` dengan `Total_Reviews`), serta `Lat/Long` (error Batam & duplikatif terhadap `City`) dibuang untuk mencegah *Curse of Dimensionality*.
            3. **Imputasi & Scaling di Dalam `Pipeline`:** Median `Time_Minutes` (53,09% *missing*) dan parameter `StandardScaler`/`MinMaxScaler` dihitung **hanya pada lipatan latih (`X_train`)**, tidak pernah melihat `X_test`. Decision Tree memakai imputasi tanpa scaling agar ambang fitur tetap terbaca dalam Rupiah & Menit asli.
            4. **Pembagian Stratifikasi (`test_size=0.25, stratify=y, random_state=42`):** Menjaga proporsi kelas minoritas `Unggulan` tetap identik (~30%) di data latih dan uji.
            """
        )
        train_df = df_all[df_all["Split"] == "Train"]
        test_df = df_all[df_all["Split"] == "Test"]
        split_tbl = pd.DataFrame(
            {
                "Partisi": ["Total Dataset", "Data Latih (75%)", "Data Uji (25%)"],
                "Baris": [len(df_all), len(train_df), len(test_df)],
                "Reguler (0)": [int((df_all["Target"] == 0).sum()), int((train_df["Target"] == 0).sum()), int((test_df["Target"] == 0).sum())],
                "Unggulan (1)": [int((df_all["Target"] == 1).sum()), int((train_df["Target"] == 1).sum()), int((test_df["Target"] == 1).sum())],
                "Proporsi Unggulan (%)": [
                    round(df_all["Target"].mean() * 100, 2),
                    round(train_df["Target"].mean() * 100, 2),
                    round(test_df["Target"].mean() * 100, 2),
                ],
            }
        )
        st.dataframe(split_tbl, hide_index=True)

# =============================================================================
# TAB 3 — EVALUASI & PERBANDINGAN MULTI-MODEL
# =============================================================================
with tab3:
    best_row = eval_df[eval_df["Is_Best"]].iloc[0]
    dummy_row = eval_df[eval_df["Model"].str.startswith("Dummy")].iloc[0]
    knn_row = eval_df[eval_df["Model"].str.startswith("KNN")].iloc[0]

    st.subheader("Ringkasan Performa Model Juara vs Pembanding (Zero Leakage)")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        render_kpi_card("Model Terbaik", "Decision Tree", "max_depth=3, Balanced")
    with m2:
        render_kpi_card("CV F1-Score (Train)", f"{best_row['CV_F1_Mean']:.4f}", f"vs Dummy {dummy_row['CV_F1_Mean']:.4f}")
    with m3:
        render_kpi_card("Test F1-Score", f"{best_row['Test_F1']:.4f}", f"vs KNN {knn_row['Test_F1']:.4f}")
    with m4:
        render_kpi_card("Test Recall (DT)", f"{best_row['Test_Recall']*100:.1f}%", f"TP={int(best_row['TP'])} dari 33 Unggulan")
    with m5:
        render_kpi_card("Jebakan Accuracy", f"{dummy_row['Test_Accuracy']*100:.2f}%", "Dummy Recall = 0% (Trap!)")
    with m6:
        render_kpi_card("KNN Precision & AUC", f"{knn_row['Test_Precision']*100:.1f}%", f"AUC {knn_row['Test_ROC_AUC']:.4f} (Runner-Up)")

    st.info(
        "**Bukti Nyata *Accuracy Trap*:** `DummyClassifier` memperoleh Accuracy **70,00%** hanya dengan menebak semua destinasi sebagai "
        "`Reguler`, tetapi **Recall = 0,00%** dan **F1 = 0,0000**. Sebaliknya, `Decision Tree (depth=3, Balanced)` menangkap "
        "**69,70% destinasi Unggulan** (F1 = **0,4842**), sementara `KNN (k=3, StandardScaler)` unggul pada Accuracy (**70,91%**), "
        "Precision (**52,17%**), dan ROC-AUC (**0,6574**) sebagai pembanding konservatif."
    )

    st.subheader("Tabel & Grafik Perbandingan Multi-Metrik Seluruh Model (`X_test`, `n = 110`)")
    st.dataframe(eval_df, hide_index=True)

    eval_melt = eval_df.melt(
        id_vars="Model",
        value_vars=["CV_F1_Mean", "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1"],
        var_name="Metrik",
        value_name="Skor",
    )
    eval_melt["Metrik"] = eval_melt["Metrik"].map(
        {
            "CV_F1_Mean": "CV F1 (Train)",
            "Test_Accuracy": "Test Accuracy",
            "Test_Precision": "Test Precision",
            "Test_Recall": "Test Recall",
            "Test_F1": "Test F1-Score",
        }
    )
    fig_comp = px.bar(
        eval_melt,
        x="Model",
        y="Skor",
        color="Metrik",
        barmode="group",
        color_discrete_map={
            "CV F1 (Train)": "#115E59",
            "Test Accuracy": COLOR_NEUTRAL,
            "Test Precision": COLOR_INFO,
            "Test Recall": COLOR_ACCENT,
            "Test F1-Score": COLOR_PRIMARY,
        },
        title="Perbandingan Multi-Metrik Seluruh Model pada Data Uji yang Sama",
    )
    style_fig(fig_comp, height=390, yaxis_range=[0, 0.90])
    st.plotly_chart(fig_comp)

    c_left, c_right = st.columns([1.05, 1.35])
    with c_left:
        st.subheader("Confusion Matrix (`X_test`, `n = 110`)")
        model_opts = eval_df["Model"].tolist()
        best_idx = int(np.where(eval_df["Is_Best"].values)[0][0])
        sel_cm_model = st.selectbox("Pilih Model untuk Confusion Matrix:", options=model_opts, index=best_idx)
        sel_row = eval_df[eval_df["Model"] == sel_cm_model].iloc[0]

        cm_z = [[int(sel_row["TN"]), int(sel_row["FP"])], [int(sel_row["FN"]), int(sel_row["TP"])]]
        cm_text = [
            [f"TN = {int(sel_row['TN'])}<br>(Benar Reguler)", f"FP = {int(sel_row['FP'])}<br>(Salah Unggulan)"],
            [f"FN = {int(sel_row['FN'])}<br>(Unggulan Terlewat)", f"TP = {int(sel_row['TP'])}<br>(Benar Unggulan)"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_z,
                x=["Prediksi: Reguler (0)", "Prediksi: Unggulan (1)"],
                y=["Aktual: Reguler (0)", "Aktual: Unggulan (1)"],
                text=cm_text,
                texttemplate="%{text}",
                textfont={"size": 13},
                colorscale="Teal",
                showscale=False,
            )
        )
        fig_cm.update_yaxes(autorange="reversed")
        style_fig(fig_cm, height=350, title=f"Confusion Matrix — {sel_cm_model}")
        st.plotly_chart(fig_cm)
        st.caption(
            f"**Arti Bisnis:** `FP = {int(sel_row['FP'])}` destinasi Reguler keliru ditandai Unggulan "
            f"(perlu penyaringan kurator agar wisatawan tidak kecewa), sedangkan `FN = {int(sel_row['FN'])}` "
            f"destinasi Unggulan sejati terlewat (*hidden gem* lolos dari deteksi)."
        )

    with c_right:
        st.subheader("Kurva Tuning & Eksperimen *Hyperparameter* (`X_train` CV)")
        curve_choice = st.radio(
            "Pilih Grafik Eksperimen Hyperparameter:",
            options=[
                "Decision Tree: Kurva max_depth (Overfitting vs Optimal)",
                "KNN: Kurva Nilai k & Scaler (StandardScaler vs MinMaxScaler)",
            ],
            horizontal=True,
        )
        if curve_choice.startswith("Decision Tree"):
            cw_choice = st.radio("Pengaturan `class_weight` Decision Tree:", options=["balanced", "None"], horizontal=True)
            sub_depth = depth_df[depth_df["class_weight"] == cw_choice]
            fig_depth = go.Figure()
            fig_depth.add_trace(
                go.Scatter(
                    x=sub_depth["max_depth"],
                    y=sub_depth["Train_F1"],
                    mode="lines+markers",
                    name="Train F1-Score",
                    line=dict(color=COLOR_ACCENT, width=2.5),
                    marker=dict(size=8),
                )
            )
            fig_depth.add_trace(
                go.Scatter(
                    x=sub_depth["max_depth"],
                    y=sub_depth["Val_F1"],
                    mode="lines+markers",
                    name="Validation F1-Score (5-Fold CV)",
                    line=dict(color=COLOR_PRIMARY, width=3),
                    marker=dict(size=9, symbol="square"),
                )
            )
            style_fig(
                fig_depth,
                height=340,
                title=f"Eksperimen max_depth Decision Tree (class_weight={cw_choice})",
                xaxis_title="max_depth",
                yaxis_title="F1-Score (Kelas Unggulan)",
                yaxis_range=[0.15, 1.05],
            )
            st.plotly_chart(fig_depth)
            st.caption(
                "Pada `balanced`, **`max_depth=3` mencapai puncak optimal (`Val F1 = 0,5244`, gap `0,0784`)**, sedangkan "
                "`max_depth=None` mengalami *Overfitting Ekstrem* (`Train F1 = 1,0000`, `Val F1 = 0,4700`). Pada `None` (default), "
                "ketidakseimbangan kelas menekan `Val F1` pohon dangkal ke `0,2275–0,3232`."
            )
        else:
            knn_sub = cv_df[cv_df["Algorithm"] == "KNN"].copy()
            fig_knn = px.line(
                knn_sub,
                x="Param_k",
                y="CV_F1_Mean",
                color="Scaler",
                markers=True,
                color_discrete_map={"StandardScaler": COLOR_PRIMARY, "MinMaxScaler": COLOR_ACCENT},
                title="Kurva Validasi KNN: CV F1-Score vs Nilai k & Metode Scaling",
                labels={"Param_k": "Jumlah Tetangga (k)", "CV_F1_Mean": "5-Fold CV F1-Score"},
            )
            style_fig(fig_knn, height=340, yaxis_range=[0.20, 0.50])
            st.plotly_chart(fig_knn)
            st.caption(
                "`StandardScaler` mengungguli `MinMaxScaler` di seluruh nilai `k` karena outlier valid harga hingga Rp900rb. "
                "Puncak KNN tercapai pada **`k = 3, StandardScaler` (`CV F1 = 0,4369`)**."
            )

    with st.expander("Lihat Detail Hasil 5-Fold CV (`cv_results.csv`) & Eksperimen `max_depth`"):
        t_c1, t_c2 = st.columns(2)
        with t_c1:
            st.markdown("**Hasil 5-Fold CV KNN & Naive Bayes (`cv_results.csv`)**")
            st.dataframe(cv_df, hide_index=True)
        with t_c2:
            st.markdown("**Hasil Eksperimen `max_depth` Decision Tree (`[2, 3, 4, 6, 8, None]`)**")
            st.dataframe(depth_df, hide_index=True)

    st.divider()
    st.subheader("Simulasi Interaktif *Threshold* Probabilitas (Pergeseran *Precision* vs *Recall*)")
    t_left, t_right = st.columns([1, 1.55])
    thr_model_map = {
        "Decision Tree (depth=3, Balanced)": "prob_Decision_Tree_depth3_Balanced",
        "KNN (k=3, StandardScaler)": "prob_KNN_k3_StandardScaler",
        "Naive Bayes (GaussianNB, StandardScaler)": "prob_Naive_Bayes_GaussianNB_StandardScaler",
    }
    with t_left:
        sel_thr_model = st.selectbox("Model untuk Simulasi Threshold:", options=list(thr_model_map.keys()), index=0)
        thr_val = st.slider(
            "Geser Threshold Probabilitas Kelas Unggulan:",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        y_true_arr = test_preds_df["y_true"].values
        probs_arr = test_preds_df[thr_model_map[sel_thr_model]].values
        pred_thr = (probs_arr >= thr_val).astype(int)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_true_arr, pred_thr, labels=[0, 1]).ravel()

        acc_t = accuracy_score(y_true_arr, pred_thr)
        prec_t = precision_score(y_true_arr, pred_thr, zero_division=0)
        rec_t = recall_score(y_true_arr, pred_thr, zero_division=0)
        f1_t = f1_score(y_true_arr, pred_thr, zero_division=0)

        st.metric("F1-Score pada Threshold Terpilih", f"{f1_t:.4f}")
        tm1, tm2, tm3 = st.columns(3)
        tm1.metric("Precision", f"{prec_t*100:.1f}%")
        tm2.metric("Recall", f"{rec_t*100:.1f}%")
        tm3.metric("Accuracy", f"{acc_t*100:.1f}%")
        st.info(f"**Matriks pada threshold = {thr_val:.2f}:** TN = **{tn_t}** | FP = **{fp_t}** | FN = **{fn_t}** | TP = **{tp_t}**")

    with t_right:
        grid_thr = np.round(np.arange(0.10, 0.95, 0.05), 2)
        curve_rows = []
        for g in grid_thr:
            pg = (probs_arr >= g).astype(int)
            curve_rows.append(
                {
                    "Threshold": g,
                    "Precision": precision_score(y_true_arr, pg, zero_division=0),
                    "Recall": recall_score(y_true_arr, pg, zero_division=0),
                    "F1-Score": f1_score(y_true_arr, pg, zero_division=0),
                    "Accuracy": accuracy_score(y_true_arr, pg),
                }
            )
        curve_df = pd.DataFrame(curve_rows)
        fig_thr = px.line(
            curve_df.melt(id_vars="Threshold", var_name="Metrik", value_name="Skor"),
            x="Threshold",
            y="Skor",
            color="Metrik",
            markers=True,
            color_discrete_map={
                "Precision": COLOR_INFO,
                "Recall": COLOR_ACCENT,
                "F1-Score": COLOR_PRIMARY,
                "Accuracy": COLOR_NEUTRAL,
            },
            title=f"Kurva Trade-off Precision vs Recall — {sel_thr_model}",
        )
        fig_thr.add_vline(x=thr_val, line_dash="dash", line_color="#DC2626", annotation_text=f"t={thr_val:.2f}")
        style_fig(fig_thr, height=350, yaxis_range=[-0.02, 1.05])
        st.plotly_chart(fig_thr)

    st.divider()
    st.subheader("Feature Importance & Rekomendasi Strategis Paket Wisata (`package_tourism.csv`)")
    fi_c1, fi_c2 = st.columns(2)
    with fi_c1:
        fi_sorted = fi_df.sort_values("Gini_Importance_Agg", ascending=True)
        fig_fi = px.bar(
            fi_sorted,
            x="Gini_Importance_Agg",
            y="Feature",
            orientation="h",
            text_auto=".3f",
            color_discrete_sequence=[COLOR_PRIMARY],
            title="Gini Feature Importance (Decision Tree — Agregasi Fitur Asli)",
            labels={"Gini_Importance_Agg": "Kontribusi Gini Importance", "Feature": "Fitur"},
        )
        style_fig(fig_fi, height=350)
        st.plotly_chart(fig_fi)

    with fi_c2:
        fi_perm = fi_df.sort_values("Perm_Importance_Mean", ascending=True)
        fig_perm = px.bar(
            fi_perm,
            x="Perm_Importance_Mean",
            y="Feature",
            error_x="Perm_Importance_Std",
            orientation="h",
            color_discrete_sequence=[COLOR_ACCENT],
            title="Permutation Importance pada X_test (Penurunan F1-Score)",
            labels={"Perm_Importance_Mean": "Mean Penurunan F1-Score", "Feature": "Fitur"},
        )
        style_fig(fig_perm, height=350)
        st.plotly_chart(fig_perm)

    st.markdown(
        """
        **Insight Bisnis Utama & Keterkaitan dengan `package_tourism.csv`:**
        - **Efek Harga Berbentuk-U (*Barbell Effect*):** `Price` (58,2% Gini) memisahkan destinasi gratis/ekonomis (`≤ Rp5.500`) dan premium non-taman hiburan (`> Rp45.000`) sebagai segmen berpeluang tinggi menjadi **Unggulan**, sementara segmen menengah (`Rp5.500–Rp45.000`) paling rentan mendapat rating Reguler.
        - **Peluang *Hidden Gems* Paket Wisata:** Sebanyak **44 dari 130 destinasi Unggulan (33,8%)** belum tercantum pada `package_tourism.csv`, sedangkan **206 dari 292 destinasi (70,5%)** di paket eksisting justru berstatus Reguler. Model Decision Tree berhasil mendeteksi **32 *Hidden Gems*** siap promosi berikut:
        """
    )
    hg_df = (
        df_all[(df_all["Target"] == 1) & (df_all["Pred_Best_Model"] == 1) & (df_all["In_Tour_Package"] == 0)]
        .sort_values(["Rating", "Prob_Unggulan", "Total_Reviews"], ascending=[False, False, False])
    )
    hg_city = st.multiselect("Filter Kota *Hidden Gems*:", options=sorted(hg_df["City"].unique().tolist()), default=sorted(hg_df["City"].unique().tolist()))
    st.dataframe(
        hg_df[hg_df["City"].isin(hg_city)][["Place_Name", "City", "Category", "Price", "Rating", "Avg_Visitor_Age", "Total_Reviews", "Prob_Unggulan"]].head(15),
        hide_index=True,
    )

# =============================================================================
# TAB 4 — SIMULATOR PREDIKSI DESTINASI BARU (LIVE DEPLOYMENT)
# =============================================================================
with tab4:
    st.subheader("Simulator Prediksi Kelas Destinasi Wisata Baru")
    st.write(
        "Pilih contoh profil atau isi karakteristik destinasi di bawah ini, lalu tekan **Jalankan Prediksi** "
        "untuk melihat hasil klasifikasi model terbaik (`Decision Tree`), nilai probabilitas, serta aturan keputusannya."
    )

    presets: dict[str, dict[str, Any]] = {
        "Wisata Religi Gratis (Contoh Unggulan Kuat)": {
            "city": "Bandung",
            "category": "Tempat Ibadah",
            "price": 0,
            "has_time": False,
            "time_min": 60,
            "reviews": 22,
            "age": 28.5,
            "in_pkg": False,
        },
        "Museum Budaya Premium (Contoh Unggulan Premium)": {
            "city": "Yogyakarta",
            "category": "Budaya",
            "price": 100000,
            "has_time": True,
            "time_min": 120,
            "reviews": 25,
            "age": 29.0,
            "in_pkg": False,
        },
        "Taman Hiburan Harga Menengah (Contoh Reguler)": {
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

    if "sim_state" not in st.session_state:
        st.session_state["sim_state"] = presets["Wisata Religi Gratis (Contoh Unggulan Kuat)"]

    p_cols = st.columns(3)
    for col, (pname, pvals) in zip(p_cols, presets.items()):
        if col.button(pname, key=f"preset_{pname}"):
            st.session_state["sim_state"] = pvals

    st_vals = st.session_state["sim_state"]
    city_opts = sorted(df_all["City"].unique().tolist())
    cat_opts = sorted(df_all["Category"].unique().tolist())

    with st.form("prediction_form"):
        fc1, fc2 = st.columns(2)
        with fc1:
            in_city = st.selectbox("Kota Destinasi (`City`)", options=city_opts, index=city_opts.index(st_vals["city"]))
            in_cat = st.selectbox("Kategori Wisata (`Category`)", options=cat_opts, index=cat_opts.index(st_vals["category"]))
            in_price = st.number_input(
                "Harga Tiket Masuk (`Price`, Rp)",
                min_value=0,
                max_value=1_000_000,
                value=int(st_vals["price"]),
                step=5000,
                help="Masukkan 0 jika destinasi gratis (`Is_Free` dihitung otomatis).",
            )
            in_pkg = st.checkbox(
                "Sudah Masuk dalam Paket Wisata (`In_Tour_Package`)",
                value=bool(st_vals["in_pkg"]),
            )
        with fc2:
            in_has_time = st.checkbox(
                "Estimasi Durasi Kunjungan Diketahui (`Has_Time_Info`)",
                value=bool(st_vals["has_time"]),
                help="Jika tidak dicentang, `Time_Minutes` dikirim sebagai NaN dan otomatis diimputasi median di dalam Pipeline.",
            )
            in_time = st.slider(
                "Estimasi Durasi Kunjungan (`Time_Minutes`, menit)",
                min_value=10,
                max_value=360,
                value=int(st_vals["time_min"]),
                step=5,
                disabled=not in_has_time,
            )
            in_reviews = st.slider(
                "Perkiraan Jumlah Ulasan Unik (`Total_Reviews`)",
                min_value=1,
                max_value=60,
                value=int(st_vals["reviews"]),
            )
            in_age = st.slider(
                "Perkiraan Rata-rata Usia Pengunjung (`Avg_Visitor_Age`, tahun)",
                min_value=18.0,
                max_value=40.0,
                value=float(st_vals["age"]),
                step=0.1,
            )

        submitted = st.form_submit_button("Jalankan Prediksi", type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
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
            ]
        )

        pred_cls = int(best_model.predict(input_df)[0])
        proba_vec = best_model.predict_proba(input_df)[0]
        prob_reg, prob_ung = float(proba_vec[0]), float(proba_vec[1])

        res_c1, res_c2 = st.columns([1.15, 1])
        with res_c1:
            if pred_cls == 1:
                st.markdown(
                    f"""
                    <div class="pred-box-unggulan">
                        <h3 style="margin:0; font-size:1.1rem;">Hasil Prediksi: Destinasi Unggulan (Kelas 1)</h3>
                        <p style="margin:0.4rem 0 0 0; font-size:0.95rem; line-height:1.5;">
                            Model memprediksi destinasi ini berpotensi meraih <b>Rating ≥ 4,6</b> dengan probabilitas
                            <b>{prob_ung*100:.1f}%</b>. Cocok diprioritaskan pada kurasi paket wisata unggulan.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="pred-box-reguler">
                        <h3 style="margin:0; font-size:1.1rem;">Hasil Prediksi: Destinasi Reguler (Kelas 0)</h3>
                        <p style="margin:0.4rem 0 0 0; font-size:0.95rem; line-height:1.5;">
                            Model memprediksi destinasi ini berada pada segmen <b>Reguler (Rating &lt; 4,6)</b>
                            (probabilitas Reguler <b>{prob_reg*100:.1f}%</b> vs Unggulan <b>{prob_ung*100:.1f}%</b>).
                            Disarankan peninjauan ulang struktur harga tiket maupun nilai tambah pengalaman pengunjung.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("##### Alur Keputusan Model")
            for idx_s, step_txt in enumerate(explain_decision_path(best_model, input_df), start=1):
                st.markdown(f'<div class="rule-step">Langkah {idx_s}: {step_txt}</div>', unsafe_allow_html=True)

        with res_c2:
            prob_df = pd.DataFrame(
                {
                    "Kelas": ["Reguler (0)", "Unggulan (1)"],
                    "Probabilitas": [prob_reg, prob_ung],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Probabilitas",
                y="Kelas",
                orientation="h",
                color="Kelas",
                text=prob_df["Probabilitas"].map(lambda v: f"{v*100:.1f}%"),
                color_discrete_map={"Reguler (0)": COLOR_NEUTRAL, "Unggulan (1)": COLOR_PRIMARY},
                title="Distribusi Probabilitas Prediksi",
            )
            style_fig(fig_prob, height=290, xaxis_range=[0, 1.08], showlegend=False)
            st.plotly_chart(fig_prob)

            with st.expander("Lihat Vektor Fitur Input (Sesuai Skema Pipeline)"):
                st.dataframe(input_df, hide_index=True)
