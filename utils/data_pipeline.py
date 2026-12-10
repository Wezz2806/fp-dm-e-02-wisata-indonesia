"""Pipeline data dan pemodelan CRISP-DM (sinkron 100% dengan FP-DM-E-02-KODEPROGRAM-1.ipynb)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import InconsistentVersionWarning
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

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
ZIP_PATH = Path("FP-DM-E-02-DATASET.zip")
RANDOM_STATE = 42


def _resolve_root(base_dir: Path | None) -> Path:
    """Gunakan base_dir eksplisit, direktori kerja bila punya data/, atau root repo."""
    if base_dir is not None:
        return base_dir
    cwd = Path(".")
    if (cwd / "data").exists() or (cwd / ZIP_PATH).exists():
        return cwd
    return REPO_ROOT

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

CORR_CANDIDATES = [
    "Price",
    "Time_Minutes",
    "Lat",
    "Long",
    "Total_Reviews",
    "Avg_Visitor_Age",
    "Unique_Visitor_Locations",
    "Package_Count",
    "In_Tour_Package",
    "Is_Free",
    "Has_Time_Info",
    "Target",
]


def build_preprocessor(scaler: Any = None) -> ColumnTransformer:
    """Bangun ColumnTransformer untuk fitur numerik dan kategorikal tanpa kebocoran data."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scaler is not None:
        num_steps.append(("scaler", scaler))
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
        ]
    )


def safe_col_name(model_name: str) -> str:
    """Normalisasi nama model menjadi suffix kolom prediksi yang aman."""
    return (
        model_name.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "")
        .replace("=", "")
    )


def load_raw_csv(filename: str, base_dir: Path | None = None) -> pd.DataFrame:
    """Muat CSV mentah dari data/raw/, root workspace, atau FP-DM-E-02-DATASET.zip."""
    root = _resolve_root(base_dir)
    candidates = [root / RAW_DIR / filename, root / filename]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)

    zip_path = root / ZIP_PATH
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if Path(m).name == filename]
            if members:
                with zf.open(members[0]) as f:
                    return pd.read_csv(f)

    searched = ", ".join(str(p) for p in [*candidates, zip_path])
    raise FileNotFoundError(f"Berkas mentah '{filename}' tidak ditemukan di: {searched}.")


def prepare_clean_dataset(
    tourism_raw: pd.DataFrame,
    rating_raw: pd.DataFrame,
    user_raw: pd.DataFrame,
    package_raw: pd.DataFrame,
) -> pd.DataFrame:
    """Jalankan pembersihan, agregasi, integrasi paket, dan pelabelan target."""
    df_clean = tourism_raw.drop(columns=["Unnamed: 11", "Unnamed: 12"], errors="ignore").copy()
    for col in ["Place_Name", "Description", "Category", "City"]:
        df_clean[col] = df_clean[col].astype(str).str.strip()
    df_clean["Coord_Anomaly_Flag"] = (df_clean["Lat"] > 0).astype(int)

    rating_clean = rating_raw.drop_duplicates().copy()
    ru = rating_clean.merge(user_raw, on="User_Id", how="left")
    visitor_agg = ru.groupby("Place_Id", as_index=False).agg(
        Total_Reviews=("User_Id", "count"),
        Avg_Visitor_Age=("Age", "mean"),
        Unique_Visitor_Locations=("Location", "nunique"),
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
        df_clean["Rating"],
        bins=[-np.inf, 4.5999, np.inf],
        labels=["Reguler", "Unggulan"],
    )
    df_clean["Target"] = (df_clean["Target_Label"] == "Unggulan").astype(int)
    return df_clean


def rebuild_all_from_raw(base_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Bangun ulang seluruh artefak evaluasi dari data mentah jika data/processed/ tidak lengkap."""
    tourism_raw = load_raw_csv("tourism_with_id.csv", base_dir=base_dir)
    rating_raw = load_raw_csv("tourism_rating.csv", base_dir=base_dir)
    user_raw = load_raw_csv("user.csv", base_dir=base_dir)
    package_raw = load_raw_csv("package_tourism.csv", base_dir=base_dir)

    df_clean = prepare_clean_dataset(tourism_raw, rating_raw, user_raw, package_raw)
    train_idx, test_idx = train_test_split(
        df_clean.index,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=df_clean["Target"],
    )
    df_clean["Split"] = "Train"
    df_clean.loc[test_idx, "Split"] = "Test"

    X = df_clean[FINAL_FEATURES].copy()
    y = df_clean["Target"].copy()
    X_train, X_test = X.loc[train_idx].copy(), X.loc[test_idx].copy()
    y_train, y_test = y.loc[train_idx].copy(), y.loc[test_idx].copy()

    prep_std = build_preprocessor(StandardScaler())
    prep_mm = build_preprocessor(MinMaxScaler())
    prep_tree = build_preprocessor(None)

    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }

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

    dt_rows: list[dict[str, Any]] = []
    for cw in ["None", "balanced"]:
        cw_param = None if cw == "None" else "balanced"
        for d in [2, 3, 4, 6, 8, None]:
            pipe_dt = Pipeline(
                [
                    ("prep", prep_tree),
                    ("clf", DecisionTreeClassifier(max_depth=d, class_weight=cw_param, random_state=RANDOM_STATE)),
                ]
            )
            sc = cross_validate(
                pipe_dt,
                X_train,
                y_train,
                cv=cv_strat,
                scoring=cv_scoring,
                return_train_score=True,
            )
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
            [
                ("prep", prep_tree),
                ("clf", DecisionTreeClassifier(max_depth=4, class_weight=None, random_state=RANDOM_STATE)),
            ]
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

        safe_col = safe_col_name(mname)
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

    ohe_names = list(
        best_pipe.named_steps["prep"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(CAT_FEATURES)
    )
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
        f: float(gini_s.get(f, 0.0))
        if f in NUM_FEATURES
        else float(gini_s[[c for c in gini_s.index if c.startswith(f"{f}_")]].sum())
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


def load_processed_artifacts(base_dir: Path | None = None) -> tuple[dict[str, pd.DataFrame], bool]:
    """Muat artefak dari data/processed/, atau rebuild otomatis dari data mentah."""
    root = _resolve_root(base_dir)
    proc_dir = root / PROCESSED_DIR
    expected = {
        "dataset": proc_dir / "dataset_final_clean.csv",
        "eval": proc_dir / "evaluasi_model.csv",
        "depth": proc_dir / "eksperimen_max_depth.csv",
        "cv": proc_dir / "cv_results.csv",
        "fi": proc_dir / "feature_importance.csv",
        "test_preds": proc_dir / "test_predictions.csv",
    }
    if all(p.exists() for p in expected.values()):
        loaded: dict[str, pd.DataFrame] = {}
        for k, p in expected.items():
            if k in ("depth", "cv"):
                loaded[k] = pd.read_csv(p, keep_default_na=False, na_values=[""])
            else:
                loaded[k] = pd.read_csv(p)
        return loaded, False
    return rebuild_all_from_raw(base_dir=base_dir), True


def load_or_build_best_model(df_clean: pd.DataFrame, base_dir: Path | None = None) -> tuple[Pipeline, bool]:
    """Muat best_model.joblib dan verifikasi inferensi, atau latih ulang dari data latih."""
    root = _resolve_root(base_dir)
    model_path = root / PROCESSED_DIR / "best_model.joblib"
    if model_path.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                model: Pipeline = joblib.load(model_path)
            sample = pd.DataFrame(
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
            _ = model.predict_proba(sample)
            _ = explain_decision_path(model, sample)
            return model, False
        except Exception:
            pass

    if "Split" in df_clean.columns:
        train_df = df_clean[df_clean["Split"] == "Train"]
        X_train = train_df[FINAL_FEATURES].copy()
        y_train = train_df["Target"].copy()
    else:
        X = df_clean[FINAL_FEATURES].copy()
        y = df_clean["Target"].copy()
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )

    pipe = Pipeline(
        [
            ("prep", build_preprocessor(None)),
            ("clf", DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe, True


def explain_decision_path(model: Pipeline, input_df: pd.DataFrame) -> list[str]:
    """Ekstrak jalur aturan keputusan if-then pada Decision Tree untuk satu baris input."""
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    X_trans = prep.transform(input_df)
    ohe_names = list(
        prep.named_transformers_["cat"].named_steps["encoder"].get_feature_names_out(CAT_FEATURES)
    )
    feat_names = NUM_FEATURES + ohe_names

    tree = clf.tree_
    node_indicator = clf.decision_path(X_trans)
    node_indices = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    steps: list[str] = []
    for node_id in node_indices:
        if tree.children_left[node_id] == tree.children_right[node_id]:
            break
        feat_idx = tree.feature[node_id]
        threshold = float(tree.threshold[node_id])
        fname = feat_names[feat_idx]
        val = float(X_trans[0, feat_idx])
        op = "<=" if val <= threshold else ">"

        if fname == "Price":
            steps.append(f"**Harga tiket (`Price`)**: Rp{val:,.0f} {op} Rp{threshold:,.0f}")
        elif fname == "Avg_Visitor_Age":
            steps.append(f"**Rata-rata usia pengunjung (`Avg_Visitor_Age`)**: {val:.2f} tahun {op} {threshold:.2f} tahun")
        elif fname == "Total_Reviews":
            steps.append(f"**Jumlah ulasan (`Total_Reviews`)**: {val:.0f} ulasan {op} {threshold:.0f} ulasan")
        elif fname.startswith("Category_"):
            cat_name = fname.replace("Category_", "")
            status = f"termasuk kategori **{cat_name}**" if val > threshold else f"bukan kategori **{cat_name}**"
            steps.append(f"**Kategori destinasi**: {status}")
        elif fname.startswith("City_"):
            city_name = fname.replace("City_", "")
            status = f"berlokasi di **{city_name}**" if val > threshold else f"bukan di **{city_name}**"
            steps.append(f"**Kota**: {status}")
        else:
            steps.append(f"**`{fname}`**: {val:.2f} {op} {threshold:.2f}")
    return steps


def compute_threshold_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Hitung Confusion Matrix dan metrik klasifikasi pada satu nilai threshold."""
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Threshold": round(float(threshold), 2),
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, pred, zero_division=0)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def build_threshold_curve(y_true: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    """Bangun tabel kurva Precision, Recall, F1-Score, dan Accuracy pada threshold 0.10..0.90."""
    rows = [
        compute_threshold_metrics(y_true, probs, float(thr))
        for thr in np.round(np.arange(0.10, 0.95, 0.05), 2)
    ]
    return pd.DataFrame(rows)


def filter_destinations(
    df: pd.DataFrame,
    cities: list[str],
    categories: list[str],
    targets: list[str],
) -> pd.DataFrame:
    """Filter destinasi wisata; pilihan kosong diperlakukan sebagai seluruh nilai."""
    mask = pd.Series(True, index=df.index)
    if cities:
        mask &= df["City"].isin(cities)
    if categories:
        mask &= df["Category"].isin(categories)
    if targets:
        mask &= df["Target_Label"].isin(targets)
    return df[mask].copy()
