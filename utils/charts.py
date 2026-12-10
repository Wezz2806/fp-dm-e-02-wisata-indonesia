"""Builder spesifikasi Apache ECharts 6.1 dan PyDeck untuk seluruh halaman dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk

COLOR_PRIMARY = "#0F766E"
COLOR_ACCENT = "#D97706"
COLOR_INFO = "#2563EB"
COLOR_NEUTRAL = "#94A3B8"
COLOR_DANGER = "#DC2626"


def stacked_count_option(
    df: pd.DataFrame,
    group_col: str,
    *,
    horizontal: bool = False,
) -> dict[str, Any]:
    """Bangun bar chart bertumpuk (Reguler vs Unggulan) berbasis dataset.source."""
    counts = (
        pd.crosstab(df[group_col], df["Target_Label"])
        .reindex(columns=["Reguler", "Unggulan"], fill_value=0)
    )
    counts["Total"] = counts["Reguler"] + counts["Unggulan"]
    counts = counts.sort_values("Total", ascending=horizontal).drop(columns=["Total"]).reset_index()

    category_axis = {"type": "category", "axisLabel": {"interval": 0}}
    value_axis = {"type": "value"}

    series = []
    for cls_name, color in [("Reguler", COLOR_NEUTRAL), ("Unggulan", COLOR_PRIMARY)]:
        encode = {"x": cls_name, "y": group_col} if horizontal else {"x": group_col, "y": cls_name}
        series.append(
            {
                "type": "bar",
                "name": cls_name,
                "stack": "total",
                "itemStyle": {"color": color},
                "encode": encode,
            }
        )

    return {
        "dataset": {"source": counts},
        "legend": {"bottom": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"containLabel": True, "top": 16, "right": 18, "left": 12, "bottom": 42},
        "xAxis": value_axis if horizontal else category_axis,
        "yAxis": category_axis if horizontal else value_axis,
        "series": series,
    }


def boxplot_by_category_option(
    df: pd.DataFrame,
    value_col: str,
    unit_label: str,
    *,
    color: str = COLOR_PRIMARY,
    value_format: str = "%,d",
) -> dict[str, Any]:
    """Bangun boxplot horizontal lima-angka (Min, Q1, Median, Q3, Max) per kategori."""
    valid = df.dropna(subset=[value_col]).copy()
    if valid.empty:
        return {"series": []}

    order = sorted(
        valid["Category"].astype(str).unique().tolist(),
        key=lambda cat: float(valid.loc[valid["Category"] == cat, value_col].median()),
    )
    rows: list[dict[str, Any]] = []
    for cat in order:
        vals = valid.loc[valid["Category"] == cat, value_col].astype(float)
        q0, q1, q2, q3, q4 = np.quantile(vals, [0.0, 0.25, 0.5, 0.75, 1.0])
        rows.append(
            {
                "Category": str(cat),
                "Min": round(float(q0), 1),
                "Q1": round(float(q1), 1),
                "Median": round(float(q2), 1),
                "Q3": round(float(q3), 1),
                "Max": round(float(q4), 1),
            }
        )
    box_df = pd.DataFrame(rows)

    return {
        "dataset": {"source": box_df},
        "tooltip": {"trigger": "item", "valueFormatter": value_format},
        "grid": {"containLabel": True, "top": 14, "right": 20, "left": 12, "bottom": 28},
        "xAxis": {
            "type": "value",
            "name": unit_label,
            "nameLocation": "middle",
            "nameGap": 22,
            "axisLabel": {"formatter": value_format},
        },
        "yAxis": {"type": "category", "axisLabel": {"interval": 0}},
        "series": [
            {
                "type": "boxplot",
                "name": unit_label,
                "itemStyle": {"color": "#E6F4F1", "borderColor": color, "borderWidth": 1.6},
                "encode": {
                    "y": "Category",
                    "x": ["Min", "Q1", "Median", "Q3", "Max"],
                    "tooltip": ["Min", "Q1", "Median", "Q3", "Max"],
                },
            }
        ],
    }


def target_donut_option(df: pd.DataFrame) -> dict[str, Any]:
    """Bangun donut chart proporsi kelas target Reguler vs Unggulan."""
    counts = (
        df["Target_Label"]
        .value_counts()
        .reindex(["Reguler", "Unggulan"], fill_value=0)
        .rename_axis("Kelas")
        .reset_index(name="Jumlah")
    )
    return {
        "dataset": {"source": counts},
        "tooltip": {"trigger": "item", "formatter": "{b}: {@Jumlah} ({d}%)"},
        "legend": {"bottom": 0},
        "series": [
            {
                "type": "pie",
                "radius": ["46%", "72%"],
                "center": ["50%", "44%"],
                "label": {"show": True, "formatter": "{b}\n{d}%"},
                "encode": {"itemName": "Kelas", "value": "Jumlah"},
                "color": [COLOR_NEUTRAL, COLOR_PRIMARY],
            }
        ],
    }


def destination_pydeck(df_map: pd.DataFrame, *, focus_java: bool = True) -> pdk.Deck:
    """Bangun peta PyDeck dengan warna kelas target dan tooltip destinasi wisata."""
    plot_df = df_map[
        ["Place_Name", "City", "Category", "Price", "Rating", "Target_Label", "Lat", "Long"]
    ].copy()
    plot_df["Price_Fmt"] = plot_df["Price"].map(lambda v: f"Rp{int(v):,}")
    plot_df["Rating_Fmt"] = plot_df["Rating"].map(lambda v: f"{float(v):.1f}")
    plot_df["color"] = plot_df["Target_Label"].map(
        lambda label: [15, 118, 110, 220] if label == "Unggulan" else [100, 116, 139, 175]
    )

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=plot_df,
        get_position="[Long, Lat]",
        get_fill_color="color",
        get_radius=4500,
        radius_min_pixels=5,
        radius_max_pixels=12,
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.ViewState(
        latitude=-7.05 if focus_java else -4.2,
        longitude=109.7 if focus_java else 107.8,
        zoom=5.7 if focus_java else 4.3,
        pitch=0,
    )

    return pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style=None,
        tooltip={
            "html": (
                "<b>{Place_Name}</b><br/>"
                "{City} &middot; {Category}<br/>"
                "Harga: {Price_Fmt} &middot; Rating: {Rating_Fmt} ({Target_Label})"
            ),
            "style": {
                "backgroundColor": "#FFFFFF",
                "color": "#0F172A",
                "border": "1px solid #CBD5E1",
                "fontSize": "12px",
            },
        },
    )


def correlation_heatmap_option(corr_df: pd.DataFrame) -> dict[str, Any]:
    """Bangun heatmap matriks korelasi Pearson dengan nilai kosong pada varians nol."""
    cols = corr_df.columns.tolist()
    y_cols = list(reversed(cols))
    data_points: list[list[Any]] = []
    for xi, x_name in enumerate(cols):
        for yi, y_name in enumerate(y_cols):
            val = corr_df.loc[y_name, x_name]
            cell_val = None if pd.isna(val) else round(float(val), 2)
            data_points.append([xi, yi, cell_val])

    return {
        "tooltip": {"position": "top"},
        "grid": {"containLabel": True, "top": 12, "bottom": 12, "left": 10, "right": 72},
        "xAxis": {
            "type": "category",
            "data": cols,
            "splitArea": {"show": True},
            "axisLabel": {"interval": 0, "rotate": 35, "fontSize": 11},
        },
        "yAxis": {
            "type": "category",
            "data": y_cols,
            "splitArea": {"show": True},
            "axisLabel": {"interval": 0, "fontSize": 11},
        },
        "visualMap": {
            "min": -1,
            "max": 1,
            "calculable": False,
            "orient": "vertical",
            "right": 4,
            "top": "middle",
            "inRange": {"color": ["#FCA5A5", "#F8FAFC", "#5EEAD4"]},
        },
        "series": [
            {
                "name": "Korelasi Pearson",
                "type": "heatmap",
                "data": data_points,
                "label": {"show": True, "fontSize": 10, "color": "#0F172A"},
                "emphasis": {"itemStyle": {"shadowBlur": 6, "shadowColor": "rgba(15, 23, 42, 0.25)"}},
            }
        ],
    }


def model_comparison_option(eval_df: pd.DataFrame) -> dict[str, Any]:
    """Bangun grouped bar chart perbandingan 5 metrik utama untuk seluruh model."""
    wide = eval_df[
        ["Model", "CV_F1_Mean", "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1"]
    ].rename(
        columns={
            "CV_F1_Mean": "CV F1 (Train)",
            "Test_Accuracy": "Test Accuracy",
            "Test_Precision": "Test Precision",
            "Test_Recall": "Test Recall",
            "Test_F1": "Test F1-Score",
        }
    )
    metric_colors = [
        ("CV F1 (Train)", "#115E59"),
        ("Test Accuracy", COLOR_NEUTRAL),
        ("Test Precision", COLOR_INFO),
        ("Test Recall", COLOR_ACCENT),
        ("Test F1-Score", COLOR_PRIMARY),
    ]
    return {
        "dataset": {"source": wide},
        "legend": {"bottom": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"containLabel": True, "top": 18, "right": 18, "left": 24, "bottom": 48},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "width": 155, "overflow": "break"}},
        "yAxis": {"type": "value", "min": 0, "max": 0.9, "axisLabel": {"formatter": "percent"}},
        "series": [
            {
                "type": "bar",
                "name": col_name,
                "itemStyle": {"color": color},
                "encode": {"x": "Model", "y": col_name},
            }
            for col_name, color in metric_colors
        ],
    }


def confusion_matrix_option(tn: int, fp: int, fn: int, tp: int) -> dict[str, Any]:
    """Bangun heatmap Confusion Matrix 2x2 dengan tata letak standar scikit-learn."""
    x_cats = ["Reguler (0)", "Unggulan (1)"]
    y_cats = ["Unggulan (1)", "Reguler (0)"]
    max_val = max(tn, fp, fn, tp, 1)
    raw_cells = [
        (0, 1, tn, "TN (Benar Reguler)"),
        (1, 1, fp, "FP (Salah Unggulan)"),
        (0, 0, fn, "FN (Terlewat)"),
        (1, 0, tp, "TP (Benar Unggulan)"),
    ]
    cells = [
        {
            "value": [xi, yi, val],
            "name": lbl,
            "label": {"color": "#FFFFFF" if val >= max_val * 0.52 else "#0F172A"},
        }
        for xi, yi, val, lbl in raw_cells
    ]
    return {
        "tooltip": {"position": "top", "formatter": "{b}: {@[2]} destinasi"},
        "grid": {"containLabel": True, "top": 16, "bottom": 36, "left": 18, "right": 18},
        "xAxis": {
            "type": "category",
            "data": x_cats,
            "name": "Prediksi model",
            "nameLocation": "middle",
            "nameGap": 24,
            "splitArea": {"show": True},
        },
        "yAxis": {
            "type": "category",
            "data": y_cats,
            "name": "Kelas aktual",
            "splitArea": {"show": True},
        },
        "visualMap": {
            "show": False,
            "min": 0,
            "max": max_val,
            "inRange": {"color": ["#ECFDF5", "#99F6E4", "#0F766E"]},
        },
        "series": [
            {
                "name": "Confusion Matrix",
                "type": "heatmap",
                "data": cells,
                "label": {"show": True, "formatter": "{@[2]}\n{b}", "fontSize": 12, "fontWeight": "bold"},
            }
        ],
    }


def dt_tuning_option(depth_df: pd.DataFrame, class_weight: str) -> dict[str, Any]:
    """Bangun kurva Train F1 vs Validation F1 pada eksperimen max_depth Decision Tree."""
    sub = depth_df[depth_df["class_weight"] == class_weight][
        ["max_depth", "Train_F1", "Val_F1"]
    ].copy()
    sub["max_depth"] = sub["max_depth"].astype(str)

    val_series: dict[str, Any] = {
        "type": "line",
        "name": "Validation F1-Score (5-Fold CV)",
        "symbolSize": 8,
        "itemStyle": {"color": COLOR_PRIMARY},
        "encode": {"x": "max_depth", "y": "Val_F1"},
    }
    if class_weight == "balanced":
        val_series["markLine"] = {
            "symbol": "none",
            "label": {"formatter": "Optimal (depth=3)"},
            "lineStyle": {"type": "dashed", "color": COLOR_DANGER},
            "data": [{"xAxis": "3"}],
        }

    return {
        "dataset": {"source": sub},
        "legend": {"bottom": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "grid": {"containLabel": True, "top": 24, "right": 18, "left": 14, "bottom": 42},
        "xAxis": {"type": "category", "name": "max_depth", "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "min": 0.15, "max": 1.05, "axisLabel": {"formatter": "%.2f"}},
        "series": [
            {
                "type": "line",
                "name": "Train F1-Score",
                "symbolSize": 8,
                "itemStyle": {"color": COLOR_ACCENT},
                "encode": {"x": "max_depth", "y": "Train_F1"},
            },
            val_series,
        ],
    }


def knn_tuning_option(cv_df: pd.DataFrame) -> dict[str, Any]:
    """Bangun kurva validasi KNN untuk membandingkan StandardScaler dan MinMaxScaler."""
    knn_sub = cv_df[cv_df["Algorithm"] == "KNN"].copy()
    knn_sub["k"] = knn_sub["Param_k"].astype(int).astype(str)
    wide = (
        knn_sub.pivot(index="k", columns="Scaler", values="CV_F1_Mean")
        .reindex(["3", "5", "7", "9", "11", "15"])
        .reset_index()
    )
    return {
        "dataset": {"source": wide},
        "legend": {"bottom": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
        "grid": {"containLabel": True, "top": 24, "right": 18, "left": 14, "bottom": 42},
        "xAxis": {"type": "category", "name": "Jumlah tetangga (k)", "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "min": 0.20, "max": 0.50, "axisLabel": {"formatter": "%.2f"}},
        "series": [
            {
                "type": "line",
                "name": "StandardScaler",
                "symbolSize": 8,
                "itemStyle": {"color": COLOR_PRIMARY},
                "encode": {"x": "k", "y": "StandardScaler"},
                "markLine": {
                    "symbol": "none",
                    "label": {"formatter": "Best (k=3)"},
                    "lineStyle": {"type": "dashed", "color": COLOR_DANGER},
                    "data": [{"xAxis": "3"}],
                },
            },
            {
                "type": "line",
                "name": "MinMaxScaler",
                "symbolSize": 8,
                "itemStyle": {"color": COLOR_ACCENT},
                "encode": {"x": "k", "y": "MinMaxScaler"},
            },
        ],
    }


def threshold_curve_option(curve_df: pd.DataFrame, active_thr: float) -> dict[str, Any]:
    """Bangun kurva perubahan Precision, Recall, F1-Score, dan Accuracy terhadap threshold."""
    plot_df = curve_df[["Threshold", "Precision", "Recall", "F1-Score", "Accuracy"]].copy()
    plot_df["Threshold"] = plot_df["Threshold"].map(lambda v: f"{float(v):.2f}")
    thr_str = f"{active_thr:.2f}"

    series_specs = [
        ("Precision", COLOR_INFO, "solid"),
        ("Recall", COLOR_ACCENT, "solid"),
        ("F1-Score", COLOR_PRIMARY, "solid"),
        ("Accuracy", COLOR_NEUTRAL, "dashed"),
    ]
    series: list[dict[str, Any]] = []
    for col_name, color, line_type in series_specs:
        item: dict[str, Any] = {
            "type": "line",
            "name": col_name,
            "symbolSize": 6,
            "itemStyle": {"color": color},
            "lineStyle": {"type": line_type},
            "encode": {"x": "Threshold", "y": col_name},
        }
        if col_name == "F1-Score":
            item["markLine"] = {
                "symbol": "none",
                "label": {"formatter": f"t={thr_str}"},
                "lineStyle": {"type": "dashed", "color": COLOR_DANGER, "width": 2},
                "data": [{"xAxis": thr_str}],
            }
        series.append(item)

    return {
        "dataset": {"source": plot_df},
        "legend": {"bottom": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"containLabel": True, "top": 24, "right": 18, "left": 14, "bottom": 42},
        "xAxis": {"type": "category", "name": "Threshold", "nameLocation": "middle", "nameGap": 24},
        "yAxis": {"type": "value", "min": 0, "max": 1.05, "axisLabel": {"formatter": "percent"}},
        "series": series,
    }


def feature_importance_option(
    fi_df: pd.DataFrame,
    metric_col: str,
    series_label: str,
    *,
    color: str,
) -> dict[str, Any]:
    """Bangun bar chart horizontal kontribusi fitur (Gini atau Permutation Importance)."""
    sorted_df = fi_df[["Feature", metric_col]].sort_values(metric_col, ascending=True).copy()
    return {
        "dataset": {"source": sorted_df},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.4f", "axisPointer": {"type": "shadow"}},
        "grid": {"containLabel": True, "top": 12, "right": 44, "left": 12, "bottom": 20},
        "xAxis": {"type": "value", "axisLabel": {"formatter": "%.2f"}},
        "yAxis": {"type": "category", "axisLabel": {"interval": 0}},
        "series": [
            {
                "type": "bar",
                "name": series_label,
                "itemStyle": {"color": color},
                "label": {"show": True, "position": "right", "formatter": "%.3f"},
                "encode": {"x": metric_col, "y": "Feature"},
            }
        ],
    }


def probability_bar_option(prob_reg: float, prob_ung: float) -> dict[str, Any]:
    """Bangun bar chart horizontal probabilitas kelas hasil prediksi simulator."""
    prob_df = pd.DataFrame(
        {
            "Kelas": ["Reguler (0)", "Unggulan (1)"],
            "Probabilitas": [round(prob_reg, 4), round(prob_ung, 4)],
        }
    )
    return {
        "dataset": {"source": prob_df},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {"containLabel": True, "top": 12, "right": 44, "left": 12, "bottom": 20},
        "xAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "name": "Probabilitas",
                "itemStyle": {"color": COLOR_PRIMARY},
                "label": {"show": True, "position": "right", "formatter": "percent"},
                "encode": {"x": "Probabilitas", "y": "Kelas"},
            }
        ],
    }
