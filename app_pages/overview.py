"""Halaman Overview & eksplorasi data destinasi wisata Indonesia."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.cache import get_artifacts
from utils.charts import (
    COLOR_ACCENT,
    COLOR_PRIMARY,
    boxplot_by_category_option,
    destination_pydeck,
    stacked_count_option,
    target_donut_option,
)
from utils.data_pipeline import filter_destinations

CHART_HEIGHT = 330

artifacts, _ = get_artifacts()
df_all = artifacts["dataset"]

all_cities = sorted(df_all["City"].unique().tolist())
all_cats = sorted(df_all["Category"].unique().tolist())
all_targets = ["Unggulan", "Reguler"]


def reset_overview_filters() -> None:
    """Kembalikan seluruh filter eksplorasi ke kondisi awal (menampilkan semua data)."""
    st.session_state.ov_cities = []
    st.session_state.ov_cats = []
    st.session_state.ov_targets = []


with st.container(horizontal=True, vertical_alignment="center"):
    with st.popover("Filter destinasi", icon=":material/tune:"):
        sel_cities = st.pills(
            "Kota",
            options=all_cities,
            selection_mode="multi",
            key="ov_cities",
            bind="query-params",
            help="Kosongkan untuk menampilkan seluruh 5 kota.",
        )
        sel_cats = st.multiselect(
            "Kategori wisata",
            options=all_cats,
            key="ov_cats",
            bind="query-params",
            placeholder="Semua kategori",
            help="Kosongkan untuk menampilkan seluruh kategori.",
        )
        sel_targets = st.pills(
            "Kelas target (Rating >= 4.6)",
            options=all_targets,
            selection_mode="multi",
            key="ov_targets",
            bind="query-params",
            help="Kosongkan untuk menampilkan Unggulan dan Reguler.",
        )
    st.button(
        "Reset filter",
        icon=":material/restart_alt:",
        type="tertiary",
        on_click=reset_overview_filters,
    )

df_view = filter_destinations(df_all, sel_cities, sel_cats, sel_targets)

city_label = ", ".join(sel_cities) if sel_cities else "Semua kota (5)"
cat_label = ", ".join(sel_cats) if sel_cats else "Semua kategori (6)"
target_label = ", ".join(sel_targets) if sel_targets else "Unggulan & Reguler"
st.caption(f"Menampilkan {len(df_view)} dari {len(df_all)} destinasi · {city_label} · {cat_label} · {target_label}")

if df_view.empty:
    st.warning(
        "Tidak ada destinasi yang sesuai dengan kombinasi filter saat ini. Klik Reset filter untuk menampilkan kembali seluruh data.",
        title="Hasil filter kosong",
        icon=":material/warning:",
    )
    st.stop()

n_dest = len(df_view)
n_city = int(df_view["City"].nunique())
n_cat = int(df_view["Category"].nunique())
avg_price = float(df_view["Price"].mean())
med_price = float(df_view["Price"].median())
valid_time = df_view["Time_Minutes"].dropna()
avg_time_val = f"{valid_time.mean():.1f} mnt" if len(valid_time) > 0 else "N/A"
med_time_desc = (
    f"Median {valid_time.median():.0f} mnt ({len(valid_time)} terisi)"
    if len(valid_time) > 0
    else "Tidak ada data terisi"
)
pct_unggulan = float((df_view["Target"] == 1).mean() * 100)
n_unggulan = int((df_view["Target"] == 1).sum())

with st.grid(4, gap="medium"):
    st.metric(
        "Total destinasi",
        f"{n_dest:,}",
        delta=f"{n_city} kota, {n_cat} kategori",
        delta_color="off",
        border=True,
        height="stretch",
        help="Jumlah destinasi wisata pada irisan filter aktif.",
    )
    st.metric(
        "Kelas unggulan",
        f"{pct_unggulan:.2f}%",
        delta=f"{n_unggulan} destinasi (Rating >= 4.6)",
        delta_color="off",
        border=True,
        height="stretch",
        help="Proporsi destinasi dengan skor Rating minimal 4.6.",
    )
    st.metric(
        "Rata-rata harga tiket",
        f"Rp{avg_price:,.0f}",
        delta=f"Median Rp{med_price:,.0f}",
        delta_color="off",
        border=True,
        height="stretch",
        help="Perbandingan rata-rata dengan median menunjukkan kemiringan distribusi harga.",
    )
    st.metric(
        "Rata-rata durasi",
        avg_time_val,
        delta=med_time_desc,
        delta_color="off",
        border=True,
        height="stretch",
        help="Durasi kunjungan hanya terisi pada sebagian destinasi sebelum imputasi median.",
    )

col_city, col_cat = st.columns(2)
with col_city.container(border=True, height="stretch"):
    st.subheader("Sebaran destinasi per kota dan kelas", anchor=False)
    st.caption("Komposisi jumlah destinasi Unggulan dan Reguler di lima kota besar Pulau Jawa.")
    city_spec = stacked_count_option(df_view, "City", horizontal=False)
    st.echarts_chart(
        city_spec,
        height=CHART_HEIGHT,
        alt="Jumlah destinasi Unggulan dan Reguler di setiap kota pada filter aktif",
    )

with col_cat.container(border=True, height="stretch"):
    st.subheader("Sebaran destinasi per kategori dan kelas", anchor=False)
    st.caption("Tempat Ibadah dan Budaya memiliki rasio Unggulan lebih tinggi dibanding kategori lain.")
    cat_spec = stacked_count_option(df_view, "Category", horizontal=True)
    st.echarts_chart(
        cat_spec,
        height=CHART_HEIGHT,
        alt="Jumlah destinasi Unggulan dan Reguler di setiap kategori wisata, tertinggi pada Tempat Ibadah dan Budaya",
    )

col_price, col_time = st.columns(2)
with col_price.container(border=True, height="stretch"):
    st.subheader("Sebaran harga tiket per kategori", anchor=False)
    st.caption("Harga tiket bertumpuk di rentang murah dengan ekor panjang pada Taman Hiburan dan Bahari.")
    price_box = boxplot_by_category_option(
        df_view, "Price", "Harga tiket (Rp)", color=COLOR_PRIMARY, value_format="%,d"
    )
    st.echarts_chart(
        price_box,
        height=CHART_HEIGHT,
        alt="Rentang harga tiket masuk per kategori wisata, dengan harga tertinggi pada Taman Hiburan dan Bahari",
    )

with col_time.container(border=True, height="stretch"):
    st.subheader("Sebaran durasi kunjungan per kategori", anchor=False)
    st.caption("Tempat Ibadah tidak memiliki catatan durasi sehingga ditandai oleh fitur Has_Time_Info.")
    if not valid_time.empty:
        time_box = boxplot_by_category_option(
            df_view, "Time_Minutes", "Durasi (menit)", color=COLOR_ACCENT, value_format="%,d"
        )
        st.echarts_chart(
            time_box,
            height=CHART_HEIGHT,
            alt="Rentang durasi kunjungan dalam menit per kategori wisata bagi baris yang memiliki data durasi",
        )
    else:
        st.info(
            "Seluruh baris pada filter terpilih memiliki nilai Time_Minutes kosong.",
            title="Durasi tidak tersedia",
            icon=":material/info:",
        )

col_pie, col_map = st.columns([1, 1.75])
with col_pie.container(border=True, height="stretch"):
    st.subheader("Proporsi kelas target", anchor=False)
    st.caption("Ketidakseimbangan kelas mendasari pemilihan F1-Score sebagai metrik utama.")
    st.echarts_chart(
        target_donut_option(df_view),
        height=360,
        alt=f"Perbandingan proporsi kelas target: {pct_unggulan:.1f}% Unggulan dan {100 - pct_unggulan:.1f}% Reguler",
    )

with col_map.container(border=True, height="stretch"):
    st.subheader("Peta lokasi destinasi wisata", anchor=False)
    st.caption("Titik hijau menandai kelas Unggulan dan abu-abu menandai kelas Reguler.")
    hide_anom = st.toggle(
        "Fokus Pulau Jawa (sembunyikan anomali koordinat Pelabuhan Marina di Batam)",
        value=True,
        key="ov_hide_anom",
    )
    df_map = df_view[df_view["Coord_Anomaly_Flag"] == 0] if hide_anom else df_view
    if not df_map.empty:
        st.pydeck_chart(
            destination_pydeck(df_map, focus_java=hide_anom),
            height=315,
            alt="Lokasi geografis destinasi wisata di Pulau Jawa yang dibedakan berdasarkan kelas Unggulan dan Reguler",
        )
    else:
        st.info(
            "Tidak ada koordinat destinasi yang tersisa untuk filter ini.",
            icon=":material/location_off:",
        )

with st.container(border=True):
    st.subheader("Ringkasan audit empat dimensi kualitas data", anchor=False)
    st.caption("Kondisi dataset mentah sebelum dan sesudah pembersihan serta integrasi empat tabel.")
    qa_table = pd.DataFrame(
        [
            (
                "Kelengkapan (Missing values)",
                "Unnamed: 11 kosong 100% (437/437); Time_Minutes kosong 53,09% (232/437)",
                "Unnamed: 11 dihapus; indikator Has_Time_Info dibuat; Time_Minutes diimputasi median di dalam Pipeline.",
            ),
            (
                "Konsistensi (Duplikasi)",
                "79 baris duplikat eksak di tourism_rating.csv (10.000 baris); Unnamed: 12 duplikat Place_Id",
                "tourism_rating.csv dideduplikasi menjadi 9.921 baris unik sebelum agregasi; Unnamed: 12 dihapus.",
            ),
            (
                "Konsistensi (Teks dan relasi)",
                "69 spasi berlebih di Description, 2 di Place_Tourism3; 10 nama paket tidak cocok persis",
                "Seluruh string dirapikan dengan strip; awalan '|' dan alias dinormalisasi sehingga kecocokan naik menjadi 292 destinasi.",
            ),
            (
                "Akurasi (Noise dan outlier)",
                "Error geocoding: Place_Id=9 (Pelabuhan Marina, Jakarta) tercatat di Batam (Lat=1.08); 40 outlier Price valid",
                "Anomali koordinat ditandai (Coord_Anomaly_Flag=1) serta Lat dan Long dikeluarkan dari X; outlier valid dipertahankan.",
            ),
            (
                "Ketepatan waktu dan relasi rating",
                "Snapshot statis 2021; korelasi Rating master vs rata-rata Place_Ratings hanya r = 0,0062",
                "Keterbatasan snapshot dicatat; Rating dan seluruh turunan Place_Ratings dikeluarkan dari matriks fitur X.",
            ),
        ],
        columns=["Dimensi kualitas data", "Temuan sebelum cleaning", "Tindakan dan kondisi sesudah cleaning"],
    )
    st.dataframe(
        qa_table,
        hide_index=True,
        alt="Ringkasan audit lima aspek kualitas data sebelum dan sesudah pembersihan",
    )
