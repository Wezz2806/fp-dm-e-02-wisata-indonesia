# READ-ME: Penjelasan Berkas Proyek Final Project Data Mining

Program Studi Sistem Informasi, Fakultas Ilmu Komputer, UPN "Veteran" Jawa Timur  
Kelompok 02 · Kelas E · Metodologi: CRISP-DM · Perbandingan Model: Dummy Baseline, KNN, Decision Tree, dan Naive Bayes

Proyek ini menyelesaikan klasifikasi biner destinasi wisata Indonesia pada lima kota besar Pulau Jawa (Jakarta, Bandung, Yogyakarta, Semarang, dan Surabaya) menjadi kelas Unggulan (`Rating >= 4.6`, Kelas `1`, 29,75%) dan Reguler (`Rating < 4.6`, Kelas `0`, 70,25%) memakai karakteristik objektif destinasi dan profil pengunjung tanpa kebocoran data.

## Penjelasan Singkat Isi Tiap Berkas (Sesuai Panduan Final Project)

| Nama Berkas / Folder | Peran dan Isi Singkat |
| :--- | :--- |
| `FP-DM-E-02-KODEPROGRAM-1.ipynb` | Program utama CRISP-DM Tahap 1 sampai 5: *Business & Data Understanding* (4 skala atribut, statistik `ddof=0`, audit 4 masalah dan 4 dimensi kualitas data, visualisasi EDA), *Data Preparation* (pembersihan, agregasi `tourism_rating` dan `user`, integrasi `package_tourism`, diskritisasi `pd.cut`, split 75/25 `stratify=y` sebelum seleksi korelasi pada data latih), *Modeling* (`Pipeline` anti-leakage untuk `DummyClassifier`, `KNeighborsClassifier`, `DecisionTreeClassifier`, dan `GaussianNB` dengan 5-Fold Stratified CV pada `X_train`), *Evaluation* (Confusion Matrix multi-model, *Accuracy Trap*, kurva *Underfitting/Overfitting* `max_depth`, simulasi threshold, Gini dan Permutation Importance, analisis 32 *hidden gems*), serta ekspor artefak ke `data/processed/`. Kompatibel lokal, Google Colab, dan arsip `FP-DM-E-02-DATASET.zip`. |
| `FP-DM-E-02-KODEPROGRAM-2.py` | Entrypoint aplikasi dashboard Streamlit (Tahap 6 Deployment) berbasis `st.navigation` dan `st.Page` yang menghubungkan empat halaman interaktif di `app_pages/`. |
| `app_pages/overview.py` | Halaman Overview & data: filter kota/kategori/kelas terhubung ke parameter URL (`bind="query-params"`), KPI ringkas, grafik ECharts (batang bertumpuk, boxplot harga dan durasi, donat proporsi), peta PyDeck Pulau Jawa, dan tabel audit kualitas data. |
| `app_pages/methodology.py` | Halaman Metodologi CRISP-DM: enam tahap alur kerja, tabel pemetaan empat skala pengukuran atribut, heatmap korelasi Pearson khusus data latih (`n = 327`), dan ringkasan split latih/uji. |
| `app_pages/evaluation.py` | Halaman Evaluasi model: perbandingan multi-metrik, Confusion Matrix interaktif, kurva tuning hyperparameter Decision Tree dan KNN, simulasi threshold berbasis `@st.fragment`, Gini dan Permutation Importance, serta tabel kandidat *hidden gems*. |
| `app_pages/simulator.py` | Halaman Simulator prediksi: tiga profil contoh dan form input fitur untuk memprediksi kelas destinasi baru memakai `best_model.joblib` beserta alur aturan *if-then* dan grafik probabilitas. |
| `utils/data_pipeline.py` | Modul logika murni pembersihan data, pemrosesan fitur, rebuild fallback dari data mentah/ZIP, perhitungan metrik threshold, dan ekstraksi aturan pohon keputusan. |
| `utils/cache.py` | Pembungkus `@st.cache_data` dan `@st.cache_resource` untuk pemuatan artefak dan model terbaik di Streamlit. |
| `utils/charts.py` | Modul penyusun opsi grafik Apache ECharts (`st.echarts_chart`) dan peta PyDeck (`st.pydeck_chart`). |
| `.streamlit/config.toml` | Konfigurasi tema terang native Streamlit (palet warna teal-slate, Google Fonts *Plus Jakarta Sans* dan *JetBrains Mono*, serta warna grafik dan tabel). |
| `FP-DM-E-02-DATASET.zip` | Arsip ZIP dataset mentah pengumpulan berisi 4 berkas CSV asli sebelum *Data Preparation* (`tourism_with_id.csv`, `tourism_rating.csv`, `user.csv`, `package_tourism.csv`). |
| `data/raw/` | Salinan utuh 4 berkas CSV mentah (*read-only*) untuk pembacaan langsung oleh notebook, skrip pengujian, dan fallback Streamlit. |
| `data/processed/` | Artefak terverifikasi hasil ekspor notebook (`dataset_final_clean.csv`, `evaluasi_model.csv`, `eksperimen_max_depth.csv`, `cv_results.csv`, `threshold_analysis.csv`, `feature_importance.csv`, `test_predictions.csv`, dan `best_model.joblib`). |
| `tests/` | Pengujian otomatis logika pipeline (`test_data_pipeline.py`) dan perilaku antarmuka multipage Streamlit (`test_streamlit_app.py`) dengan `AppTest`. |
| `requirements.txt` | Daftar dependensi minimal aplikasi dashboard Streamlit (`streamlit>=1.68.0`, `pandas>=2.2.0`, `numpy>=1.26.0`, `scikit-learn>=1.5.0`, `joblib>=1.4.0`). Untuk menjalankan ulang notebook secara lokal, pasang juga `matplotlib`, `seaborn`, dan `nbconvert`. |

## Ringkasan Perbandingan Model (`X_test`, `n = 110`)

| Model | CV Accuracy (Train 5-Fold) | CV F1 (Train 5-Fold) | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Classifier (Most Frequent) | 70,34% ± 0,53% | 0,0000 | 70,00% | 0,00% | 0,00% | 0,0000 | 0,5000 | 77 / 0 / 33 / 0 |
| KNN (`k=3`, StandardScaler) | 69,74% ± 2,25% | 0,4369 ± 0,0572 | 70,91% | 52,17% | 36,36% | 0,4286 | 0,6574 | 66 / 11 / 21 / 12 |
| Decision Tree (`depth=3`, Balanced) ★ | 60,85% ± 8,65% | 0,5244 ± 0,0592 | 55,45% | 37,10% | 69,70% | 0,4842 | 0,6344 | 38 / 39 / 10 / 23 |
| Decision Tree (`depth=4`, Default) | 71,57% ± 2,34% | 0,3232 ± 0,1369 | 67,27% | 42,11% | 24,24% | 0,3077 | 0,5640 | 66 / 11 / 25 / 8 |
| Naive Bayes (`GaussianNB`, StandardScaler) | 71,88% ± 5,21% | 0,3406 ± 0,1259 | 67,27% | 42,11% | 24,24% | 0,3077 | 0,6407 | 66 / 11 / 25 / 8 |

★ Model terbaik terpilih berdasarkan CV F1 dan Test F1 tertinggi serta keterbacaan aturan keputusan (*if-then rules*).

## Cara Menjalankan Proyek

### 1. Menjalankan Notebook (`FP-DM-E-02-KODEPROGRAM-1.ipynb`)
- Lokal: buka `FP-DM-E-02-KODEPROGRAM-1.ipynb` di JupyterLab atau VS Code, lalu jalankan **Run All** memakai environment `.venv`.
- Google Colab: unggah `FP-DM-E-02-KODEPROGRAM-1.ipynb` bersama `FP-DM-E-02-DATASET.zip` (atau ke-4 file CSV mentahnya) ke `/content/`, lalu pilih menu **Runtime > Run all**.

### 2. Menjalankan Aplikasi Streamlit (`FP-DM-E-02-KODEPROGRAM-2.py`)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run FP-DM-E-02-KODEPROGRAM-2.py
```

### 3. Menjalankan Pengujian Otomatis
```bash
python -m unittest discover -s tests -v
```
