# READ-ME — Penjelasan Berkas Proyek Final Project Data Mining

**Program Studi Sistem Informasi · Fakultas Ilmu Komputer · UPN "Veteran" Jawa Timur**  
**Kelompok 02 · Kelas E · Metodologi: CRISP-DM · Perbandingan Model: Dummy Baseline, KNN, Decision Tree, & Naive Bayes**

Proyek ini menyelesaikan kasus klasifikasi biner **Destinasi Wisata Indonesia** di 5 kota besar Pulau Jawa (Jakarta, Bandung, Yogyakarta, Semarang, Surabaya) menjadi kelas **Unggulan (`Rating >= 4.6`, Kelas `1` — 29,75%)** dan **Reguler (`Rating < 4.6`, Kelas `0` — 70,25%)** menggunakan karakteristik objektif destinasi & profil pengunjung tanpa kebocoran data (*Zero Data Leakage*).

---

## Penjelasan Singkat Isi Tiap Berkas (Sesuai Panduan Final Project)

| Nama Berkas / Folder | Peran & Isi Singkat |
| :--- | :--- |
| **`FP-DM-E-02-KODEPROGRAM-1.ipynb`** | **Program Utama (Bagian 1 — CRISP-DM Tahap 1–5):** Jupyter Notebook lengkap berisi *Business & Data Understanding* (4 skala atribut, statistik `ddof=0`, audit 4 masalah & 4 dimensi kualitas data, visualisasi EDA), *Data Preparation* (cleaning, agregasi `tourism_rating` + `user`, integrasi `package_tourism`, diskritisasi `pd.cut`, seleksi fitur Filter, split 75/25 `stratify=y`), *Modeling* (`Pipeline` anti-leakage untuk `DummyClassifier` Baseline, `KNeighborsClassifier`, `DecisionTreeClassifier`, dan `GaussianNB` beserta tuning 5-Fold Stratified CV pada `X_train`), *Evaluation* (perbandingan Confusion Matrix multi-model, analisis *Accuracy Trap*, kurva *Underfitting/Overfitting* `max_depth`, Threshold Tuning, Gini & Permutation Importance, analisis 32 *Hidden Gems*), serta ekspor artefak ke `data/processed/`. Kompatibel lokal, Google Colab, maupun pembacaan langsung dari `FP-DM-E-02-DATASET.zip`. |
| **`FP-DM-E-02-KODEPROGRAM-2.py`** | **Program Dashboard & Deployment (Bagian 2 — CRISP-DM Tahap 6):** Aplikasi web interaktif berbasis **Streamlit + Plotly** dengan 4 tab utama: *(1) Overview & EDA*, *(2) Metodologi & Data Preparation*, *(3) Evaluasi & Perbandingan Multi-Model + Simulasi Threshold*, serta *(4) Simulator Prediksi Destinasi Baru*. Dilengkapi mode *fallback* otomatis membangun ulang model dari `data/raw/` atau `FP-DM-E-02-DATASET.zip` jika folder `data/processed/` belum tersedia saat deploy di Streamlit Cloud. |
| **`FP-DM-E-02-DATASET.zip`** | **Dataset Mentah Kemasan Pengumpulan:** Arsip ZIP berisi 4 berkas CSV mentah asli sebelum *Data Preparation* (`tourism_with_id.csv`, `tourism_rating.csv`, `user.csv`, `package_tourism.csv`) dengan integritas byte identik terhadap `data/raw/`. |
| **`data/raw/`** | Folder berisi salinan utuh 4 berkas CSV mentah (*read-only*) untuk pembacaan langsung oleh notebook, skrip audit, dan Streamlit di workspace lokal/GitHub. |
| **`data/processed/`** | Folder hasil ekspor terverifikasi dari notebook (`dataset_final_clean.csv`, `evaluasi_model.csv`, `eksperimen_max_depth.csv`, `cv_results.csv`, `threshold_analysis.csv`, `feature_importance.csv`, `test_predictions.csv`, dan `best_model.joblib`). |
| **`requirements.txt`** | Daftar dependensi minimal (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `plotly`, `joblib`) untuk menjalankan aplikasi atau deploy ke Streamlit Community Cloud. |

---

## Ringkasan Perbandingan Model (`X_test`, `n = 110`)

| Model | CV Accuracy (Train 5-Fold) | CV F1 (Train 5-Fold) | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy Classifier (Most Frequent)** | 70,34% ± 0,53% | 0,0000 | 70,00% | 0,00% | 0,00% | 0,0000 | 0,5000 | 77 / 0 / 33 / 0 |
| **KNN (`k=3`, StandardScaler)** | 69,74% ± 2,25% | 0,4369 ± 0,0572 | **70,91%** | **52,17%** | 36,36% | 0,4286 | **0,6574** | 66 / 11 / 21 / 12 |
| **Decision Tree (`depth=3`, Balanced) ★** | 60,85% ± 8,65% | **0,5244 ± 0,0592** | 55,45% | 37,10% | **69,70%** | **0,4842** | 0,6344 | 38 / 39 / 10 / 23 |
| **Decision Tree (`depth=4`, Default)** | 71,57% ± 2,34% | 0,3232 ± 0,1369 | 67,27% | 42,11% | 24,24% | 0,3077 | 0,5640 | 66 / 11 / 25 / 8 |
| **Naive Bayes (`GaussianNB`, StandardScaler)** | **71,88% ± 5,21%** | 0,3406 ± 0,1259 | 67,27% | 42,11% | 24,24% | 0,3077 | 0,6407 | 66 / 11 / 25 / 8 |

★ Model terbaik terpilih berdasarkan F1-Score tertinggi pada data latih (CV) dan data uji (*Balanced*), serta interpretabilitas aturan keputusan (*if-then rules*).

---

## Cara Menjalankan Proyek

### 1. Menjalankan Notebook (`FP-DM-E-02-KODEPROGRAM-1.ipynb`)
- **Lokal:** Buka `FP-DM-E-02-KODEPROGRAM-1.ipynb` di JupyterLab / VS Code, lalu jalankan **Run All**.
- **Google Colab:** Unggah `FP-DM-E-02-KODEPROGRAM-1.ipynb` bersama `FP-DM-E-02-DATASET.zip` (atau ke-4 file CSV mentahnya) ke `/content/`, lalu klik **Runtime → Run all** (*Smart Loader* otomatis mendeteksi jalur berkas).

### 2. Menjalankan Aplikasi Streamlit (`FP-DM-E-02-KODEPROGRAM-2.py`)
```bash
# Buat virtual environment (opsional bila belum ada)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Jalankan dashboard interaktif
streamlit run FP-DM-E-02-KODEPROGRAM-2.py
```
