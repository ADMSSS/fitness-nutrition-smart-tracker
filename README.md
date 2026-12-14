# Fitness & Nutrition Smart Tracker

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-1F6E5C?style=flat-square)](https://admsss.github.io/fitness-nutrition-smart-tracker/)
[![License: MIT](https://img.shields.io/badge/License-MIT-14342B?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=flat-square)](https://fastapi.tiangolo.com/)

> **Live Demo Publik (GitHub Pages):** https://admsss.github.io/fitness-nutrition-smart-tracker/

Aplikasi web desktop lokal (dan versi demo publik *client-side* di GitHub Pages) berbasis **FastAPI**, **Tailwind CSS**, **Vanilla JavaScript**, dan **SQLite** yang mengintegrasikan tiga algoritma Machine Learning klasik secara modular untuk kebutuhan portofolio dan presentasi akademik:

1. **Linear Regression** — Prediksi kalori terbakar (*Calories Burnt Prediction*) dengan `StandardScaler` bebas *data leakage*.
2. **K-Nearest Neighbors (KNN)** — Klasifikasi kategori diet profil makronutrisi (`KNeighborsClassifier`, tuning $K = 1 \dots 20$) sekaligus pencarian **5 menu makanan terdekat** berbasis jarak Euclidean (`NearestNeighbors`).
3. **Naive Bayes** — Klasifikasi kategori diet resep dari teks nama masakan & daftar bahan menggunakan `TfidfVectorizer` dengan perbandingan varian `MultinomialNB`, `ComplementNB`, dan `BernoulliNB`.

---

## Struktur Folder Proyek

```text
fitness-nutrition-ml/
├── app.py                                      # Server utama FastAPI & REST API
├── database.py                                 # Inisialisasi & CRUD SQLite (tabel activity_history)
├── requirements.txt                            # Daftar dependensi Python
├── README.md                                   # Dokumentasi instalasi & penggunaan
├── dataset/                                    # Letakkan 3 file CSV Kaggle di sini
│   ├── exercise.csv
│   ├── calories.csv
│   └── RAW_recipes.csv
├── ml/
│   ├── train_all_models.py                     # Pipeline training 3 algoritma + 3 skenario split + export
│   ├── export_static_site.py                   # Exporter bobot model & aset statis ke docs/ (GitHub Pages)
│   ├── plotting.py                             # Helper grafik evaluasi Matplotlib/Seaborn
│   └── model_loader.py                         # Lazy loader model .joblib/.parquet/.json dengan error handling
├── docs/                                       # Paket statis publik siap GitHub Pages (https://admsss.github.io/fitness-nutrition-smart-tracker/)
├── models/                                     # Otomatis terisi setelah training
│   ├── lr_calories.joblib
│   ├── scaler_lr.joblib
│   ├── knn_nutrition.joblib
│   ├── nn_matcher.joblib
│   ├── scaler_knn.joblib
│   ├── menu_db.parquet
│   ├── nb_recipe.joblib
│   ├── tfidf_vectorizer.joblib
│   └── metrics.json
├── notebooks/
│   └── Fitness_Nutrition_Smart_Tracker.ipynb   # Notebook eksperimen lengkap siap presentasi dosen
├── static/
│   ├── eval/                                   # Grafik evaluasi (.png) otomatis terisi setelah training
│   │   ├── lr_actual_vs_pred.png
│   │   ├── knn_k_tuning.png
│   │   ├── knn_cm.png
│   │   ├── nb_comparison.png
│   │   └── nb_cm.png
│   └── js/
│       ├── evaluation.js                       # Renderer tab evaluasi Menu 5
│       └── main.js                             # Controller dashboard 5 menu
├── templates/
│   └── index.html                              # Dashboard desktop 5 menu
└── tests/
    ├── test_database.py
    ├── test_ml_pipeline.py
    └── test_api.py
```

---

## 1. Persiapan Dataset Kaggle

Unduh dataset berikut dari Kaggle, lalu salin ke folder `dataset/`:

1. **Calories Burnt Prediction** (`exercise.csv` dan `calories.csv`):
   - https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos
2. **Food.com Recipes and Interactions** (cukup ambil file `RAW_recipes.csv`):
   - https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions

Pastikan struktur folder `dataset/` menjadi:

```text
dataset/
├── exercise.csv
├── calories.csv
└── RAW_recipes.csv
```

---

## 2. Instalasi Dependensi

Masuk ke folder proyek `fitness-nutrition-ml/`:

```bash
cd fitness-nutrition-ml
```

Disarankan membuat *virtual environment* Python (Python 3.10–3.13):

```bash
python -m venv .venv
```

Aktifkan *virtual environment*:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows (CMD):**
  ```cmd
  .\.venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Instal seluruh dependensi:

```bash
pip install -r requirements.txt
```

---

## 3. Melatih Seluruh Model Machine Learning

Setelah ketiga file CSV berada di folder `dataset/`, jalankan skrip training:

```bash
python ml/train_all_models.py
```

Skrip ini secara otomatis akan:
1. Menjalankan eksperimen **3 skenario split (`80:20`, `70:30`, `60:40`)** bebas *data leakage* (`StandardScaler`, `MinMaxScaler`, dan `TfidfVectorizer` hanya di-`fit` pada data latih).
2. Melakukan tuning **$K = 1 \dots 20$** untuk KNN serta membandingkan **3 varian Naive Bayes** (`MultinomialNB`, `ComplementNB`, `BernoulliNB`).
3. Mengekspor seluruh model ke `models/*.joblib`, database menu `models/menu_db.parquet`, dan ringkasan evaluasi `models/metrics.json`.
4. Menghasilkan 5 grafik evaluasi beresolusi tinggi ke `static/eval/`.

> **Catatan Notebook:** Anda juga dapat membuka `notebooks/Fitness_Nutrition_Smart_Tracker.ipynb` di Jupyter Notebook / VS Code / Kaggle untuk mempresentasikan setiap sel eksperimen secara interaktif ke dosen.

---

## 4. Menjalankan Aplikasi Web Desktop

Jalankan server FastAPI lokal dengan Uvicorn:

```bash
uvicorn app:app --reload
```

Buka browser dan akses:

- Dashboard utama: `http://127.0.0.1:8000`
- Dokumentasi Swagger API otomatis: `http://127.0.0.1:8000/docs`

> Server tetap dapat dijalankan dengan aman meskipun file `.joblib` belum ada — endpoint API akan mengembalikan pesan terstruktur HTTP `503` tanpa crash.

---

## 5. Daftar Endpoint REST API

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/` | Menyajikan halaman dashboard desktop (`templates/index.html`) |
| `GET` | `/api/health` | Mengecek kesiapan model `.joblib` dan jumlah riwayat SQLite |
| `POST` | `/api/predict/calories` | Prediksi kalori terbakar (Linear Regression) + simpan ke SQLite |
| `POST` | `/api/predict/knn` | Klasifikasi kategori diet & 5 menu terdekat (KNN + Euclidean) + simpan ke SQLite |
| `POST` | `/api/predict/naive-bayes` | Klasifikasi kategori diet dari teks resep & probabilitas kelas + simpan ke SQLite |
| `GET` | `/api/history` | Membaca riwayat tabel `activity_history` (mendukung `?module=...&limit=...`) |
| `DELETE` | `/api/history/{id}` | Menghapus satu baris riwayat berdasarkan ID |
| `DELETE` | `/api/history` | Menghapus seluruh riwayat (atau sesuai `?module=...`) |
| `GET` | `/api/metrics` | Mengembalikan isi `models/metrics.json` dan status grafik evaluasi |

---

## 6. Menjalankan Pengujian Otomatis

```bash
pytest -v
```

---

## 7. Ringkasan Hasil Evaluasi Aktual (Split 80:20, Bebas Data Leakage)

| Algoritma | Dataset Kaggle | Konfigurasi Terbaik | Metrik Utama |
|---|---|---|---|
| **Linear Regression** | Calories Burnt (`15.000` baris) | `StandardScaler` + OLS | $R^2 = 0.9673$, MAE = `8.44 kkal`, RMSE = `11.49 kkal` |
| **K-Nearest Neighbors** | Food.com Recipes (`5.000` sampel bersih) | `MinMaxScaler` + `K = 12` (Euclidean) + `NearestNeighbors(n=5)` | Akurasi = `90.40%`, F1-Weighted = `0.9040` |
| **Naive Bayes** | Food.com Recipes (`5.000` teks resep) | `TfidfVectorizer(max_features=3000)` + `MultinomialNB` | Akurasi = `55.20%`, F1-Weighted = `0.4669` |

---

## Lisensi

Proyek ini dilisensikan di bawah **MIT License** — lihat file [LICENSE](LICENSE) untuk detail lengkap.
