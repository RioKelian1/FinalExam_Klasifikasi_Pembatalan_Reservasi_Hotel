# Hotel Booking Cancellation — Streamlit

Aplikasi klasifikasi pembatalan reservasi hotel menggunakan FNN dan TabNet, dilengkapi dashboard, prediksi satu reservasi, prediksi batch, perbandingan model, dan visualisasi SHAP.

## 1. Struktur folder artefak

Salin artefak dari Google Drive `Hotel_Booking_Classification/runs/deduplicated_v1/` ke folder `artifacts/` dengan struktur:

```text
hotel_booking_streamlit/
├── app.py
├── requirements.txt
└── artifacts/
    ├── models/
    │   ├── fnn_model.keras
    │   ├── tabnet_model.zip
    │   ├── fnn_preprocessor.pkl
    │   ├── tabnet_preprocessor.pkl
    │   ├── feature_metadata.json
    │   └── shap_cat_encoder.pkl
    ├── cache/
    │   └── shap_background_raw.csv
    └── results/
        ├── metrics/
        │   └── final_test_model_comparison.csv
        └── figures/
            ├── roc_curve_comparison.png
            ├── confusion_matrices_test.png
            ├── shap_fnn_summary.png
            ├── shap_tabnet_summary.png
            ├── shap_fnn_waterfall.png
            ├── shap_tabnet_waterfall.png
            └── tabnet_feature_importance.png
```

Folder `results/figures` dan `results/metrics` berasal dari folder `results/` pada eksperimen. Folder `cache` dan `models` disalin sesuai nama masing-masing.

## 2. Simpan encoder SHAP dari notebook

Notebook saat ini menyimpan background SHAP, tetapi encoder kategori khusus SHAP juga perlu disimpan agar penjelasan lokal di Streamlit memakai pemetaan kategori yang sama.

Tambahkan baris berikut pada Cell 61, setelah penyimpanan preprocessor:

```python
save_joblib(shap_cat_encoder, MODEL_DIR / "shap_cat_encoder.pkl")
```

Jalankan ulang Cell 61. Tidak perlu melatih ulang model atau menghitung ulang SHAP untuk menyimpan encoder selama variabel `shap_cat_encoder` masih tersedia di runtime.

## 3. Instalasi

Disarankan memakai environment Python yang kompatibel dengan versi library ketika notebook dilatih. Versi TensorFlow, PyTorch, scikit-learn, dan SHAP yang berbeda dapat menyebabkan ketidakcocokan model/preprocessor.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Instal dependensi:

```bash
pip install -r requirements.txt
```

## 4. Jalankan aplikasi

Dari folder proyek:

```bash
streamlit run app.py
```

Jika artefak disimpan di lokasi lain, atur environment variable `MODEL_DIR`, `RESULTS_DIR`, dan `CACHE_DIR` sebelum menjalankan aplikasi.

## 5. Catatan penggunaan

- Input harus memakai kolom fitur mentah yang sama dengan `raw_feature_columns` pada metadata.
- Kolom target `is_canceled` tidak perlu disertakan dalam CSV prediksi.
- Preprocessor yang telah dilatih digunakan apa adanya; aplikasi tidak melakukan `fit` ulang.
- Threshold awal mengikuti metadata eksperimen (default 0,50).
- Prediksi adalah estimasi model, bukan kepastian pembatalan.
- SHAP menjelaskan kontribusi fitur terhadap output model, bukan hubungan sebab-akibat.
