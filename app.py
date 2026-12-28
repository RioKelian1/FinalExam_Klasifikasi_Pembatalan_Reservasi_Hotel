import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
import tensorflow as tf
from pytorch_tabnet.tab_model import TabNetClassifier

# =========================================================
# KONFIGURASI APLIKASI
# =========================================================
st.set_page_config(
    page_title="Hotel Booking Cancellation | ML Dashboard",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Bisa diatur melalui environment variable MODEL_DIR.
DEFAULT_MODEL_DIR = Path("artifacts/models")
DEFAULT_RESULTS_DIR = Path("artifacts/results")
DEFAULT_CACHE_DIR = Path("artifacts/cache")

MODEL_DIR = Path(os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR)))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", str(DEFAULT_RESULTS_DIR)))
CACHE_DIR = Path(os.getenv("CACHE_DIR", str(DEFAULT_CACHE_DIR)))

# Tema visual: merah tua sebagai warna utama dan header navigasi.
DARK_RED = "#7A1426"
RED = "#A3263D"
LIGHT_RED = "#F7E9EC"
TEXT_DARK = "#252525"

st.markdown(
    f"""
    <style>
    :root {{
        --primary-color: {DARK_RED};
    }}
    .stApp {{ background: #FAFAFB; color: {TEXT_DARK}; }}
    [data-testid="stSidebar"] {{
        background: #F4F1F2;
        border-right: 1px solid #E3DADD;
    }}
    [data-testid="stSidebar"] .stRadio > label {{
        font-weight: 600;
    }}
    .sidebar-brand {{
        background: {DARK_RED};
        color: white;
        padding: 16px 14px;
        border-radius: 10px;
        margin-bottom: 18px;
    }}
    .sidebar-brand h2 {{
        color: white; font-size: 18px; margin: 0;
    }}
    .sidebar-brand p {{
        color: #F5DDE2; font-size: 12px; margin: 5px 0 0 0;
    }}
    .main-header {{
        background: {DARK_RED};
        color: white;
        padding: 22px 24px;
        border-radius: 12px;
        margin-bottom: 22px;
    }}
    .main-header h1 {{ color: white; margin: 0; font-size: 27px; }}
    .main-header p {{ color: #F8E8EB; margin: 7px 0 0 0; }}
    div[data-testid="stMetric"] {{
        background: white; border: 1px solid #E9E4E6;
        padding: 14px; border-radius: 10px;
    }}
    .section-label {{
        color: {DARK_RED}; font-weight: 750; letter-spacing: .04em;
        text-transform: uppercase; font-size: 12px;
    }}
    .stButton > button[kind="primary"] {{
        background: {DARK_RED}; border-color: {DARK_RED};
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# UTILITAS PEMUATAN ARTEFAK
# =========================================================
@st.cache_resource(show_spinner="Memuat model dan preprocessing...")
def load_artifacts(model_dir_text, results_dir_text, cache_dir_text):
    model_dir = Path(model_dir_text)
    results_dir = Path(results_dir_text)
    cache_dir = Path(cache_dir_text)

    required = [
        model_dir / "fnn_model.keras",
        model_dir / "tabnet_model.zip",
        model_dir / "fnn_preprocessor.pkl",
        model_dir / "tabnet_preprocessor.pkl",
        model_dir / "feature_metadata.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Artefak berikut belum ditemukan:\n" + "\n".join(missing)
        )

    fnn = tf.keras.models.load_model(model_dir / "fnn_model.keras")
    tabnet = TabNetClassifier()
    tabnet.load_model(str(model_dir / "tabnet_model.zip"))

    fnn_prep = joblib.load(model_dir / "fnn_preprocessor.pkl")
    tabnet_prep = joblib.load(model_dir / "tabnet_preprocessor.pkl")

    with open(model_dir / "feature_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    metrics_path = results_dir / "metrics" / "final_test_model_comparison.csv"
    metrics = pd.read_csv(metrics_path, index_col=0) if metrics_path.exists() else None

    bg_path = cache_dir / "shap_background_raw.csv"
    background = pd.read_csv(bg_path) if bg_path.exists() else None

    figure_paths = {
        "ROC Curve": results_dir / "figures" / "roc_curve_comparison.png",
        "Confusion Matrix": results_dir / "figures" / "confusion_matrices_test.png",
        "FNN SHAP Summary": results_dir / "figures" / "shap_fnn_summary.png",
        "TabNet SHAP Summary": results_dir / "figures" / "shap_tabnet_summary.png",
        "TabNet Feature Importance": results_dir / "figures" / "tabnet_feature_importance.png",
        "FNN SHAP Waterfall": results_dir / "figures" / "shap_fnn_waterfall.png",
        "TabNet SHAP Waterfall": results_dir / "figures" / "shap_tabnet_waterfall.png",
    }
    return fnn, tabnet, fnn_prep, tabnet_prep, metadata, metrics, background, figure_paths


try:
    (
        fnn_model, tabnet_model, fnn_preprocessor, tabnet_preprocessor,
        metadata, metrics_df, shap_background, figure_paths
    ) = load_artifacts(str(MODEL_DIR), str(RESULTS_DIR), str(CACHE_DIR))
    artifacts_ok = True
except Exception as exc:
    artifacts_ok = False
    st.error("Model belum berhasil dimuat.")
    st.exception(exc)
    st.info(
        "Pastikan folder artifacts berisi models, results, dan cache dari "
        "eksperimen deduplicated_v1. Lihat README untuk struktur folder."
    )

# =========================================================
# HEADER & NAVIGASI
# =========================================================
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
      <h2>HOTEL CANCELLATION</h2>
      <p>Machine Learning • FNN & TabNet • Explainable AI</p>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGASI UTAMA",
    [
        "Dashboard",
        "Prediksi Reservasi",
        "Prediksi Batch",
        "Perbandingan Model",
        "Explainable AI (SHAP)",
        "Tentang Proyek"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("**MODEL AKTIF**")
st.sidebar.write("• Feedforward Neural Network")
st.sidebar.write("• TabNet")
st.sidebar.caption("Ambang klasifikasi default: 0,50")

if not artifacts_ok:
    st.stop()

feature_columns = metadata["raw_feature_columns"]
numeric_columns = metadata["numeric_columns"]
categorical_columns = metadata["categorical_columns"]
threshold = float(metadata.get("threshold", 0.5))

# Statistik dasar dari preprocessor yang telah di-fit pada training set.
num_pipeline_fnn = fnn_preprocessor.named_transformers_["num"]
num_medians = dict(zip(
    numeric_columns,
    num_pipeline_fnn.named_steps["imputer"].statistics_
))
cat_pipeline_fnn = fnn_preprocessor.named_transformers_["cat"]
cat_modes = dict(zip(
    categorical_columns,
    cat_pipeline_fnn.named_steps["imputer"].statistics_
))
ohe = cat_pipeline_fnn.named_steps["onehot"]
cat_choices = {
    col: list(values)
    for col, values in zip(categorical_columns, ohe.categories_)
}

def prepare_raw_frame(frame):
    """Pastikan urutan dan nama fitur sama persis dengan notebook."""
    frame = frame.copy()
    for col in feature_columns:
        if col not in frame.columns:
            if col in numeric_columns:
                frame[col] = num_medians[col]
            else:
                frame[col] = cat_modes[col]
    frame = frame[feature_columns]
    for col in numeric_columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in categorical_columns:
        frame[col] = frame[col].where(frame[col].notna(), cat_modes[col])
    return frame

def transform_fnn(frame):
    return fnn_preprocessor.transform(prepare_raw_frame(frame)).astype("float32")

def transform_tabnet(frame):
    transformed = tabnet_preprocessor.transform(prepare_raw_frame(frame)).astype("float32")
    cat_idxs = metadata.get("tabnet_cat_idxs", [])
    if len(cat_idxs):
        transformed[:, cat_idxs] += 1
    return np.nan_to_num(transformed, nan=0.0).astype("float32")

def predict_probabilities(frame):
    x_fnn = transform_fnn(frame)
    x_tabnet = transform_tabnet(frame)
    p_fnn = fnn_model.predict(x_fnn, verbose=0).reshape(-1)
    p_tabnet = tabnet_model.predict_proba(x_tabnet)[:, 1]
    return p_fnn, p_tabnet

def risk_label(prob):
    if prob >= 0.70:
        return "Risiko tinggi"
    if prob >= threshold:
        return "Risiko sedang"
    return "Risiko rendah"

def show_probability(prob):
    st.metric("Probabilitas pembatalan", f"{prob:.1%}", risk_label(prob))
    st.progress(float(np.clip(prob, 0, 1)))

def build_input_form():
    """Form input dibangun dari metadata/preprocessor, bukan menebak kolom."""
    values = {}
    with st.form("single_booking_form"):
        st.markdown("#### Informasi reservasi")
        left, right = st.columns(2)
        for i, col in enumerate(feature_columns):
            target_col = left if i % 2 == 0 else right
            with target_col:
                if col in numeric_columns:
                    default = float(num_medians.get(col, 0) or 0)
                    # Tanggal kalender dan lead time memiliki rentang integer.
                    if col in {
                        "arrival_date_year", "arrival_date_week_number",
                        "arrival_date_day_of_month", "arrival_month_num",
                        "arrival_weekday", "stays_in_weekend_nights",
                        "stays_in_week_nights", "adults", "children",
                        "babies", "previous_cancellations",
                        "previous_bookings_not_canceled", "booking_changes",
                        "days_in_waiting_list", "required_car_parking_spaces",
                        "total_of_special_requests", "lead_time"
                    }:
                        values[col] = st.number_input(
                            col.replace("_", " ").title(),
                            min_value=0, value=max(0, int(round(default))),
                            step=1, key=f"input_{col}"
                        )
                    else:
                        values[col] = st.number_input(
                            col.replace("_", " ").title(),
                            value=default, key=f"input_{col}"
                        )
                else:
                    options = cat_choices.get(col, [])
                    if not options:
                        options = [cat_modes[col]]
                    mode = cat_modes.get(col, options[0])
                    idx = options.index(mode) if mode in options else 0
                    values[col] = st.selectbox(
                        col.replace("_", " ").title(),
                        options=options, index=idx, key=f"input_{col}"
                    )
        submitted = st.form_submit_button(
            "Jalankan Prediksi", type="primary", use_container_width=True
        )
    return submitted, pd.DataFrame([values], columns=feature_columns)

def display_shap_explanation(model_name, raw_frame):
    """Permutation SHAP untuk satu input; dihitung saat diminta pengguna."""
    if shap_background is None:
        st.warning("Background SHAP tidak ditemukan. Penjelasan lokal tidak tersedia.")
        return

    with st.spinner(f"Menghitung penjelasan SHAP untuk {model_name}..."):
        bg = shap_background[feature_columns].copy()
        # Batasi background agar respons aplikasi lebih ringan.
        bg = bg.sample(min(20, len(bg)), random_state=42)
        combined = pd.concat([bg, raw_frame[feature_columns]], ignore_index=True)

        # Encoding numerik konsisten untuk masker; kategori dipetakan berdasarkan
        # urutan kategori training yang tersimpan pada OneHotEncoder.
        shap_cat_encoder = joblib.load(MODEL_DIR / "shap_cat_encoder.pkl") \
            if (MODEL_DIR / "shap_cat_encoder.pkl").exists() else None

        if shap_cat_encoder is None:
            st.warning(
                "Encoder SHAP tidak disimpan sebagai artefak terpisah. "
                "Gunakan grafik SHAP global pada halaman Explainable AI."
            )
            return

        def encode_shap(df):
            out = df.copy()
            out[categorical_columns] = shap_cat_encoder.transform(
                out[categorical_columns].astype(str)
            )
            return out.astype("float64").to_numpy()

        def decode_shap(arr):
            out = pd.DataFrame(arr, columns=feature_columns)
            out[categorical_columns] = shap_cat_encoder.inverse_transform(
                out[categorical_columns]
            )
            return out

        background_encoded = encode_shap(bg)
        input_encoded = encode_shap(raw_frame[feature_columns])

        def predict_shap(arr):
            decoded = decode_shap(arr)
            if model_name == "FNN":
                return fnn_model.predict(transform_fnn(decoded), verbose=0).ravel()
            return tabnet_model.predict_proba(transform_tabnet(decoded))[:, 1]

        explainer = shap.Explainer(
            predict_shap,
            shap.maskers.Independent(background_encoded),
            algorithm="permutation",
            feature_names=feature_columns
        )
        explanation = explainer(
            input_encoded,
            max_evals=2 * len(feature_columns) + 1
        )
        vals = np.asarray(explanation.values).reshape(-1)
        shap_df = pd.DataFrame({
            "Fitur": feature_columns,
            "Kontribusi SHAP": vals
        })
        shap_df["Absolut"] = shap_df["Kontribusi SHAP"].abs()
        shap_df = shap_df.sort_values("Absolut", ascending=False).head(12)
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = [DARK_RED if x > 0 else "#597A9B" for x in shap_df["Kontribusi SHAP"]]
        ax.barh(shap_df["Fitur"][::-1], shap_df["Kontribusi SHAP"][::-1], color=colors[::-1])
        ax.axvline(0, color="#555", linewidth=0.8)
        ax.set_title(f"Kontribusi SHAP Lokal — {model_name}")
        ax.set_xlabel("Dampak terhadap probabilitas kelas pembatalan")
        fig.tight_layout()
        st.pyplot(fig)
        st.caption(
            "Nilai SHAP positif mendorong prediksi ke arah pembatalan; "
            "nilai negatif mendorong ke arah tidak dibatalkan. SHAP bukan bukti kausalitas."
        )
        st.dataframe(shap_df.drop(columns="Absolut"), use_container_width=True)

# =========================================================
# PAGE: DASHBOARD
# =========================================================
if page == "Dashboard":
    st.markdown(
        """
        <div class="main-header">
          <h1>Dashboard Prediksi Pembatalan Reservasi Hotel</h1>
          <p>Analisis performa Feedforward Neural Network dan TabNet dengan Explainable AI.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if metrics_df is not None:
        preferred = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
        available = [m for m in preferred if m in metrics_df.columns]
        fnn_row = metrics_df.loc[metrics_df.index.str.contains("FNN", case=False)].iloc[0]
        tab_row = metrics_df.loc[metrics_df.index.str.contains("TabNet", case=False)].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Model FNN • ROC-AUC", f"{fnn_row.get('ROC-AUC', np.nan):.3f}")
        c2.metric("Model TabNet • ROC-AUC", f"{tab_row.get('ROC-AUC', np.nan):.3f}")
        best_model = "FNN" if fnn_row.get("F1-Score", 0) >= tab_row.get("F1-Score", 0) else "TabNet"
        c3.metric("F1-score lebih tinggi", best_model)
        st.markdown("### Ringkasan performa model")
        st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
    else:
        st.warning("File metrik belum tersedia.")

    st.markdown("### Visualisasi evaluasi")
    for title in ["ROC Curve", "Confusion Matrix"]:
        path = figure_paths[title]
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), use_container_width=True)
    st.caption(
        "Metrik berasal dari test set eksperimen. Hasil ini menggambarkan data uji "
        "yang digunakan dan bukan jaminan performa pada seluruh hotel atau periode mendatang."
    )

# =========================================================
# PAGE: SINGLE PREDICTION
# =========================================================
elif page == "Prediksi Reservasi":
    st.markdown(
        f'<div class="main-header"><h1>Prediksi Satu Reservasi</h1>'
        f'<p>Masukkan informasi reservasi untuk memperoleh estimasi risiko pembatalan.</p></div>',
        unsafe_allow_html=True
    )
    submitted, input_df = build_input_form()
    if submitted:
        p_fnn, p_tabnet = predict_probabilities(input_df)
        st.session_state["last_input"] = input_df
        st.session_state["last_prediction"] = {
            "FNN": float(p_fnn[0]), "TabNet": float(p_tabnet[0])
        }
        st.markdown("### Hasil prediksi")
        a, b = st.columns(2)
        with a:
            st.subheader("Feedforward Neural Network")
            show_probability(float(p_fnn[0]))
            st.write("Prediksi:", "Dibatalkan" if p_fnn[0] >= threshold else "Tidak dibatalkan")
        with b:
            st.subheader("TabNet")
            show_probability(float(p_tabnet[0]))
            st.write("Prediksi:", "Dibatalkan" if p_tabnet[0] >= threshold else "Tidak dibatalkan")

        if (p_fnn[0] >= threshold) != (p_tabnet[0] >= threshold):
            st.warning("Kedua model memberikan kelas prediksi yang berbeda. Periksa probabilitas dan penjelasannya.")
        else:
            st.info("Kedua model menghasilkan kelas prediksi yang sama.")
        st.markdown("### Penjelasan prediksi")
        shap_model = st.selectbox("Pilih model untuk penjelasan SHAP", ["FNN", "TabNet"])
        if st.button("Hitung SHAP untuk reservasi ini", type="primary"):
            display_shap_explanation(shap_model, input_df)

# =========================================================
# PAGE: BATCH PREDICTION
# =========================================================
elif page == "Prediksi Batch":
    st.markdown(
        f'<div class="main-header"><h1>Prediksi Batch Reservasi</h1>'
        f'<p>Unggah CSV berisi beberapa reservasi dengan kolom fitur yang sesuai.</p></div>',
        unsafe_allow_html=True
    )
    st.info("CSV harus menggunakan nama kolom fitur mentah yang sama dengan notebook. Kolom target tidak diperlukan.")
    st.download_button(
        "Unduh template CSV",
        data=pd.DataFrame(columns=feature_columns).to_csv(index=False).encode("utf-8"),
        file_name="template_input_reservasi.csv",
        mime="text/csv"
    )
    upload = st.file_uploader("Unggah file CSV", type=["csv"])
    if upload is not None:
        try:
            batch = pd.read_csv(upload)
            missing_cols = [c for c in feature_columns if c not in batch.columns]
            if missing_cols:
                st.error("Kolom berikut belum tersedia: " + ", ".join(missing_cols))
            elif len(batch) == 0:
                st.warning("File CSV tidak memiliki baris data.")
            else:
                batch = prepare_raw_frame(batch)
                if st.button("Prediksi seluruh baris", type="primary"):
                    with st.spinner("Menjalankan prediksi batch..."):
                        p1, p2 = predict_probabilities(batch)
                        output = batch.copy()
                        output["probabilitas_fnn"] = p1
                        output["prediksi_fnn"] = np.where(p1 >= threshold, "Dibatalkan", "Tidak dibatalkan")
                        output["probabilitas_tabnet"] = p2
                        output["prediksi_tabnet"] = np.where(p2 >= threshold, "Dibatalkan", "Tidak dibatalkan")
                        output["kesesuaian_model"] = np.where(
                            output["prediksi_fnn"] == output["prediksi_tabnet"],
                            "Sama", "Berbeda"
                        )
                        st.session_state["batch_output"] = output
                if "batch_output" in st.session_state:
                    out = st.session_state["batch_output"]
                    st.dataframe(out, use_container_width=True)
                    st.download_button(
                        "Unduh hasil prediksi CSV",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_reservasi.csv",
                        mime="text/csv"
                    )
        except Exception as exc:
            st.error(f"Gagal membaca CSV: {exc}")

# =========================================================
# PAGE: MODEL COMPARISON
# =========================================================
elif page == "Perbandingan Model":
    st.markdown(
        f'<div class="main-header"><h1>Perbandingan Model</h1>'
        f'<p>Evaluasi FNN dan TabNet pada test set yang sama.</p></div>',
        unsafe_allow_html=True
    )
    if metrics_df is not None:
        st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
        metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"] if c in metrics_df.columns]
        if metric_cols:
            chart_data = metrics_df[metric_cols].T
            st.bar_chart(chart_data)
        st.caption("Perhatikan precision dan recall kelas pembatalan bersama F1-score, ROC-AUC, dan PR-AUC; accuracy saja tidak cukup.")
    else:
        st.warning("Metrik perbandingan tidak ditemukan.")

# =========================================================
# PAGE: EXPLAINABLE AI
# =========================================================
elif page == "Explainable AI (SHAP)":
    st.markdown(
        f'<div class="main-header"><h1>Explainable AI — SHAP</h1>'
        f'<p>Interpretasi faktor yang berkontribusi terhadap prediksi pembatalan.</p></div>',
        unsafe_allow_html=True
    )
    st.warning("SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat.")
    for title in ["FNN SHAP Summary", "TabNet SHAP Summary", "FNN SHAP Waterfall", "TabNet SHAP Waterfall", "TabNet Feature Importance"]:
        path = figure_paths[title]
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), use_container_width=True)
    st.markdown("### Penjelasan lokal")
    if "last_input" in st.session_state:
        chosen = st.selectbox("Model", ["FNN", "TabNet"], key="shap_local_model")
        if st.button("Hitung SHAP untuk prediksi terakhir"):
            display_shap_explanation(chosen, st.session_state["last_input"])
    else:
        st.info("Lakukan prediksi satu reservasi terlebih dahulu untuk menghitung penjelasan lokal.")

# =========================================================
# PAGE: ABOUT
# =========================================================
elif page == "Tentang Proyek":
    st.markdown(
        f'<div class="main-header"><h1>Tentang Proyek</h1>'
        f'<p>Klasifikasi pembatalan reservasi hotel menggunakan pembelajaran mesin.</p></div>',
        unsafe_allow_html=True
    )
    st.markdown(
        """
        **Tujuan:** membandingkan Feedforward Neural Network (FNN) dan TabNet
        untuk mengklasifikasikan apakah reservasi hotel akan dibatalkan.

        **Target:** `is_canceled` (1 = dibatalkan, 0 = tidak dibatalkan).

        **Explainable AI:** SHAP digunakan untuk melihat kontribusi fitur terhadap
        output model. Nilai SHAP tidak membuktikan kausalitas.

        **Batasan:** prediksi merupakan estimasi berdasarkan pola dataset dan fitur
        yang tersedia. Prediksi bukan kepastian perilaku pelanggan.
        """
    )
    st.write("Konfigurasi model FNN:", metadata.get("selected_fnn_config", "-"))
    st.write("Konfigurasi model TabNet:", metadata.get("selected_tabnet_config", "-"))
    st.write("Jumlah fitur input:", len(feature_columns))
    st.write("Threshold:", threshold)
