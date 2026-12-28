
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import sklearn
import tensorflow as tf

from pytorch_tabnet.tab_model import TabNetClassifier


# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================

st.set_page_config(
    page_title="Hotel Booking Cancellation | ML Dashboard",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_DIR = Path(os.getenv("MODEL_DIR", "artifacts/models"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "artifacts/results"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", "artifacts/cache"))

DARK_RED = "#7A1426"
RED = "#A3263D"
LIGHT_RED = "#F7E9EC"

THRESHOLD_DEFAULT = 0.5


# =========================================================
# 2. CSS
# =========================================================

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: #FAFAFA;
    }}

    [data-testid="stSidebar"] {{
        background-color: {DARK_RED};
    }}

    [data-testid="stSidebar"] * {{
        color: white !important;
    }}

    [data-testid="stSidebar"] .stRadio label {{
        color: white !important;
    }}

    .main-header {{
        background: linear-gradient(90deg, {DARK_RED}, {RED});
        padding: 24px 28px;
        border-radius: 12px;
        color: white;
        margin-bottom: 24px;
    }}

    .main-header h1 {{
        color: white;
        margin: 0;
        font-size: 28px;
    }}

    .main-header p {{
        color: #F8EDEF;
        margin: 8px 0 0 0;
    }}

    .section-header {{
        color: {DARK_RED};
        font-weight: 700;
    }}

    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button {{
        background-color: {DARK_RED};
        border-color: {DARK_RED};
        color: white;
    }}

    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button:hover {{
        background-color: {RED};
        border-color: {RED};
        color: white;
    }}

    [data-testid="stMetric"] {{
        background-color: white;
        border: 1px solid #EEEEEE;
        padding: 15px;
        border-radius: 10px;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 3. HEADER
# =========================================================

st.sidebar.markdown(
    f"""
    <div style="
        background-color:{DARK_RED};
        padding:15px 8px;
        border-radius:10px;
        text-align:center;
    ">
        <h2 style="color:white;margin:0;">HOTEL CANCELLATION</h2>
        <p style="color:#F8EDEF;font-size:12px;margin-top:8px;">
            Machine Learning<br>
            FNN • TabNet • Explainable AI
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 4. FUNGSI PEMUATAN ARTEFAK
# =========================================================

@st.cache_resource(show_spinner="Memuat model dan preprocessing...")
def load_artifacts(model_dir_text, results_dir_text, cache_dir_text):

    model_dir = Path(model_dir_text)
    results_dir = Path(results_dir_text)
    cache_dir = Path(cache_dir_text)

    required_files = [
        model_dir / "fnn_model.keras",
        model_dir / "tabnet_model.zip",
        model_dir / "fnn_preprocessor.pkl",
        model_dir / "tabnet_preprocessor.pkl",
        model_dir / "feature_metadata.json"
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Artefak berikut tidak ditemukan:\n"
            + "\n".join(missing)
        )

    # Load metadata terlebih dahulu.
    with open(
        model_dir / "feature_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    # Load model.
    fnn = tf.keras.models.load_model(
        model_dir / "fnn_model.keras"
    )

    tabnet = TabNetClassifier()
    tabnet.load_model(
        str(model_dir / "tabnet_model.zip")
    )

    # Load preprocessing.
    try:
        fnn_prep = joblib.load(
            model_dir / "fnn_preprocessor.pkl"
        )

        tabnet_prep = joblib.load(
            model_dir / "tabnet_preprocessor.pkl"
        )

    except Exception as exc:
        raise RuntimeError(
            "Gagal memuat preprocessing.\n\n"
            "Periksa kesamaan versi scikit-learn, NumPy, "
            "dan joblib antara Google Colab dan Streamlit.\n\n"
            f"Versi scikit-learn saat deployment: {sklearn.__version__}\n"
            f"Versi NumPy saat deployment: {np.__version__}\n"
            f"Versi joblib saat deployment: {joblib.__version__}\n\n"
            f"Detail error: {exc}"
        ) from exc

    # Metrik.
    metrics_path = (
        results_dir
        / "metrics"
        / "final_test_model_comparison.csv"
    )

    metrics = None

    if metrics_path.exists():
        metrics = pd.read_csv(
            metrics_path,
            index_col=0
        )

        metrics.index = metrics.index.astype(str)

    # Background SHAP.
    background_path = (
        cache_dir / "shap_background_raw.csv"
    )

    background = None

    if background_path.exists():
        background = pd.read_csv(background_path)

    # Grafik hasil eksperimen.
    figure_paths = {
        "ROC Curve":
            results_dir / "figures" / "roc_curve_comparison.png",

        "Confusion Matrix":
            results_dir / "figures" / "confusion_matrices_test.png",

        "FNN SHAP Summary":
            results_dir / "figures" / "shap_fnn_summary.png",

        "TabNet SHAP Summary":
            results_dir / "figures" / "shap_tabnet_summary.png",

        "TabNet Feature Importance":
            results_dir / "figures" / "tabnet_feature_importance.png",

        "FNN SHAP Waterfall":
            results_dir / "figures" / "shap_fnn_waterfall.png",

        "TabNet SHAP Waterfall":
            results_dir / "figures" / "shap_tabnet_waterfall.png"
    }

    return (
        fnn,
        tabnet,
        fnn_prep,
        tabnet_prep,
        metadata,
        metrics,
        background,
        figure_paths
    )


# =========================================================
# 5. LOAD MODEL
# =========================================================

try:

    (
        fnn_model,
        tabnet_model,
        fnn_preprocessor,
        tabnet_preprocessor,
        metadata,
        metrics_df,
        shap_background,
        figure_paths
    ) = load_artifacts(
        str(MODEL_DIR),
        str(RESULTS_DIR),
        str(CACHE_DIR)
    )

    artifacts_ok = True

except Exception as exc:

    artifacts_ok = False

    st.error("Model belum berhasil dimuat.")
    st.exception(exc)

    st.info(
        "Pastikan seluruh artefak berasal dari eksperimen "
        "deduplicated_v1 dan struktur folder sudah benar."
    )


# =========================================================
# 6. NAVIGASI
# =========================================================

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
st.sidebar.caption("Threshold klasifikasi: 0,50")


if not artifacts_ok:
    st.stop()


# =========================================================
# 7. VALIDASI METADATA
# =========================================================

required_metadata = [
    "raw_feature_columns",
    "numeric_columns",
    "categorical_columns",
    "tabnet_cat_idxs"
]

missing_metadata = [
    key for key in required_metadata
    if key not in metadata
]

if missing_metadata:
    st.error(
        "Metadata tidak lengkap: "
        + ", ".join(missing_metadata)
    )
    st.stop()


feature_columns = metadata["raw_feature_columns"]
numeric_columns = metadata["numeric_columns"]
categorical_columns = metadata["categorical_columns"]

tabnet_cat_idxs = metadata["tabnet_cat_idxs"]

threshold = float(
    metadata.get("threshold", THRESHOLD_DEFAULT)
)


# =========================================================
# 8. STATISTIK PREPROCESSOR
# =========================================================

try:

    num_pipeline_fnn = (
        fnn_preprocessor
        .named_transformers_["num"]
    )

    num_medians = dict(
        zip(
            numeric_columns,
            num_pipeline_fnn
            .named_steps["imputer"]
            .statistics_
        )
    )

    cat_pipeline_fnn = (
        fnn_preprocessor
        .named_transformers_["cat"]
    )

    cat_modes = dict(
        zip(
            categorical_columns,
            cat_pipeline_fnn
            .named_steps["imputer"]
            .statistics_
        )
    )

    onehot = cat_pipeline_fnn.named_steps["onehot"]

    cat_choices = {
        col: list(values)
        for col, values in zip(
            categorical_columns,
            onehot.categories_
        )
    }

except Exception as exc:

    st.error(
        "Gagal membaca konfigurasi preprocessor FNN."
    )

    st.exception(exc)
    st.stop()


# =========================================================
# 9. PREPROCESSING INPUT
# =========================================================

def prepare_raw_frame(frame):

    frame = frame.copy()

    for col in feature_columns:

        if col not in frame.columns:

            if col in numeric_columns:
                frame[col] = num_medians[col]

            else:
                frame[col] = cat_modes[col]

    frame = frame[feature_columns].copy()

    for col in numeric_columns:

        frame[col] = pd.to_numeric(
            frame[col],
            errors="coerce"
        )

    for col in categorical_columns:

        frame[col] = frame[col].where(
            frame[col].notna(),
            cat_modes[col]
        )

    return frame


def transform_fnn(frame):

    prepared = prepare_raw_frame(frame)

    transformed = fnn_preprocessor.transform(
        prepared
    )

    return np.asarray(
        transformed,
        dtype=np.float32
    )


def transform_tabnet(frame):

    prepared = prepare_raw_frame(frame)

    transformed = tabnet_preprocessor.transform(
        prepared
    )

    transformed = np.asarray(
        transformed,
        dtype=np.float32
    )

    # Sesuai Cell 29 notebook:
    # kategori ordinal ditambah 1 untuk TabNet.
    if len(tabnet_cat_idxs) > 0:

        transformed[:, tabnet_cat_idxs] += 1

    transformed = np.nan_to_num(
        transformed,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return transformed.astype(np.float32)


# =========================================================
# 10. PREDIKSI
# =========================================================

def predict_probabilities(frame):

    x_fnn = transform_fnn(frame)
    x_tabnet = transform_tabnet(frame)

    p_fnn = fnn_model.predict(
        x_fnn,
        verbose=0
    ).reshape(-1)

    p_tabnet = tabnet_model.predict_proba(
        x_tabnet
    )[:, 1]

    return p_fnn, p_tabnet


def risk_label(prob):

    if prob >= 0.70:
        return "Risiko tinggi"

    elif prob >= threshold:
        return "Risiko sedang"

    return "Risiko rendah"


def show_probability(prob):

    st.metric(
        "Probabilitas pembatalan",
        f"{prob:.2%}",
        risk_label(prob),
        delta_color="off"
    )

    st.progress(
        float(np.clip(prob, 0, 1))
    )


def prediction_label(prob):

    return (
        "Dibatalkan"
        if prob >= threshold
        else "Tidak dibatalkan"
    )


# =========================================================
# 11. FORM INPUT RESERVASI
# =========================================================

INTEGER_COLUMNS = {
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "arrival_month_num",
    "arrival_weekday",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "lead_time"
}


def build_input_form():

    values = {}

    with st.form("single_booking_form"):

        st.markdown("### Informasi Reservasi")

        left, right = st.columns(2)

        for i, col in enumerate(feature_columns):

            target_col = left if i % 2 == 0 else right

            with target_col:

                if col in numeric_columns:

                    raw_default = num_medians.get(col, 0)

                    default = (
                        0.0
                        if pd.isna(raw_default)
                        else float(raw_default)
                    )

                    if col in INTEGER_COLUMNS:

                        values[col] = st.number_input(
                            col.replace("_", " ").title(),
                            min_value=0,
                            value=max(
                                0,
                                int(round(default))
                            ),
                            step=1,
                            key=f"input_{col}"
                        )

                    else:

                        values[col] = st.number_input(
                            col.replace("_", " ").title(),
                            value=default,
                            key=f"input_{col}"
                        )

                else:

                    options = cat_choices.get(col, [])

                    if not options:
                        options = [cat_modes[col]]

                    mode = cat_modes.get(
                        col,
                        options[0]
                    )

                    idx = (
                        options.index(mode)
                        if mode in options
                        else 0
                    )

                    values[col] = st.selectbox(
                        col.replace("_", " ").title(),
                        options=options,
                        index=idx,
                        key=f"input_{col}"
                    )

        submitted = st.form_submit_button(
            "Jalankan Prediksi",
            type="primary",
            use_container_width=True
        )

    input_df = pd.DataFrame(
        [values],
        columns=feature_columns
    )

    return submitted, input_df


# =========================================================
# 12. HEADER UTAMA
# =========================================================

def page_header(title, subtitle):

    st.markdown(
        f"""
        <div class="main-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 13. DASHBOARD
# =========================================================

if page == "Dashboard":

    page_header(
        "Dashboard Prediksi Pembatalan Reservasi Hotel",
        "Analisis performa Feedforward Neural Network dan TabNet "
        "menggunakan Explainable AI."
    )

    if metrics_df is not None and not metrics_df.empty:

        metrics_df.index = metrics_df.index.astype(str)

        fnn_matches = metrics_df[
            metrics_df.index.str.contains(
                "FNN",
                case=False,
                na=False
            )
        ]

        tabnet_matches = metrics_df[
            metrics_df.index.str.contains(
                "TabNet",
                case=False,
                na=False
            )
        ]

        if not fnn_matches.empty and not tabnet_matches.empty:

            fnn_row = fnn_matches.iloc[0]
            tabnet_row = tabnet_matches.iloc[0]

            fnn_auc = fnn_row.get("ROC-AUC", np.nan)
            tabnet_auc = tabnet_row.get("ROC-AUC", np.nan)

            fnn_f1 = fnn_row.get("F1-Score", np.nan)
            tabnet_f1 = tabnet_row.get("F1-Score", np.nan)

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "FNN • ROC-AUC",
                f"{fnn_auc:.4f}"
                if pd.notna(fnn_auc)
                else "-"
            )

            c2.metric(
                "TabNet • ROC-AUC",
                f"{tabnet_auc:.4f}"
                if pd.notna(tabnet_auc)
                else "-"
            )

            if pd.notna(fnn_f1) and pd.notna(tabnet_f1):

                best_model = (
                    "FNN"
                    if fnn_f1 >= tabnet_f1
                    else "TabNet"
                )

            else:
                best_model = "Tidak tersedia"

            c3.metric(
                "F1-score lebih tinggi",
                best_model
            )

        st.markdown("### Ringkasan Performa Model")

        st.dataframe(
            metrics_df,
            use_container_width=True
        )

    else:

        st.warning(
            "File metrik belum tersedia."
        )

    st.markdown("### Visualisasi Evaluasi")

    for title in [
        "ROC Curve",
        "Confusion Matrix"
    ]:

        path = figure_paths[title]

        if path.exists():

            st.markdown(f"**{title}**")

            st.image(
                str(path),
                use_container_width=True
            )

    st.caption(
        "Metrik berasal dari test set eksperimen. "
        "Hasil tersebut tidak menjamin performa pada seluruh hotel "
        "atau periode mendatang."
    )


# =========================================================
# 14. PREDIKSI SATU RESERVASI
# =========================================================

elif page == "Prediksi Reservasi":

    page_header(
        "Prediksi Satu Reservasi",
        "Masukkan informasi reservasi untuk memperoleh "
        "estimasi risiko pembatalan."
    )

    submitted, input_df = build_input_form()

    if submitted:

        try:

            with st.spinner("Menghitung prediksi..."):

                p_fnn, p_tabnet = predict_probabilities(
                    input_df
                )

            st.session_state["last_input"] = input_df.copy()

            st.session_state["last_prediction"] = {
                "FNN": float(p_fnn[0]),
                "TabNet": float(p_tabnet[0])
            }

            st.markdown("### Hasil Prediksi")

            a, b = st.columns(2)

            with a:

                st.subheader(
                    "Feedforward Neural Network"
                )

                show_probability(
                    float(p_fnn[0])
                )

                st.write(
                    "Prediksi:",
                    prediction_label(p_fnn[0])
                )

            with b:

                st.subheader("TabNet")

                show_probability(
                    float(p_tabnet[0])
                )

                st.write(
                    "Prediksi:",
                    prediction_label(p_tabnet[0])
                )

            if (
                prediction_label(p_fnn[0])
                != prediction_label(p_tabnet[0])
            ):

                st.warning(
                    "Kedua model memberikan kelas prediksi berbeda."
                )

            else:

                st.success(
                    "Kedua model menghasilkan kelas prediksi yang sama."
                )

        except Exception as exc:

            st.error("Prediksi gagal dijalankan.")
            st.exception(exc)

    # Hasil prediksi terakhir tetap ditampilkan setelah rerun.
    if "last_prediction" in st.session_state:

        st.markdown("### Ringkasan Prediksi Terakhir")

        last = st.session_state["last_prediction"]

        a, b = st.columns(2)

        with a:
            st.metric(
                "Probabilitas FNN",
                f"{last['FNN']:.2%}"
            )

        with b:
            st.metric(
                "Probabilitas TabNet",
                f"{last['TabNet']:.2%}"
            )


# =========================================================
# 15. PREDIKSI BATCH
# =========================================================

elif page == "Prediksi Batch":

    page_header(
        "Prediksi Batch Reservasi",
        "Unggah file CSV untuk memprediksi beberapa reservasi sekaligus."
    )

    st.info(
        "CSV harus menggunakan nama kolom fitur mentah "
        "yang sama dengan notebook. Kolom target is_canceled "
        "tidak diperlukan."
    )

    template = pd.DataFrame(
        columns=feature_columns
    )

    st.download_button(
        "Unduh Template CSV",
        data=template.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="template_input_reservasi.csv",
        mime="text/csv"
    )

    upload = st.file_uploader(
        "Unggah File CSV",
        type=["csv"]
    )

    if upload is not None:

        try:

            batch = pd.read_csv(upload)

            if len(batch) == 0:

                st.warning(
                    "File CSV tidak memiliki baris data."
                )

            else:

                missing_cols = [
                    col
                    for col in feature_columns
                    if col not in batch.columns
                ]

                if missing_cols:

                    st.error(
                        "Kolom berikut belum tersedia: "
                        + ", ".join(missing_cols)
                    )

                else:

                    st.write(
                        f"Jumlah reservasi: {len(batch):,}"
                    )

                    st.dataframe(
                        batch.head(10),
                        use_container_width=True
                    )

                    if st.button(
                        "Prediksi Seluruh Baris",
                        type="primary"
                    ):

                        with st.spinner(
                            "Menjalankan prediksi batch..."
                        ):

                            prepared = prepare_raw_frame(batch)

                            p_fnn, p_tabnet = predict_probabilities(
                                prepared
                            )

                            output = prepared.copy()

                            output["probabilitas_fnn"] = p_fnn

                            output["prediksi_fnn"] = [
                                prediction_label(p)
                                for p in p_fnn
                            ]

                            output["probabilitas_tabnet"] = p_tabnet

                            output["prediksi_tabnet"] = [
                                prediction_label(p)
                                for p in p_tabnet
                            ]

                            output["kesesuaian_model"] = np.where(
                                output["prediksi_fnn"]
                                == output["prediksi_tabnet"],
                                "Sama",
                                "Berbeda"
                            )

                            st.session_state["batch_output"] = output

                    if "batch_output" in st.session_state:

                        output = st.session_state["batch_output"]

                        st.markdown("### Hasil Prediksi")

                        st.dataframe(
                            output,
                            use_container_width=True
                        )

                        st.download_button(
                            "Unduh Hasil Prediksi CSV",
                            data=output.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name="hasil_prediksi_reservasi.csv",
                            mime="text/csv"
                        )

        except Exception as exc:

            st.error(
                f"Gagal membaca atau memproses CSV: {exc}"
            )


# =========================================================
# 16. PERBANDINGAN MODEL
# =========================================================

elif page == "Perbandingan Model":

    page_header(
        "Perbandingan Model",
        "Evaluasi Feedforward Neural Network dan TabNet "
        "pada test set yang sama."
    )

    if metrics_df is not None and not metrics_df.empty:

        st.markdown("### Tabel Perbandingan")

        st.dataframe(
            metrics_df,
            use_container_width=True
        )

        metric_cols = [
            col
            for col in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score",
                "ROC-AUC",
                "PR-AUC"
            ]
            if col in metrics_df.columns
        ]

        if metric_cols:

            st.markdown("### Grafik Perbandingan Metrik")

            chart_data = metrics_df[metric_cols].T

            st.bar_chart(
                chart_data
            )

        st.caption(
            "Perhatikan precision, recall, F1-score, ROC-AUC, "
            "dan PR-AUC. Accuracy saja tidak cukup untuk "
            "menilai model klasifikasi."
        )

    else:

        st.warning(
            "File metrik perbandingan tidak ditemukan."
        )


# =========================================================
# 17. EXPLAINABLE AI
# =========================================================

elif page == "Explainable AI (SHAP)":

    page_header(
        "Explainable AI — SHAP",
        "Interpretasi faktor yang berkontribusi terhadap "
        "prediksi pembatalan reservasi."
    )

    st.warning(
        "SHAP menjelaskan perilaku model, "
        "bukan membuktikan hubungan sebab-akibat."
    )

    available_figures = [
        "FNN SHAP Summary",
        "TabNet SHAP Summary",
        "FNN SHAP Waterfall",
        "TabNet SHAP Waterfall",
        "TabNet Feature Importance"
    ]

    for title in available_figures:

        path = figure_paths[title]

        if path.exists():

            st.markdown(f"### {title}")

            st.image(
                str(path),
                use_container_width=True
            )

    st.markdown("### Penjelasan Lokal")

    st.info(
        "Penjelasan SHAP lokal belum diaktifkan. "
        "Notebook saat ini belum menyimpan shap_cat_encoder.pkl "
        "yang dibutuhkan oleh implementasi SHAP lokal sebelumnya. "
        "Visualisasi SHAP global dari hasil eksperimen tetap tersedia."
    )

    if shap_background is None:

        st.warning(
            "File shap_background_raw.csv tidak ditemukan."
        )


# =========================================================
# 18. TENTANG PROYEK
# =========================================================

elif page == "Tentang Proyek":

    page_header(
        "Tentang Proyek",
        "Klasifikasi Pembatalan Reservasi Hotel"
    )

    st.markdown(
        """
        ### Tujuan Penelitian

        Membandingkan performa dua model deep learning tabular,
        yaitu Feedforward Neural Network (FNN) dan TabNet,
        untuk mengklasifikasikan pembatalan reservasi hotel.

        ### Dataset

        Hotel Booking Demand Dataset.

        ### Target Klasifikasi

        - `is_canceled = 1`: Reservasi dibatalkan.
        - `is_canceled = 0`: Reservasi tidak dibatalkan.

        ### Model

        1. Feedforward Neural Network.
        2. TabNet.

        ### Explainable AI

        SHAP digunakan untuk menganalisis kontribusi fitur
        terhadap hasil prediksi model.

        ### Batasan

        Prediksi merupakan estimasi berdasarkan pola dalam dataset.
        Hasil prediksi bukan kepastian perilaku pelanggan hotel.
        Nilai SHAP tidak menunjukkan hubungan sebab-akibat.
        """
    )

    st.markdown("### Konfigurasi Model")

    st.write(
        "Konfigurasi FNN:",
        metadata.get("selected_fnn_config", "-")
    )

    st.write(
        "Konfigurasi TabNet:",
        metadata.get("selected_tabnet_config", "-")
    )

    st.write(
        "Jumlah fitur input:",
        len(feature_columns)
    )

    st.write(
        "Threshold:",
        threshold
    )

    st.write(
        "Scikit-learn deployment:",
        sklearn.__version__
    )

    st.write(
        "NumPy deployment:",
        np.__version__
    )


# =========================================================
# 19. FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Hotel Booking Cancellation Classification | "
    "Feedforward Neural Network • TabNet • Explainable AI"
)
