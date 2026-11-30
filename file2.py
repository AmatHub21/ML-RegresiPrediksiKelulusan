from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ==========================================================
# KONFIGURASI STREAMLIT
# ==========================================================

st.set_page_config(
    page_title="Prediksi Kelulusan Siswa",
    page_icon="🎓",
    layout="wide"
)


# ==========================================================
# KONFIGURASI
# ==========================================================

DATASET = Path(__file__).resolve().parent / "student-por.csv"

BATAS_LULUS = 10

WARNA = {
    "Lulus": "#2E86AB",
    "Tidak Lulus": "#E4572E"
}

ANGGOTA = [
    "Julia Ananda (241011401610)",
    "Kartika Nazwa Sri Utami (241011401595)",
    "Rahmat Santoso (241011403248)"
]


# ==========================================================
# CSS
# ==========================================================

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #161e28;
    border: 1px solid #263241;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #00c896;
}

div[data-testid="stMetricLabel"] {
    color: #d0d7de;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# MEMBACA DATASET
# ==========================================================

if not DATASET.exists():

    st.error(
        f"""
        ❌ Dataset tidak ditemukan.

        Pastikan file **student-por.csv** berada satu folder
        dengan file **main.py**.

        Lokasi yang dicari:

        `{DATASET}`
        """
    )

    st.stop()


@st.cache_data
def muat_data():

    d = pd.read_csv(DATASET, sep=";")

    # 1 = Tidak Lulus
    # 0 = Lulus
    d["gagal"] = (d["G3"] < BATAS_LULUS).astype(int)

    d["status"] = np.where(
        d["gagal"] == 1,
        "Tidak Lulus",
        "Lulus"
    )

    return d


df = muat_data()


# ==========================================================
# INFORMASI DATASET
# ==========================================================

FITUR = [
    c for c in df.columns
    if c not in ("G3", "gagal", "status")
]

KAT = df[FITUR].select_dtypes(
    exclude="number"
).columns.tolist()

NUM = [
    c for c in FITUR
    if c not in KAT
]


# ==========================================================
# PREPROCESSING
# ==========================================================

def buat_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                NUM
            ),

            (
                "cat",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                KAT
            )
        ]
    )


# ==========================================================
# MEMBAGI DATA TRAINING DAN TESTING
# ==========================================================

@st.cache_data
def bagi_data():

    return train_test_split(
        df[FITUR],
        df["gagal"],
        test_size=0.2,
        random_state=42,
        stratify=df["gagal"]
    )


# ==========================================================
# MODEL
# ==========================================================

MODEL = {

    "Logistic Regression": (
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),

        {
            "clf__C": [0.1, 1, 10]
        }
    ),

    "KNN": (
        KNeighborsClassifier(),

        {
            "clf__n_neighbors": [5, 9, 15]
        }
    ),

    "Decision Tree": (
        DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),

        {
            "clf__max_depth": [3, 5, 8]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        ),

        {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [None, 8]
        }
    ),

    "SVM": (
        SVC(
            probability=True,
            class_weight="balanced",
            random_state=42
        ),

        {
            "clf__C": [0.5, 1, 5]
        }
    )
}


# ==========================================================
# TRAINING SEMUA MODEL
# ==========================================================

@st.cache_resource(
    show_spinner="⏳ Melatih dan melakukan tuning 5 model..."
)
def latih_semua():

    X_tr, X_te, y_tr, y_te = bagi_data()

    baris = []

    pipes = {}

    proba = {}

    cms = {}

    prediksi = {}

    for nama, (clf, grid) in MODEL.items():

        pipe = Pipeline([
            (
                "prep",
                buat_preprocessor()
            ),

            (
                "pca",
                PCA(
                    n_components=0.95,
                    random_state=42
                )
            ),

            (
                "clf",
                clf
            )
        ])

        gs = GridSearchCV(
            pipe,
            grid,
            cv=3,
            scoring="f1",
            n_jobs=-1
        )

        gs.fit(X_tr, y_tr)

        best = gs.best_estimator_

        pred = best.predict(X_te)

        p = best.predict_proba(X_te)[:, 1]

        baris.append({
            "Model": nama,

            "Akurasi": accuracy_score(
                y_te,
                pred
            ),

            "Presisi": precision_score(
                y_te,
                pred,
                zero_division=0
            ),

            "Recall": recall_score(
                y_te,
                pred,
                zero_division=0
            ),

            "F1": f1_score(
                y_te,
                pred,
                zero_division=0
            ),

            "ROC-AUC": roc_auc_score(
                y_te,
                p
            ),

            "Parameter terbaik": str(
                gs.best_params_
            )
        })

        pipes[nama] = best

        proba[nama] = p

        cms[nama] = confusion_matrix(
            y_te,
            pred
        )

        prediksi[nama] = pred

    tabel = (
        pd.DataFrame(baris)
        .sort_values(
            "F1",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return {
        "tabel": tabel,
        "pipes": pipes,
        "proba": proba,
        "cm": cms,
        "prediksi": prediksi,
        "terbaik": tabel.loc[0, "Model"]
    }


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

@st.cache_data
def pentingnya_fitur(nama):

    X_tr, X_te, y_tr, y_te = bagi_data()

    model = latih_semua()["pipes"][nama]

    r = permutation_importance(
        model,
        X_te,
        y_te,
        n_repeats=5,
        random_state=42,
        scoring="f1",
        n_jobs=-1
    )

    hasil = pd.DataFrame({
        "Fitur": X_te.columns,
        "Importance": r.importances_mean
    })

    hasil = hasil.sort_values(
        "Importance",
        ascending=False
    )

    return hasil


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🎓 Prediksi Kelulusan")

st.sidebar.markdown("---")

halaman = st.sidebar.radio(
    "Menu",
    [
        "Dashboard",
        "Data Siswa",
        "Evaluasi Model",
        "Confusion Matrix",
        "ROC Curve",
        "Prediksi Siswa",
        "Feature Importance"
    ]
)

st.sidebar.markdown("---")

st.sidebar.write("**Anggota Kelompok:**")

for anggota in ANGGOTA:
    st.sidebar.write(f"• {anggota}")


# ==========================================================
# DASHBOARD
# ==========================================================

if halaman == "Dashboard":

    st.title("🎓 Prediksi Kelulusan Siswa")

    st.markdown(
        """
        Aplikasi ini digunakan untuk melakukan **prediksi kelulusan
        siswa** berdasarkan data akademik dan karakteristik siswa
        menggunakan beberapa algoritma Machine Learning.
        """
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Jumlah Siswa",
            len(df)
        )

    with col2:
        st.metric(
            "Jumlah Fitur",
            len(FITUR)
        )

    with col3:
        lulus = (df["status"] == "Lulus").sum()

        st.metric(
            "Lulus",
            lulus
        )

    with col4:
        tidak_lulus = (
            df["status"] == "Tidak Lulus"
        ).sum()

        st.metric(
            "Tidak Lulus",
            tidak_lulus
        )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Distribusi Kelulusan")

        jumlah = (
            df["status"]
            .value_counts()
            .reset_index()
        )

        jumlah.columns = [
            "Status",
            "Jumlah"
        ]

        fig = px.pie(
            jumlah,
            names="Status",
            values="Jumlah",
            color="Status",
            color_discrete_map=WARNA,
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Distribusi Nilai G3")

        fig = px.histogram(
            df,
            x="G3",
            nbins=20,
            title="Distribusi Nilai Akhir"
        )

        fig.add_vline(
            x=BATAS_LULUS,
            line_dash="dash",
            annotation_text="Batas Lulus"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "📌 Nilai G3 digunakan untuk menentukan status kelulusan, "
        "tetapi tidak digunakan sebagai fitur model agar tidak terjadi data leakage."
    )


# ==========================================================
# DATA SISWA
# ==========================================================

elif halaman == "Data Siswa":

    st.title("📊 Data Siswa")

    st.write(
        f"Total data: **{len(df)} siswa**"
    )

    st.dataframe(
        df,
        use_container_width=True,
        height=500
    )

    st.markdown("---")

    st.subheader("Statistik Data Numerik")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


# ==========================================================
# EVALUASI MODEL
# ==========================================================

elif halaman == "Evaluasi Model":

    st.title("🤖 Evaluasi Model Machine Learning")

    hasil = latih_semua()

    tabel = hasil["tabel"]

    st.success(
        f"🏆 Model terbaik berdasarkan F1-Score: "
        f"**{hasil['terbaik']}**"
    )

    st.markdown("---")

    st.dataframe(
        tabel,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Perbandingan Performa Model")

    metrik = st.selectbox(
        "Pilih metrik",
        [
            "Akurasi",
            "Presisi",
            "Recall",
            "F1",
            "ROC-AUC"
        ]
    )

    fig = px.bar(
        tabel,
        x="Model",
        y=metrik,
        text_auto=".3f",
        title=f"Perbandingan {metrik}"
    )

    fig.update_yaxes(
        range=[0, 1]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Parameter Terbaik")

    for _, row in tabel.iterrows():

        st.write(
            f"**{row['Model']}**"
        )

        st.code(
            row["Parameter terbaik"]
        )


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

elif halaman == "Confusion Matrix":

    st.title("🔲 Confusion Matrix")

    hasil = latih_semua()

    model_pilih = st.selectbox(
        "Pilih model",
        list(MODEL.keys())
    )

    cm = hasil["cm"][model_pilih]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[
                "Prediksi Lulus",
                "Prediksi Tidak Lulus"
            ],
            y=[
                "Aktual Lulus",
                "Aktual Tidak Lulus"
            ],
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues"
        )
    )

    fig.update_layout(
        title=f"Confusion Matrix - {model_pilih}",
        xaxis_title="Prediksi",
        yaxis_title="Aktual"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    tn, fp, fn, tp = cm.ravel()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "True Negative",
            tn
        )

    with col2:
        st.metric(
            "False Positive",
            fp
        )

    with col3:
        st.metric(
            "False Negative",
            fn
        )

    with col4:
        st.metric(
            "True Positive",
            tp
        )


# ==========================================================
# ROC CURVE
# ==========================================================

elif halaman == "ROC Curve":

    st.title("📈 ROC Curve")

    hasil = latih_semua()

    _, X_te, _, y_te = bagi_data()

    fig = go.Figure()

    for nama in MODEL.keys():

        p = hasil["proba"][nama]

        fpr, tpr, _ = roc_curve(
            y_te,
            p
        )

        auc = roc_auc_score(
            y_te,
            p
        )

        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{nama} (AUC={auc:.3f})"
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(
                dash="dash"
            ),
            name="Random Classifier"
        )
    )

    fig.update_layout(
        title="ROC Curve Semua Model",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(
            range=[0, 1]
        ),
        yaxis=dict(
            range=[0, 1]
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================================
# PREDIKSI SISWA
# ==========================================================

elif halaman == "Prediksi Siswa":

    st.title("🔮 Prediksi Kelulusan Siswa")

    hasil = latih_semua()

    st.info(
        "Masukkan data siswa pada form berikut untuk mendapatkan prediksi."
    )

    model_pilih = st.selectbox(
        "Pilih Model",
        list(MODEL.keys())
    )

    input_data = {}

    st.subheader("Data Siswa")

    col1, col2 = st.columns(2)

    for i, fitur in enumerate(FITUR):

        with col1 if i % 2 == 0 else col2:

            if fitur in KAT:

                pilihan = sorted(
                    df[fitur]
                    .dropna()
                    .unique()
                    .tolist()
                )

                input_data[fitur] = st.selectbox(
                    fitur,
                    pilihan
                )

            else:

                nilai_min = float(
                    df[fitur].min()
                )

                nilai_max = float(
                    df[fitur].max()
                )

                nilai_default = float(
                    df[fitur].median()
                )

                input_data[fitur] = st.number_input(
                    fitur,
                    min_value=nilai_min,
                    max_value=nilai_max,
                    value=nilai_default
                )

    if st.button(
        "🚀 Prediksi Kelulusan",
        use_container_width=True
    ):

        data_input = pd.DataFrame(
            [input_data]
        )

        model = hasil["pipes"][model_pilih]

        pred = model.predict(
            data_input
        )[0]

        probabilitas = model.predict_proba(
            data_input
        )[0][1]

        st.markdown("---")

        if pred == 0:

            st.success(
                "🎓 **Prediksi: LULUS**"
            )

            st.write(
                f"Probabilitas tidak lulus: "
                f"**{probabilitas * 100:.2f}%**"
            )

            st.write(
                f"Probabilitas lulus: "
                f"**{(1 - probabilitas) * 100:.2f}%**"
            )

        else:

            st.error(
                "⚠️ **Prediksi: TIDAK LULUS**"
            )

            st.write(
                f"Probabilitas tidak lulus: "
                f"**{probabilitas * 100:.2f}%**"
            )

            st.write(
                f"Probabilitas lulus: "
                f"**{(1 - probabilitas) * 100:.2f}%**"
            )


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

elif halaman == "Feature Importance":

    st.title("🔍 Feature Importance")

    st.write(
        """
        Feature Importance menunjukkan fitur yang paling berpengaruh
        terhadap hasil prediksi model.
        """
    )

    model_pilih = st.selectbox(
        "Pilih Model",
        list(MODEL.keys())
    )

    jumlah_fitur = st.slider(
        "Jumlah fitur yang ditampilkan",
        min_value=5,
        max_value=min(30, len(FITUR)),
        value=min(10, len(FITUR))
    )

    with st.spinner(
        "Menghitung feature importance..."
    ):

        importance = pentingnya_fitur(
            model_pilih
        )

    tampil = importance.head(
        jumlah_fitur
    ).sort_values(
        "Importance"
    )

    fig = px.bar(
        tampil,
        x="Importance",
        y="Fitur",
        orientation="h",
        title=f"Feature Importance - {model_pilih}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Tabel Feature Importance")

    st.dataframe(
        importance,
        use_container_width=True
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.caption(
    "🎓 Sistem Prediksi Kelulusan Siswa | Machine Learning"
)