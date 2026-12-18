import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Titanic: ML from Disaster - UAS ML",
    page_icon="🚢",
    layout="wide",
)

TITANIC_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)


# ==========================================
# FUNGSI LOAD & PERSIAPAN DATA
# ==========================================
@st.cache_data(show_spinner=False)
def generate_fallback_titanic(n_samples: int = 891, seed: int = 42) -> pd.DataFrame:
    """Data sintetis cadangan berformat Titanic Kaggle jika sumber online gagal diakses."""
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], size=n_samples, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], size=n_samples, p=[0.65, 0.35])
    age = np.clip(np.round(rng.normal(29.7, 13.5, size=n_samples), 1), 0.5, 80.0)
    sibsp = rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.68, 0.23, 0.04, 0.03, 0.02])
    parch = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.76, 0.13, 0.09, 0.02])
    embarked = rng.choice(["S", "C", "Q"], size=n_samples, p=[0.72, 0.19, 0.09])

    fare_base = np.where(
        pclass == 1,
        rng.normal(84, 30, n_samples),
        np.where(pclass == 2, rng.normal(21, 7, n_samples), rng.normal(13, 6, n_samples)),
    )
    fare = np.clip(np.round(fare_base, 2), 4.0, 260.0)

    titles = np.where(
        sex == "female",
        np.where(age < 25, "Miss", "Mrs"),
        np.where(age < 14, "Master", "Mr"),
    )
    names = [f"Passenger{i+1}, {t}. Sample" for i, t in enumerate(titles)]

    logit = (
        -0.5
        + 2.2 * (sex == "female")
        + 1.0 * (pclass == 1)
        + 0.3 * (pclass == 2)
        - 0.8 * (pclass == 3)
        - 0.025 * age
        + 0.5 * (age < 12)
        + 0.35 * (embarked == "C")
        - 0.22 * np.maximum(sibsp + parch - 2, 0)
    )
    prob = 1 / (1 + np.exp(-logit))
    survived = (rng.uniform(0, 1, n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, n_samples + 1),
            "Survived": survived,
            "Pclass": pclass,
            "Name": names,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Ticket": [f"T-{10000+i}" for i in range(n_samples)],
            "Fare": fare,
            "Cabin": np.nan,
            "Embarked": embarked,
        }
    )
    return df


@st.cache_data(show_spinner=False)
def load_default_data() -> tuple[pd.DataFrame, str]:
    local_candidates = ["train.csv", "titanic.csv", "data/train.csv", "data/titanic.csv"]
    for path in local_candidates:
        if os.path.exists(path):
            return pd.read_csv(path), f"File lokal ({path})"
    try:
        df = pd.read_csv(TITANIC_URL)
        return df, "Dataset Titanic (datasciencedojo GitHub)"
    except Exception:
        return generate_fallback_titanic(), "Data sintetis Titanic (fallback offline)"


def preprocess_titanic(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mengembalikan (df_eda, df_model) dengan fitur tambahan FamilySize, IsAlone, dan Title."""
    df = df_raw.copy()

    # Ekstrak Title dari Name bila ada
    if "Name" in df.columns:
        title = df["Name"].astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        common_titles = {"Mr", "Miss", "Mrs", "Master"}
        title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
        df["Title"] = title.where(title.isin(common_titles), "Other")

    # Imputasi missing values
    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
        df["Age"] = df["Age"].fillna(df["Age"].median())
    if "Fare" in df.columns:
        df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    if "Embarked" in df.columns:
        mode_val = df["Embarked"].dropna().mode()
        df["Embarked"] = df["Embarked"].fillna(mode_val.iloc[0] if len(mode_val) else "S")

    # Feature engineering
    if "SibSp" in df.columns and "Parch" in df.columns:
        df["FamilySize"] = df["SibSp"].fillna(0).astype(int) + df["Parch"].fillna(0).astype(int) + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    df_eda = df.copy()
    drop_cols = [c for c in ["PassengerId", "Name", "Ticket", "Cabin"] if c in df.columns]
    df_model = df.drop(columns=drop_cols)
    return df_eda, df_model


# ==========================================
# FUNGSI TRAINING & EVALUASI
# ==========================================
def build_models(seed: int = 42) -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=seed, n_jobs=-1
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
        )
    return models


@st.cache_resource(show_spinner=True)
def train_and_evaluate(
    df_model: pd.DataFrame, target_col: str, test_size: float, random_state: int = 42
):
    X = df_model.drop(columns=[target_col])
    y = df_model[target_col].astype(int)

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    feature_names = []
    if num_cols:
        feature_names.extend(num_cols)
    if cat_cols:
        ohe = preprocessor.named_transformers_["cat"]
        feature_names.extend(ohe.get_feature_names_out(cat_cols).tolist())

    models = build_models(seed=random_state)
    results = {}
    metrics_rows = []

    for name, model in models.items():
        model.fit(X_train_proc, y_train)
        y_pred = model.predict(X_test_proc)
        y_prob = model.predict_proba(X_test_proc)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(auc, 4),
            }
        )

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "cm": confusion_matrix(y_test, y_pred),
            "report": classification_report(
                y_test, y_pred, target_names=["Tidak Selamat", "Selamat"], output_dict=True
            ),
            "fpr_tpr": roc_curve(y_test, y_prob),
            "auc": auc,
        }

    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values("ROC-AUC", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "X_raw": X,
        "y_test": y_test,
        "results": results,
        "metrics_df": metrics_df,
    }


# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.title("⚙️ Pengaturan Proyek")
    st.markdown(
        """
        **UAS Machine Learning**
        - **Kelompok:** Kelompok Adi
        - **Nama:** Adi Purnomo
        - **NIM:** 221011450380
        - **Kelas:** 05TPLK004
        """
    )
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Dataset CSV Titanic (opsional)",
        type=["csv"],
        help="Kosongkan untuk memakai dataset Titanic bawaan.",
    )

    test_size = st.slider("Rasio Data Uji (Test Size)", 0.15, 0.35, 0.20, 0.05)

    st.divider()
    page = st.radio(
        "Navigasi Halaman",
        [
            "1. Ringkasan & Dataset",
            "2. EDA Standar",
            "3. Pemodelan & Metrik",
            "4. Prediksi Penumpang Baru",
        ],
    )


# ==========================================
# MUAT DATA
# ==========================================
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    data_source = f"Upload pengguna ({uploaded_file.name})"
else:
    df_raw, data_source = load_default_data()

df_eda, df_model = preprocess_titanic(df_raw)
target_col = "Survived" if "Survived" in df_model.columns else df_model.columns[0]

# ==========================================
# HEADER UTAMA
# ==========================================
st.title("🚢 Titanic: Machine Learning from Disaster")
st.caption(
    f"Sumber data: **{data_source}** | Total penumpang: **{len(df_eda):,}** | "
    f"Jumlah fitur model: **{df_model.shape[1] - 1}**"
)

# ==========================================
# HALAMAN 1: RINGKASAN & DATASET
# ==========================================
if page == "1. Ringkasan & Dataset":
    st.subheader("Gambaran Umum Proyek")
    st.write(
        "Aplikasi web Streamlit ini menampilkan alur lengkap proyek klasifikasi keselamatan "
        "penumpang Titanic: mulai dari eksplorasi data (EDA standar), pembersihan & rekayasa "
        "fitur (`Title`, `FamilySize`, `IsAlone`), pelatihan beberapa model Machine Learning, "
        "evaluasi metrik performa, hingga simulasi prediksi penumpang baru."
    )

    c1, c2, c3, c4 = st.columns(4)
    survival_rate = df_eda[target_col].mean() * 100
    c1.metric("Total Penumpang", f"{len(df_eda):,}")
    c2.metric("Jumlah Kolom Awal", f"{df_raw.shape[1]}")
    c3.metric("Missing Value Awal", f"{int(df_raw.isna().sum().sum())}")
    c4.metric("Rasio Selamat", f"{survival_rate:.1f}%")

    st.markdown("### Pratinjau Dataset")
    st.dataframe(df_raw.head(15), use_container_width=True)

    with st.expander("Statistik Deskriptif (Fitur Numerik)"):
        st.dataframe(df_eda.describe().T.round(2), use_container_width=True)

    with st.expander("Informasi Tipe Data & Missing Value Awal"):
        info_df = pd.DataFrame(
            {
                "Tipe Data": df_raw.dtypes.astype(str),
                "Missing Awal": df_raw.isna().sum(),
                "Jumlah Nilai Unik": df_raw.nunique(),
            }
        )
        st.dataframe(info_df, use_container_width=True)

# ==========================================
# HALAMAN 2: EDA STANDAR
# ==========================================
elif page == "2. EDA Standar":
    st.subheader("Exploratory Data Analysis (EDA) Standar")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Distribusi Target (Survived)")
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        counts = df_eda[target_col].value_counts().sort_index()
        labels = ["Tidak Selamat (0)", "Selamat (1)"][: len(counts)]
        colors = ["#EF4444", "#2563EB"]
        bars = ax.bar(labels, counts.values, color=colors[: len(counts)])
        for bar in bars:
            h = bar.get_height()
            pct = h / len(df_eda) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + len(df_eda) * 0.015,
                f"{int(h):,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylabel("Jumlah Penumpang")
        ax.set_title("Perbandingan Selamat vs Tidak Selamat")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("#### Rasio Selamat per Fitur Kategorikal")
        cat_options = [c for c in ["Sex", "Pclass", "Embarked", "Title", "IsAlone"] if c in df_eda.columns]
        if cat_options:
            chosen_cat = st.selectbox("Pilih fitur kategorikal", cat_options, index=0)
            rate_df = (
                df_eda.groupby(chosen_cat)[target_col]
                .mean()
                .mul(100)
                .reset_index()
                .rename(columns={target_col: "SurvivalRate"})
            )
            fig, ax = plt.subplots(figsize=(5.5, 3.8))
            bars = ax.bar(rate_df[chosen_cat].astype(str), rate_df["SurvivalRate"], color="#2563EB")
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.5,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            ax.set_ylim(0, 105)
            ax.set_ylabel("Rasio Selamat (%)")
            ax.set_title(f"Persentase Selamat berdasarkan {chosen_cat}")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("#### Distribusi Fitur Numerik terhadap Status Keselamatan")
    num_choices = [c for c in ["Age", "Fare", "FamilySize", "SibSp", "Parch"] if c in df_eda.columns]
    if num_choices:
        chosen_num = st.selectbox("Pilih fitur numerik", num_choices, index=0)
        plot_df = df_eda[[chosen_num, target_col]].copy()
        plot_df["Status"] = plot_df[target_col].map({0: "Tidak Selamat", 1: "Selamat"})
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(
            data=plot_df,
            x=chosen_num,
            hue="Status",
            kde=True,
            element="step",
            palette={"Tidak Selamat": "#EF4444", "Selamat": "#2563EB"},
            ax=ax,
        )
        ax.set_title(f"Sebaran {chosen_num} berdasarkan Status Keselamatan")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    corr_cols = [c for c in ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"] if c in df_eda.columns]
    if len(corr_cols) >= 2:
        st.markdown("#### Heatmap Korelasi Fitur Numerik")
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.heatmap(df_eda[corr_cols].corr(), annot=True, fmt=".2f", cmap="Blues", ax=ax)
        ax.set_title("Korelasi Pearson antar Fitur Numerik")
        st.pyplot(fig)
        plt.close(fig)

# ==========================================
# HALAMAN 3: PEMODELAN & METRIK
# ==========================================
elif page == "3. Pemodelan & Metrik":
    st.subheader("Training Model & Evaluasi Metrik")

    bundle = train_and_evaluate(df_model, target_col, test_size)

    st.markdown("#### Perbandingan Metrik Semua Model")
    metrics_df = bundle["metrics_df"]
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    best_model_name = metrics_df.iloc[0]["Model"]
    st.success(
        f"Model dengan **ROC-AUC tertinggi**: **{best_model_name}** "
        f"(Accuracy: `{metrics_df.iloc[0]['Accuracy']}`, "
        f"F1-Score: `{metrics_df.iloc[0]['F1-Score']}`, "
        f"ROC-AUC: `{metrics_df.iloc[0]['ROC-AUC']}`)."
    )

    selected_model = st.selectbox(
        "Lihat detail evaluasi untuk model:",
        list(bundle["results"].keys()),
        index=list(bundle["results"].keys()).index(best_model_name),
    )
    res = bundle["results"][selected_model]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"#### Confusion Matrix — {selected_model}")
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        sns.heatmap(
            res["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Tidak Selamat", "Selamat"],
            yticklabels=["Tidak Selamat", "Selamat"],
            ax=ax,
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("#### Perbandingan Kurva ROC")
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        for m_name, m_res in bundle["results"].items():
            fpr, tpr, _ = m_res["fpr_tpr"]
            ax.plot(fpr, tpr, lw=2, label=f"{m_name} (AUC = {m_res['auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Kurva ROC")
        ax.legend(loc="lower right", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    model_obj = res["model"]
    if hasattr(model_obj, "feature_importances_"):
        st.markdown(f"#### Top 10 Fitur Terpenting — {selected_model}")
        imp_df = (
            pd.DataFrame(
                {
                    "Fitur": bundle["feature_names"],
                    "Importance": model_obj.feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .head(10)
        )
        fig, ax = plt.subplots(figsize=(7.5, 4))
        sns.barplot(data=imp_df, x="Importance", y="Fitur", color="#2563EB", ax=ax)
        ax.set_title("Feature Importance")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Lihat Classification Report Lengkap"):
        rep_df = pd.DataFrame(res["report"]).T
        st.dataframe(rep_df.round(4), use_container_width=True)

# ==========================================
# HALAMAN 4: PREDIKSI PENUMPANG BARU
# ==========================================
elif page == "4. Prediksi Penumpang Baru":
    st.subheader("Simulasi Prediksi Keselamatan Penumpang Titanic")
    bundle = train_and_evaluate(df_model, target_col, test_size)
    best_model_name = bundle["metrics_df"].iloc[0]["Model"]

    model_choice = st.selectbox(
        "Pilih model prediksi",
        list(bundle["results"].keys()),
        index=list(bundle["results"].keys()).index(best_model_name),
    )

    with st.form("titanic_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            pclass = st.selectbox("Kelas Tiket (Pclass)", [1, 2, 3], index=2)
            sex = st.selectbox("Jenis Kelamin (Sex)", ["male", "female"], index=1)
            age = st.number_input("Usia (Age)", min_value=0.5, max_value=80.0, value=25.0, step=1.0)
        with c2:
            sibsp = st.number_input("Jumlah Saudara/Pasangan (SibSp)", min_value=0, max_value=8, value=0, step=1)
            parch = st.number_input("Jumlah Orang Tua/Anak (Parch)", min_value=0, max_value=6, value=0, step=1)
            fare = st.number_input("Tarif Tiket (Fare)", min_value=0.0, max_value=520.0, value=32.0, step=1.0)
        with c3:
            embarked = st.selectbox(
                "Pelabuhan Naik (Embarked)",
                ["S", "C", "Q"],
                format_func=lambda x: {
                    "S": "S - Southampton",
                    "C": "C - Cherbourg",
                    "Q": "Q - Queenstown",
                }[x],
            )
            title = st.selectbox("Gelar (Title)", ["Mr", "Miss", "Mrs", "Master", "Other"], index=1)

        submitted = st.form_submit_button("🔮 Prediksi Keselamatan")

    if submitted:
        family_size = int(sibsp) + int(parch) + 1
        is_alone = 1 if family_size == 1 else 0

        candidate = {
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked,
            "Title": title,
            "FamilySize": family_size,
            "IsAlone": is_alone,
        }
        # Pastikan urutan dan nama kolom sesuai X_raw
        input_row = {col: candidate[col] for col in bundle["X_raw"].columns if col in candidate}
        input_df = pd.DataFrame([input_row])

        X_in_proc = bundle["preprocessor"].transform(input_df)
        model_obj = bundle["results"][model_choice]["model"]
        pred = int(model_obj.predict(X_in_proc)[0])
        prob = float(model_obj.predict_proba(X_in_proc)[0, 1])

        st.markdown("### Hasil Prediksi")
        m1, m2 = st.columns(2)
        if pred == 1:
            m1.success("✅ **DIPREDIKSI SELAMAT (Survived = 1)**")
        else:
            m1.error("⚠️ **DIPREDIKSI TIDAK SELAMAT (Survived = 0)**")
        m2.metric("Probabilitas Selamat", f"{prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))

        st.caption(
            f"FamilySize: **{family_size}** | IsAlone: **{'Ya' if is_alone else 'Tidak'}** | "
            f"Model: **{model_choice}**."
        )