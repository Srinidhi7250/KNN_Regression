import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="KNN Regression",
    page_icon="📈",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):

    with open(file_name) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv(
    "data/diabetes.csv"
)

# ======================================
# FEATURES & TARGET
# ======================================

X = df.drop(
    "target",
    axis=1
)

y = df["target"]

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# FEATURE SCALING
# ======================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">

<h1>📈 KNN Regression - Diabetes Dataset</h1>

<p>
Machine Learning Regression Dashboard
</p>

</div>
""", unsafe_allow_html=True)

# ======================================
# NAVIGATION
# ======================================

section = st.radio(
    "📌 Navigation",
    [
        "Dashboard",
        "Dataset Overview",
        "Visualizations",
        "Prediction"
    ],
    horizontal=True
)

# ======================================
# DASHBOARD
# ======================================

if section == "Dashboard":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📊 Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows",
        df.shape[0]
    )

    c2.metric(
        "Columns",
        df.shape[1]
    )

    c3.metric(
        "Average Target",
        f"{df['target'].mean():.2f}"
    )

    # ==================================
    # DEFAULT MODEL
    # ==================================

    model = KNeighborsRegressor(
        n_neighbors=5
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(X_test)

    r2 = r2_score(
        y_test,
        y_pred
    )

    c4.metric(
        "R² Score",
        f"{r2:.2f}"
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # HEATMAP
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🔥 Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10,6))

    sns.heatmap(
        df.corr(),
        cmap="Greys"
    )

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ======================================
# DATASET OVERVIEW
# ======================================

elif section == "Dataset Overview":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        df.head(10)
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # DATA INFO
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🧾 Dataset Information")

    info_df = pd.DataFrame({

        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Missing Values": df.isnull().sum().values

    })

    st.table(info_df)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # STATISTICS
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 Statistical Summary")

    st.dataframe(
        df.describe()
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ======================================
# VISUALIZATIONS
# ======================================

elif section == "Visualizations":

    # ==================================
    # BMI DISTRIBUTION
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🩺 BMI Distribution")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(
        df["bmi"],
        kde=True,
        color="gray"
    )

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # BMI VS TARGET
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 BMI vs Diabetes Progression")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.scatterplot(
        x=df["bmi"],
        y=df["target"],
        color="black"
    )

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # ACTUAL VS PREDICTED
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📉 Actual vs Predicted")

    model = KNeighborsRegressor(
        n_neighbors=5
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(X_test)

    fig, ax = plt.subplots(figsize=(8,5))

    ax.scatter(
        y_test,
        y_pred,
        color="gray"
    )

    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ======================================
# PREDICTION
# ======================================

elif section == "Prediction":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("⚙️ Hyperparameters")

    c1, c2, c3 = st.columns(3)

    with c1:

        n_neighbors = st.slider(
            "Neighbors",
            1,
            20,
            5
        )

    with c2:

        weights = st.selectbox(
            "Weights",
            [
                "uniform",
                "distance"
            ]
        )

    with c3:

        metric = st.selectbox(
            "Metric",
            [
                "minkowski",
                "euclidean",
                "manhattan"
            ]
        )

    # ==================================
    # MODEL
    # ==================================

    model = KNeighborsRegressor(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric
    )

    model.fit(
        X_train,
        y_train
    )

    st.markdown("---")

    st.subheader("🩺 Patient Inputs")

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider(
            "Age",
            float(df["age"].min()),
            float(df["age"].max()),
            0.0
        )

        bmi = st.slider(
            "BMI",
            float(df["bmi"].min()),
            float(df["bmi"].max()),
            0.0
        )

        bp = st.slider(
            "Blood Pressure",
            float(df["bp"].min()),
            float(df["bp"].max()),
            0.0
        )

    with col2:

        s1 = st.slider(
            "S1",
            float(df["s1"].min()),
            float(df["s1"].max()),
            0.0
        )

        s2 = st.slider(
            "S2",
            float(df["s2"].min()),
            float(df["s2"].max()),
            0.0
        )

    # ==================================
    # PREDICTION BUTTON
    # ==================================

    if st.button("Predict Diabetes Progression 📈"):

        input_data = np.array([[
            age,
            bmi,
            bp,
            s1,
            s2,
            0,
            0,
            0,
            0,
            0
        ]])

        input_scaled = scaler.transform(
            input_data
        )

        prediction = model.predict(
            input_scaled
        )[0]

        st.markdown(
            f"""
            <div class="prediction-box">

            📈 Predicted Progression

            <br><br>

            <h1>{prediction:.2f}</h1>

            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )