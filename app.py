import streamlit as st
import pandas as pd

from dataset_generator import generate_general_dataset
from preprocess import analyze_data, build_preprocessor
from trainer import train_models
from export import save_best_model

from sklearn.metrics import classification_report, mean_absolute_error

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="🚀 AutoML Studio", layout="wide")
st.title("🚀 AutoML Studio")
st.write("Upload a CSV or generate a synthetic dataset, then train ML models automatically!")

# -----------------------------
# CSV Upload
# -----------------------------
uploaded_file = st.file_uploader("Upload CSV file (Optional)", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.success("CSV loaded successfully!")
    except Exception as e:
        st.error(f"CSV error: {e}")

# -----------------------------
# Synthetic dataset schema
# -----------------------------
st.sidebar.header("Step 1: Define Synthetic Dataset Schema")
num_rows = st.sidebar.number_input("Number of Rows", 10, 5000, 200)

if "columns" not in st.session_state:
    st.session_state.columns = []

col_name = st.sidebar.text_input("Column Name", "")
col_type = st.sidebar.selectbox("Column Type", ["numeric", "categorical", "id", "date", "text"])

if st.sidebar.button("Add Column"):
    if col_name.strip():
        st.session_state.columns.append({"name": col_name, "type": col_type})
        st.sidebar.success(f"Added column: {col_name}")

st.sidebar.subheader("Current Schema")
for i, col in enumerate(st.session_state.columns):
    st.sidebar.write(f"{i+1}. {col}")

# -----------------------------
# Generate dataset
# -----------------------------
if "df" not in st.session_state:
    if st.button("Generate Dataset"):
        if not st.session_state.columns:
            st.warning("Add at least one column!")
        else:
            try:
                df = generate_general_dataset(num_rows, st.session_state.columns)
                st.session_state.df = df
                st.success("Dataset generated!")
            except Exception as e:
                st.error(f"Generation error: {e}")

# -----------------------------
# Dataset preview
# -----------------------------
if "df" in st.session_state:

    df = st.session_state.df
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Dataset CSV", csv_data, "dataset.csv")

    # -----------------------------
    # Target + Model selection
    # -----------------------------
    target = st.selectbox("Select Target Column", df.columns)

    available_models = [
        "RandomForest", "GradientBoost", "LogisticRegression", "SVM", "KNN", "NaiveBayes",
        "XGBoost", "LightGBM", "CatBoost",
        "LinearRegression", "RandomForestReg", "SVR", "KNNReg",
        "XGBoostReg", "LightGBMReg", "CatBoostReg"
    ]

    selected_models = st.multiselect(
        "Select Models to Train",
        available_models,
        default=available_models[:6]
    )

    # -----------------------------
    # Run AutoML
    # -----------------------------
    if st.button("Run AutoML"):

        try:
            task, num_cols, cat_cols = analyze_data(df, target)

            X = df.drop(columns=[target])
            y = df[target]

            preprocessor = build_preprocessor(num_cols, cat_cols)

            leaderboard, (X_test, y_test) = train_models(
                X, y, preprocessor, task, selected_models
            )

            results_df = pd.DataFrame(
                [(name, score) for name, score, _ in leaderboard],
                columns=["Model", "Score"]
            )

            st.subheader("Leaderboard")
            st.dataframe(results_df)

            best_name, best_score, best_pipeline = leaderboard[0]

            st.session_state.best_pipeline = best_pipeline
            st.session_state.best_name = best_name
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            st.session_state.task = task

            st.write(f"🏆 Best Model: **{best_name}** | Score: {best_score:.4f}")

        except Exception as e:
            st.error(f"Training error: {e}")

# -----------------------------
# Metrics + Feature Importance
# -----------------------------
if "best_pipeline" in st.session_state:

    st.subheader("Metrics")

    pipeline = st.session_state.best_pipeline
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    task = st.session_state.task

    preds = pipeline.predict(X_test)

    if task == "classification":
        st.text(classification_report(y_test, preds))
    else:
        mae = mean_absolute_error(y_test, preds)
        st.write(f"MAE: {mae:.4f}")

    model = pipeline.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        st.subheader("Feature Importance")
        st.bar_chart(model.feature_importances_)

# -----------------------------
# Export
# -----------------------------
if "best_pipeline" in st.session_state:

    st.subheader("Export Best Model & Predictions")

    pipeline = st.session_state.best_pipeline
    X_test = st.session_state.X_test

    # Save model
    model_path = save_best_model(
        pipeline,
        f"{st.session_state.best_name}.pkl"
    )

    # Download model as .pkl (not .bin)
    with open(model_path, "rb") as f:
        st.download_button(
            label="Download Best Model (.pkl)",
            data=f,
            file_name=f"{st.session_state.best_name}.pkl",
            mime="application/octet-stream"
        )

    # Predictions CSV
    preds = pipeline.predict(X_test)
    pred_df = pd.DataFrame({"Prediction": preds})

    csv = pred_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Predictions CSV",
        data=csv,
        file_name="predictions.csv",
        mime="text/csv"
    )