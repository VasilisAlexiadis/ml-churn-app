
import io
import time
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Churn Predictor",
    page_icon="🧭",
    layout="wide",
)

# ---------- Header ----------
st.title("🧭 Churn Predictor")
st.caption("Upload your data, train a model, and share predictions with your colleagues.")

with st.sidebar:
    st.header("⚙️ App Controls")
    demo_data = st.toggle("Use demo synthetic data", value=True, help="Generate a small demo dataset if you don't have a CSV yet.")
    st.markdown("---")
    st.subheader("Model Hyperparameters")
    n_estimators = st.slider("n_estimators", 50, 400, 200, step=25)
    max_depth = st.slider("max_depth", 2, 30, 10, step=1)
    min_samples_split = st.slider("min_samples_split", 2, 20, 4, step=1)
    test_size = st.slider("Test size (%)", 10, 40, 20, step=5) / 100.0
    random_state = st.number_input("random_state", value=42, step=1)
    st.markdown("---")
    st.caption("Tip: Keep your target column named **`churn`** (0/1 or True/False). Non-numeric features will be one-hot encoded.")

# ---------- Data Input ----------
tab_data, tab_train, tab_predict = st.tabs(["📥 Data", "🧠 Train & Evaluate", "🔮 Predict"])

with tab_data:
    st.subheader("1) Load data")
    uploaded = st.file_uploader("Upload a CSV (must contain a `churn` column for training).", type=["csv"])

    if demo_data:
        # make a tiny synthetic dataset
        rng = np.random.default_rng(7)
        n = 800
        df = pd.DataFrame({
            "days_since_last_purchase": rng.integers(0, 365, n),
            "customer_support_interactions": rng.poisson(2, n),
            "product_returns": rng.poisson(1, n),
            "avg_transaction_value": rng.normal(80, 30, n).clip(1, None),
            "country": rng.choice(["GR","DE","UK","ES","FR"], n),
        })
        # a simple latent rule to generate churn-ish labels
        logit = (
            0.015 * df["days_since_last_purchase"] +
            0.25  * df["customer_support_interactions"] +
            0.35  * df["product_returns"] -
            0.01  * df["avg_transaction_value"] +
            (df["country"].isin(["GR","ES"]).astype(int) * 0.1)
        )
        p = 1 / (1 + np.exp(-(logit - 3.0)))
        df["churn"] = (rng.random(n) < p).astype(int)
        st.success("Loaded demo synthetic dataset.")
    elif uploaded is not None:
        df = pd.read_csv(uploaded)
        st.success("CSV loaded.")
    else:
        df = None

    if df is not None:
        st.write("### Preview")
        st.dataframe(df.head(20), use_container_width=True)

        if "churn" in df.columns:
            st.write("### Target Balance")
            vc = df["churn"].value_counts(dropna=False).rename_axis("churn").reset_index(name="count")
            fig = px.bar(vc, x="churn", y="count", title="Churn Class Distribution")
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("📊 Quick EDA"):
            # simple profiling
            st.write("**Shape:**", df.shape)
            st.write("**Columns:**", list(df.columns))
            st.write("**Missing values per column:**")
            st.write(df.isna().sum())

        st.info("Proceed to **Train & Evaluate** →", icon="➡️")

with tab_train:
    st.subheader("2) Train & Evaluate")
    if "df" not in locals() or df is None:
        st.warning("Load data first in the **Data** tab.")
    elif "churn" not in df.columns:
        st.error("Target column `churn` not found. Please upload data with a `churn` column.")
    else:
        # Split features/target
        y = df["churn"].astype(int)
        X = df.drop(columns=["churn"])

        # Auto-detect numeric/categorical
        numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

        # Preprocess: one-hot encode categoricals
        preproc = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ],
            remainder="passthrough"
        )

        # Model
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        )

        pipe = Pipeline([
            ("preprocess", preproc),
            ("model", clf),
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("Train size", len(X_train))
        with col2: st.metric("Test size", len(X_test))
        with col3: st.metric("Numeric features", len(numeric_cols))
        with col4: st.metric("Categorical features", len(categorical_cols))

        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Training..."):
                start = time.time()
                pipe.fit(X_train, y_train)
                dur = time.time() - start

            # Evaluate
            y_pred = pipe.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            st.success(f"Training complete in {dur:.2f}s.")
            colm1, colm2, colm3, colm4 = st.columns(4)
            with colm1: st.metric("Accuracy", f"{acc:.3f}")
            with colm2: st.metric("Precision", f"{prec:.3f}")
            with colm3: st.metric("Recall", f"{rec:.3f}")
            with colm4: st.metric("F1", f"{f1:.3f}")

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            cm_df = pd.DataFrame(cm, index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"])
            fig_cm = px.imshow(cm_df, text_auto=True, title="Confusion Matrix", aspect="auto")
            st.plotly_chart(fig_cm, use_container_width=True)

            # Store model in session
            st.session_state["trained_model"] = pipe
            st.session_state["feature_columns"] = X.columns.tolist()

            # Download trained model
            buffer = io.BytesIO()
            joblib.dump(pipe, buffer)
            st.download_button(
                label="💾 Download trained model (.joblib)",
                data=buffer.getvalue(),
                file_name="churn_model.joblib",
                mime="application/octet-stream"
            )

            st.info("Go to **Predict** tab to score new data →", icon="➡️")

with tab_predict:
    st.subheader("3) Predict")
    model = st.session_state.get("trained_model")
    feat_cols = st.session_state.get("feature_columns")

    if model is None:
        st.warning("Train a model first in the **Train & Evaluate** tab.")
    else:
        mode = st.radio("Prediction mode", ["Batch (CSV upload)", "Single record form"], horizontal=True)

        if mode == "Batch (CSV upload)":
            batch_file = st.file_uploader("Upload CSV with the same feature columns (no `churn` column).", type=["csv"], key="batch")
            if batch_file:
                new_df = pd.read_csv(batch_file)
                # Ensure churn not in columns
                if "churn" in new_df.columns:
                    new_df = new_df.drop(columns=["churn"])
                preds = model.predict(new_df)
                probs = None
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(new_df)[:, 1]

                out = new_df.copy()
                out["pred_churn"] = preds
                if probs is not None:
                    out["churn_prob"] = probs

                st.success("Predictions generated.")
                st.dataframe(out.head(30), use_container_width=True)
                csv = out.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download predictions CSV", data=csv, file_name="predictions.csv", mime="text/csv")

        else:
            st.caption("Fill the fields below (auto-generated from your dataset’s columns).")
            if feat_cols is None:
                st.info("Load data & train once to auto-generate the input form.")
            else:
                inputs = {}
                # Try to infer simple input widgets from training columns
                for col in feat_cols:
                    # Keep it simple: numeric or text
                    if df[col].dtype.kind in "iufc":
                        val = float(df[col].median()) if pd.api.types.is_numeric_dtype(df[col]) else 0.0
                        inputs[col] = st.number_input(col, value=float(val))
                    else:
                        # categorical—offer existing options from df
                        options = sorted(map(str, df[col].dropna().unique().tolist()))[:50] or [""]
                        inputs[col] = st.selectbox(col, options)

                if st.button("Predict"):
                    row_df = pd.DataFrame([inputs])
                    pred = int(model.predict(row_df)[0])
                    proba = None
                    if hasattr(model, "predict_proba"):
                        proba = float(model.predict_proba(row_df)[0, 1])

                    colA, colB = st.columns(2)
                    colA.metric("Predicted churn", pred)
                    if proba is not None:
                        colB.metric("Churn probability", f"{proba:.3f}")

st.markdown("---")
st.caption("Built with ❤️ in Streamlit • RandomForest baseline • Swap in your features/targets easily")
