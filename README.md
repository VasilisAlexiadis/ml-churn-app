# Churn Predictor (Streamlit)

A simple, shareable ML app:
- Upload a CSV (binary target column named `churn`: 0/1 or True/False)
- Quick EDA, train/test split, RandomForest with tunable hyperparams
- Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix
- Batch prediction on new data (no label column)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
