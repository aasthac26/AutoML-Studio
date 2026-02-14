# 🚀 AutoML Studio

AutoML Studio is an interactive Streamlit application that allows users to upload datasets or generate synthetic data, automatically train multiple machine learning models, compare performance, and export the best model and predictions — all with zero coding.

It’s designed as a beginner-friendly AutoML playground and a fast ML prototyping tool.

---

## ✨ Features

- 📂 Upload CSV datasets
- 🧪 Generate synthetic datasets with custom schema
- 🤖 Train multiple ML models automatically
- 🏆 Leaderboard with model comparison
- 📊 Classification & regression support
- 📈 Metrics panel (classification report / MAE)
- 🔍 Feature importance visualization
- 💾 Export best model as `.pkl`
- 📥 Download predictions as CSV
- ⚡ Streamlit interactive UI

---

## 🧠 Supported Models

### Classification
- Random Forest
- Gradient Boosting
- Logistic Regression
- SVM
- KNN
- Naive Bayes
- XGBoost
- LightGBM
- CatBoost

### Regression
- Linear Regression
- Random Forest Regressor
- SVR
- KNN Regressor
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/aasthac26/AutoML-Studio.git
cd AutoML-Studio
```

Create a virtual environment (recommended):

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

Then open:

```
http://localhost:8501
```

---

## 🛠 Project Structure

```
AutoML-Studio/
│
├── app.py                  # Streamlit UI
├── dataset_generator.py    # Synthetic dataset generator
├── preprocess.py           # Data analysis & preprocessing
├── trainer.py              # Model training pipeline
├── export.py               # Model export utilities
├── requirements.txt
├── models/                 # Saved trained models
└── README.md
```

---

## 📸 Screenshots

Add screenshots here after running the app:

```
/screenshots/app_ui.png
/screenshots/leaderboard.png
```

---

## 🎯 Use Cases

- Quick ML experimentation
- Learning AutoML concepts
- Model benchmarking
- Dataset prototyping
- Student ML projects

---

## 🔮 Future Improvements

- Hyperparameter tuning
- Cross-validation
- ROC / Confusion Matrix visualization
- Model explainability (SHAP)
- Cloud deployment

---

