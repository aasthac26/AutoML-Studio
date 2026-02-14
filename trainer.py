from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

# Classic models
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB

# Advanced models
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor


def train_models(X, y, preprocessor, task="classification", selected_models=None):
    """
    Train multiple ML models with preprocessing pipeline.

    Returns:
    - leaderboard: list of tuples (model_name, score, pipeline)
    - (X_test, y_test): test split for metrics
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Define models
    if task == "classification":
        all_models = {
            "RandomForest": RandomForestClassifier(),
            "GradientBoost": GradientBoostingClassifier(),
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "SVM": SVC(probability=True),
            "KNN": KNeighborsClassifier(),
            "NaiveBayes": GaussianNB(),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
            "LightGBM": LGBMClassifier(),
            "CatBoost": CatBoostClassifier(verbose=0)
        }
        metric = accuracy_score

    else:
        all_models = {
            "LinearRegression": LinearRegression(),
            "RandomForestReg": RandomForestRegressor(),
            "SVR": SVR(),
            "KNNReg": KNeighborsRegressor(),
            "XGBoostReg": XGBRegressor(),
            "LightGBMReg": LGBMRegressor(),
            "CatBoostReg": CatBoostRegressor(verbose=0)
        }
        metric = r2_score

    if selected_models:
        models = {name: all_models[name] for name in selected_models if name in all_models}
    else:
        models = all_models

    leaderboard = []

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocess", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        score = metric(y_test, preds)

        leaderboard.append((name, score, pipeline))

    leaderboard.sort(key=lambda x: x[1], reverse=True)

    return leaderboard, (X_test, y_test)
