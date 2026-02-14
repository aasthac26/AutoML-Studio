import joblib
import os


def save_best_model(pipeline, name="best_model.pkl"):

    os.makedirs("models", exist_ok=True)

    path = os.path.join("models", name)
    joblib.dump(pipeline, path)

    return path
