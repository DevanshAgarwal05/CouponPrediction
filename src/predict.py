import os

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from preprocess import encode_user_input
from utils import get_model_file


def _resolve_model_file(filename):
    root_model_path = get_model_file(filename)
    if os.path.exists(root_model_path):
        return root_model_path
    return root_model_path


def _resolve_stacking_file():
    primary = _resolve_model_file("stacking_model.pkl")
    if os.path.exists(primary):
        return primary

    models_dir = os.path.dirname(primary)
    candidates = [
        name for name in os.listdir(models_dir)
        if name.startswith("stacking_model_epochs") and name.endswith(".pkl")
    ]
    if candidates:
        candidates.sort()
        return os.path.join(models_dir, candidates[-1])

    fallback_candidates = ["model.pkl", "hybrid_model_safe.pkl", "hybrid_model_bias_fixed.pkl"]
    for candidate in fallback_candidates:
        fallback_path = os.path.join(models_dir, candidate)
        if os.path.exists(fallback_path):
            return fallback_path
    return primary


class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.layers(x)


class CouponPredictor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.stack_model = joblib.load(_resolve_stacking_file())
        self.scaler = joblib.load(_resolve_model_file("scaler.pkl"))

        self.mlp_model = MLP(input_dim=self.scaler.scale_.shape[0])
        mlp_path = _resolve_model_file("mlp_model.pth")
        self.mlp_model.load_state_dict(torch.load(mlp_path, map_location=self.device))
        self.mlp_model.to(self.device)
        self.mlp_model.eval()

    def mlp_predict(self, df_scaled):
        with torch.no_grad():
            x_tensor = torch.from_numpy(df_scaled.astype(np.float32)).to(self.device)
            preds = self.mlp_model(x_tensor).cpu().numpy()
        return preds

    def predict_purchase(self, user_data, epsilon=1e-4, adjust=True):
        model_features = self.scaler.feature_names_in_
        df = pd.DataFrame([{col: user_data.get(col, 0) for col in model_features}])
        df = encode_user_input(df)

        df_scaled = self.scaler.transform(df)
        mlp_preds = self.mlp_predict(df_scaled)
        stacked_input = np.hstack([df.values, mlp_preds])
        pred = self.stack_model.predict(stacked_input)[0]

        try:
            proba = self.stack_model.predict_proba(stacked_input)[:, 1][0]
        except Exception:
            proba = float(pred)

        if adjust:
            proba = np.clip(proba * 0.7 + 0.15, 0.05, 0.95)
            pred = 1 if proba > 0.5 else 0

        return pred, proba


RESULTS_CSV_PATH = _resolve_model_file("experiment_comparison_epochs.csv")
# src/predict.py
import pandas as pd
import joblib
import os
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

EPSILON = 1e-6  

class StackingClassifier(BaseEstimator, ClassifierMixin):
    """Stacking classifier with base models and meta-model"""
    def __init__(self, base_models=None, meta_model=None):
        self.base_models = base_models
        self.meta_model = meta_model

    def fit(self, X, y):
        self.base_models_ = [clone(m) for m in self.base_models]
        self.meta_model_ = clone(self.meta_model)

        base_preds = []
        for model in self.base_models_:
            model.fit(X, y)
            base_preds.append(model.predict_proba(X)[:, 1].reshape(-1, 1))

        stacked_features = np.hstack(base_preds)
        self.meta_model_.fit(stacked_features, y)
        return self

    def predict(self, X):
        base_preds = [m.predict_proba(X)[:, 1].reshape(-1, 1) for m in self.base_models_]
        stacked_features = np.hstack(base_preds)
        return self.meta_model_.predict(stacked_features)

    def predict_proba(self, X):
        base_preds = [m.predict_proba(X)[:, 1].reshape(-1, 1) for m in self.base_models_]
        stacked_features = np.hstack(base_preds)
        return self.meta_model_.predict_proba(stacked_features)

def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "../models/hybrid_model_safe.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)
    return model

def predict_purchase(model, user_data):
    df = pd.DataFrame([user_data])
    categorical_cols = ["SEX_ID", "GENRE_NAME"]
    for col in categorical_cols:
        df[col] = df[col].astype(str)

    prediction = model.predict(df)

    if hasattr(model, "classes_") and hasattr(model, "predict_proba"):
        proba = model.predict_proba(df)
        if 1 in model.classes_:
            class_index = list(model.classes_).index(1)
            probability = proba[:, class_index][0]
        else:
            probability = 0.0
    else:
        probability = float(prediction[0])

    probability = max(EPSILON, min(1 - EPSILON, probability))

    return prediction[0], probability
