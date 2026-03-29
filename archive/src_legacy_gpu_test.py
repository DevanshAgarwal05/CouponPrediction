import xgboost as xgb
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# Create a small dummy dataset
X, y = make_classification(
    n_samples=10000, n_features=20, n_informative=10,
    n_redundant=5, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create XGBoost classifier with GPU
model = xgb.XGBClassifier(
    n_estimators=10,           # small number for test
    tree_method='gpu_hist',    # GPU acceleration
    predictor='gpu_predictor', # use GPU for prediction
    verbosity=2,               # show progress
    random_state=42
)

print("🚀 Starting GPU test training...")
model.fit(X_train, y_train)
print("✅ GPU test training completed!")

# Predict and evaluate
y_pred = model.predict(X_test)
accuracy = (y_pred == y_test).mean()
print(f"Test Accuracy: {accuracy:.4f}")
