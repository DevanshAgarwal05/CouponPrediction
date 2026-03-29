import os
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier, XGBRegressor

from preprocess import encode_categorical_columns
from utils import get_data_file, get_model_file, get_models_dir

# ---------------- Suppress Warnings / Logs ----------------
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
xgb.set_config(verbosity=0)

# ---------------- Paths ----------------
DATASET_PATH = get_data_file("train_dataset.csv")
MODEL_DIR = get_models_dir()

# ---------------- Device ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Parameters ----------------
SAMPLE_SIZE = 1000
BATCH_SIZE = 1024
LR = 0.001
# The epochs we want experiments over
EPOCH_LIST = [5, 10, 50, 100]

# ---------------- Load dataset ----------------
df = pd.read_csv(DATASET_PATH).sample(frac=1, random_state=42).reset_index(drop=True)
if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
    df = df.sample(SAMPLE_SIZE, random_state=42)

# ---------------- Preprocessing ----------------
target = "PURCHASED"
X = df.drop(columns=[target])
y = df[target]
X = encode_categorical_columns(X)
X = X.astype(np.float32)
y = y.astype(np.int64)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Class weights
classes = np.unique(y_train)
class_weights = compute_class_weight("balanced", classes=classes, y=y_train)
class_weights_dict = {cls: weight for cls, weight in zip(classes, class_weights)}

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, get_model_file("scaler.pkl"))

# ================= Original Stacking Model (for frontend) =================
print("\n================ Original Stacking Model (base classifiers trained once) =================")

# Define base models (trained once and reused in original stacking)
clf1 = RandomForestClassifier(n_estimators=50, max_depth=10, class_weight="balanced", random_state=42)
clf2 = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, random_state=42)
clf3 = XGBClassifier(
    n_estimators=50,
    use_label_encoder=False,
    eval_metric="logloss",
    scale_pos_weight=class_weights_dict[0] / class_weights_dict[1],
    random_state=42,
)
clf4 = SVC(probability=True, kernel="rbf", class_weight="balanced", random_state=42)
clf5 = LogisticRegression(max_iter=200, class_weight="balanced")

base_models = [("rf", clf1), ("gb", clf2), ("xgb", clf3), ("svc", clf4), ("lr", clf5)]

# Train base models once
for name, model in base_models:
    model.fit(X_train, y_train)
    joblib.dump(model, get_model_file(f"{name}.pkl"))

# ---------------- We'll collect results here ----------------
results = []  # columns: Model, Optimizer, Activation, Epochs, Accuracy


# ---------------- Helper: Original MLP used inside original stacking ----------------
class OriginalMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.layers(x)


def train_original_mlp(epochs):
    mlp_model = OriginalMLP(X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp_model.parameters(), lr=LR)
    train_dataset = TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train.values))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    for _ in range(epochs):
        mlp_model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(mlp_model(xb), yb)
            loss.backward()
            optimizer.step()
    return mlp_model


class BipolarSigmoid(nn.Module):
    def forward(self, x):
        return 2 * torch.sigmoid(x) - 1


class BinaryStep(nn.Module):
    def forward(self, x):
        return torch.where(x >= 0, torch.ones_like(x), torch.zeros_like(x))


activations = {
    "Sigmoid": nn.Sigmoid(),
    "Tanh": nn.Tanh(),
    "BipolarSigmoid": BipolarSigmoid(),
    "BinaryStep": BinaryStep(),
}


class CNN1D(nn.Module):
    def __init__(self, input_dim, activation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            activation,
            nn.Flatten(),
            nn.Linear(16 * input_dim, 64),
            activation,
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        return self.net(x)


class LSTMModel(nn.Module):
    def __init__(self, input_dim, activation):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 64, batch_first=True)
        self.fc1 = nn.Linear(64, 32)
        self.activation = activation
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        x = x.unsqueeze(1)
        _, (h, _) = self.lstm(x)
        out = self.fc1(h[-1])
        out = self.activation(out)
        return self.fc2(out)


class GRUModel(nn.Module):
    def __init__(self, input_dim, activation):
        super().__init__()
        self.gru = nn.GRU(input_dim, 64, batch_first=True)
        self.fc1 = nn.Linear(64, 32)
        self.activation = activation
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        x = x.unsqueeze(1)
        _, h = self.gru(x)
        out = self.fc1(h[-1])
        out = self.activation(out)
        return self.fc2(out)


def train_nn(model, optimizer_name, activation_name, model_name, epochs):
    model = model.to(device)
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=LR)
        if optimizer_name == "Adam"
        else torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    )
    criterion = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train.values))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_test_scaled).to(device))
        preds = preds.argmax(dim=1).cpu().numpy()
    acc = accuracy_score(y_test, preds)
    print(f"\n[{model_name} - {optimizer_name} - {activation_name}, epochs={epochs}] Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))
    results.append([model_name, optimizer_name, activation_name, epochs, acc])
    return model


class StackedNN(nn.Module):
    def __init__(self, submodels):
        super().__init__()
        self.submodels = nn.ModuleList(submodels)
        in_dim = 2 * len(submodels)
        self.fc = nn.Linear(in_dim, 2)

    def forward(self, x):
        outputs = []
        for model in self.submodels:
            outputs.append(model(x))
        concat = torch.cat(outputs, dim=1)
        return self.fc(concat)


def train_stacked_nn(submodel_constructors, optimizer_name, activation_name, model_name, epochs):
    submodels = [ctor() for ctor in submodel_constructors]
    stacked = StackedNN(submodels).to(device)
    optimizer = (
        torch.optim.Adam(stacked.parameters(), lr=LR)
        if optimizer_name == "Adam"
        else torch.optim.SGD(stacked.parameters(), lr=LR, momentum=0.9)
    )
    criterion = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train.values))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    for _ in range(epochs):
        stacked.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(stacked(xb), yb)
            loss.backward()
            optimizer.step()

    stacked.eval()
    with torch.no_grad():
        preds = stacked(torch.from_numpy(X_test_scaled).to(device))
        preds = preds.argmax(dim=1).cpu().numpy()
    acc = accuracy_score(y_test, preds)
    print(f"\n[{model_name} - {optimizer_name} - {activation_name}, epochs={epochs}] Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))
    results.append([model_name, optimizer_name, activation_name, epochs, acc])
    return stacked


for epochs in EPOCH_LIST:
    print(f"\n\n================ Running experiments for epochs = {epochs} =================")

    mlp_model = train_original_mlp(epochs)
    mlp_model.eval()
    with torch.no_grad():
        mlp_train_preds = mlp_model(torch.from_numpy(X_train_scaled).to(device)).cpu().numpy()
        mlp_test_preds = mlp_model(torch.from_numpy(X_test_scaled).to(device)).cpu().numpy()

    X_train_stack = np.hstack([X_train, mlp_train_preds])
    X_test_stack = np.hstack([X_test, mlp_test_preds])

    stack_model = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(class_weight="balanced"),
        n_jobs=-1,
    )
    stack_model.fit(X_train_stack, y_train)

    epoch_stacking_path = get_model_file(f"stacking_model_epochs{epochs}.pkl")
    joblib.dump(stack_model, epoch_stacking_path)
    if epochs == EPOCH_LIST[-1]:
        joblib.dump(stack_model, get_model_file("stacking_model.pkl"))
        torch.save(mlp_model.state_dict(), get_model_file("mlp_model.pth"))

    y_pred_stack = stack_model.predict(X_test_stack)
    acc_stack = accuracy_score(y_test, y_pred_stack)
    print(f"\n[Original Stacking Model, epochs={epochs}] Accuracy: {acc_stack:.4f}")
    print(classification_report(y_test, y_pred_stack))
    results.append(["OriginalStacking", "-", "-", epochs, acc_stack])

    print("\n--- Classical regressors ---")
    svr = SVR(kernel="rbf")
    svr.fit(X_train_scaled, y_train)
    svr_preds = np.round(svr.predict(X_test_scaled))
    acc = accuracy_score(y_test, svr_preds)
    print(f"\n[SVR, epochs={epochs}] Accuracy: {acc:.4f}")
    print(classification_report(y_test, svr_preds))
    results.append(["SVR", "-", "-", epochs, acc])

    rfr = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rfr.fit(X_train_scaled, y_train)
    rfr_preds = rfr.predict(X_test_scaled)
    acc = accuracy_score(y_test, rfr_preds)
    print(f"\n[RFR, epochs={epochs}] Accuracy: {acc:.4f}")
    print(classification_report(y_test, rfr_preds))
    results.append(["RFR", "-", "-", epochs, acc])

    xgbr = XGBRegressor(n_estimators=100, random_state=42, eval_metric="logloss")
    xgbr.fit(X_train_scaled, y_train)
    xgbr_preds = np.round(xgbr.predict(X_test_scaled))
    acc = accuracy_score(y_test, xgbr_preds)
    print(f"\n[XGBoostR, epochs={epochs}] Accuracy: {acc:.4f}")
    print(classification_report(y_test, xgbr_preds))
    results.append(["XGBoostR", "-", "-", epochs, acc])

    print("\n--- Single neural networks (CNN / LSTM / GRU) ---")
    for act_name, act in activations.items():
        for opt in ["Adam", "SGD"]:
            train_nn(CNN1D(X_train.shape[1], act), opt, act_name, "CNN", epochs)
            train_nn(LSTMModel(X_train.shape[1], act), opt, act_name, "LSTM", epochs)
            train_nn(GRUModel(X_train.shape[1], act), opt, act_name, "GRU", epochs)

    print("\n--- Stacked neural networks (ensembles of NN models) ---")
    for act_name, act in activations.items():
        for opt in ["Adam", "SGD"]:
            cnn_ctor = lambda: CNN1D(X_train.shape[1], act)
            lstm_ctor = lambda: LSTMModel(X_train.shape[1], act)
            gru_ctor = lambda: GRUModel(X_train.shape[1], act)
            train_stacked_nn([cnn_ctor, lstm_ctor], opt, act_name, "CNN+LSTM", epochs)
            train_stacked_nn([cnn_ctor, gru_ctor], opt, act_name, "CNN+GRU", epochs)
            train_stacked_nn([lstm_ctor, gru_ctor], opt, act_name, "LSTM+GRU", epochs)
            train_stacked_nn([cnn_ctor, lstm_ctor, gru_ctor], opt, act_name, "CNN+LSTM+GRU", epochs)

comp_df = pd.DataFrame(results, columns=["Model", "Optimizer", "Activation", "Epochs", "Accuracy"])
comp_df.index = comp_df.index + 1

print("\n================ Final Comparison Table ================")
print(comp_df.to_string())

comparison_path = get_model_file("experiment_comparison_epochs.csv")
comp_df.to_csv(comparison_path, index=True)
print(f"\nSaved comparison table to {comparison_path}")

max_acc = comp_df["Accuracy"].max()
min_acc = comp_df["Accuracy"].min()

best_rows = comp_df[comp_df["Accuracy"] == max_acc]
worst_rows = comp_df[comp_df["Accuracy"] == min_acc]

print("\n================ Best & Worst Models =================")
print(f"\nBest Model(s) [Accuracy = {max_acc:.4f}]:")
print(best_rows.to_string())
print(f"\nWorst Model(s) [Accuracy = {min_acc:.4f}]:")
print(worst_rows.to_string())
