# koi_pytorch_pipeline.py
import os
import math
import random
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# Config
# -----------------------
RANDOM_SEED = 42
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 20
TEST_SIZE = 0.2
VAL_SIZE = 0.1  # fraction of train used as validation
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_COL = "koi_pdisposition"  # using this as label
ID_COLS = ["kepid", "kepoi_name", "kepler_name", "koi_tce_delivname", 'koi_disposition']  # drop these textual ids
# -----------------------
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


def load_and_preprocess(path: str):
    df = pd.read_csv(path)

    # Drop ID-like text columns if present
    for c in ID_COLS:
        if c in df.columns:
            df = df.drop(columns=[c])

    # make sure target exists
    if TARGET_COL not in df.columns:
        raise ValueError(f"{TARGET_COL} not found in dataset columns")

    # Encode target labels
    le = LabelEncoder()
    df[TARGET_COL] = le.fit_transform(df[TARGET_COL].astype(str))  # store mapping
    class_names = list(le.classes_)
    n_classes = len(class_names)
    print(f"Detected {n_classes} class(es): {class_names}")

    # Choose features: take numeric columns only (excluding target)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)

    # If there are boolean-like fpflag columns but stored as ints, they will be included.
    print(f"Using numeric features ({len(numeric_cols)}): {numeric_cols[:10]}{'...' if len(numeric_cols)>10 else ''}")

    X = df[numeric_cols].copy()
    y = df[TARGET_COL].copy()

    # Imputation: simple median
    X = X.fillna(X.median())

    # If any remaining NaNs (all-NaN column) drop them
    X = X.dropna(axis=1)
    dropped_cols = set(numeric_cols) - set(X.columns.tolist())
    if dropped_cols:
        print(f"Dropped columns due to NaNs: {dropped_cols}")

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled.astype(np.float32), y.values.astype(np.int64), scaler, class_names, X.columns.tolist()


class KOIDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SimpleNet(nn.Module):
    def __init__(self, n_in, n_hidden=256, n_out=2, dropout=0.3):
        super().__init__()
        # a small MLP with batchnorm and dropout
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.BatchNorm1d(n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(n_hidden, n_hidden//2),
            nn.BatchNorm1d(n_hidden//2),
            nn.ReLU(),
            nn.Dropout(dropout*0.8),

            nn.Linear(n_hidden//2, n_out)
        )

    def forward(self, x):
        return self.net(x)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)


def eval_model(model, loader, is_binary: bool):
    model.eval()
    preds = []
    probs = []
    trues = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            out = model(xb)
            if is_binary:
                # out shape: (N,2) -> probabilities for pos class via softmax or take logits
                prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                pred = np.argmax(out.cpu().numpy(), axis=1)
            else:
                prob = None
                pred = np.argmax(out.cpu().numpy(), axis=1)
            preds.append(pred)
            trues.append(yb.numpy())
            if prob is not None:
                probs.append(prob)
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    probs = np.concatenate(probs) if probs else None

    acc = accuracy_score(trues, preds)
    precision = precision_score(trues, preds, average='macro', zero_division=0)
    recall = recall_score(trues, preds, average='macro', zero_division=0)
    f1 = f1_score(trues, preds, average='macro', zero_division=0)
    cm = confusion_matrix(trues, preds)
    roc_auc = None
    if probs is not None:
        try:
            roc_auc = roc_auc_score(trues, probs)
        except Exception:
            roc_auc = None

    return dict(acc=acc, precision=precision, recall=recall, f1=f1, cm=cm, roc_auc=roc_auc, preds=preds, trues=trues, probs=probs)


def main(csv_path: str):
    X, y, scaler, feature_names, class_names = None, None, None, None, None
    X, y, scaler, class_names, feature_names = load_and_preprocess(csv_path)
    n_samples, n_features = X.shape
    n_classes = len(class_names)

    # split: test and train_val
    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
    # split train->train/val
    val_fraction_of_train = VAL_SIZE
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction_of_train, random_state=RANDOM_SEED, stratify=y_trainval
    )

    print(f"Shapes -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

    # Create datasets
    train_ds = KOIDataset(X_train, y_train)
    val_ds = KOIDataset(X_val, y_val)
    test_ds = KOIDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Model
    is_binary = (n_classes == 2)
    n_out = n_classes
    model = SimpleNet(n_in=n_features, n_hidden=256, n_out=n_out, dropout=0.3).to(DEVICE)

    # Loss
    if is_binary:
        criterion = nn.CrossEntropyLoss()  # for two-class logits we can use CrossEntropyLoss with outputs size 2
    else:
        criterion = nn.CrossEntropyLoss()

    # Weighted loss to account for class imbalance
    unique, counts = np.unique(y_train, return_counts=True)
    class_freq = dict(zip(unique, counts))
    print("Train class distribution:", class_freq)
    # compute weights inverse to frequency
    weights = np.ones(n_out, dtype=np.float32)
    for i, c in enumerate(unique):
        weights[c] = 1.0 / (class_freq[c] + 1e-12)
    # normalize
    weights = weights / weights.sum() * n_out
    weights_tensor = torch.tensor(weights).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=5, factor=0.5
)

    best_val_f1 = -1
    best_state = None
    history = {"train_loss": [], "val_f1": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_res = eval_model(model, val_loader, is_binary)
        val_f1 = val_res["f1"]
        val_acc = val_res["acc"]

        history["train_loss"].append(train_loss)
        history["val_f1"].append(val_f1)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:02d}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}")
        scheduler.step(1 - val_f1)  # lower when improvement

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict()

    # load best
    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluate on test
    test_res = eval_model(model, test_loader, is_binary)
    print("\n=== Test Results ===")
    print(f"Accuracy: {test_res['acc']:.4f}")
    print(f"Precision (macro): {test_res['precision']:.4f}")
    print(f"Recall (macro): {test_res['recall']:.4f}")
    print(f"F1 (macro): {test_res['f1']:.4f}")
    if test_res["roc_auc"] is not None:
        print(f"ROC AUC: {test_res['roc_auc']:.4f}")

    # Confusion matrix plot
    import matplotlib.pyplot as plt
    import seaborn as sns

    # --- Confusion Matrix ---
    cm = test_res["cm"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix on Test Set")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()

    # --- Training Curves ---
    plt.figure(figsize=(8, 4))
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_f1"], label="val_f1")
    plt.xlabel("Epoch")
    plt.legend()
    plt.title("Training history")
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=300)
    plt.close()

    # Save model and scaler
    out_dir = "koi_model_out"
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print("model saved")
    import joblib
    joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(out_dir, "feature_names.pkl"))
    joblib.dump(class_names, os.path.join(out_dir, "class_names.pkl"))
    print(f"Saved model + artifacts to {out_dir}")

# if __name__ == "__main__":
#     import argparse
#     parser = argparse.ArgumentParser(description="Train PyTorch model on koi.csv")
#     parser.add_argument("--csv", type=str, required=True, help="Path to koi.csv")
#     args = parser.parse_args()
#     main(args.csv)
