import os
import torch
import pandas as pd
import numpy as np
import joblib
from .model import SimpleNet  # same as in koi_predict.py

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_COL = "koi_pdisposition"
ID_COLS = ["kepid", "kepoi_name", "kepler_name", "koi_tce_delivname", 'koi_disposition']


def evaluate_csv(csv_path: str, model_dir: str = "koi_model_out", save_dir: str = "results"):
    """
    Evaluates a CSV using the trained KOI model and saves predictions as a new CSV file.

    Args:
        csv_path (str): Path to the input CSV file.
        model_dir (str): Folder containing model.pt, scaler.pkl, etc.
        save_dir (str): Folder where output will be saved.

    Returns:
        str: Path to the saved prediction CSV file.
    """

    # === Load trained model + artifacts ===
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))
    class_names = joblib.load(os.path.join(model_dir, "class_names.pkl"))

    n_features = len(feature_names)
    n_classes = len(class_names)

    model = SimpleNet(n_in=n_features, n_hidden=256, n_out=n_classes)
    model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # === Load CSV and preprocess ===
    df = pd.read_csv(csv_path)
    for c in ID_COLS:
        if c in df.columns:
            df = df.drop(columns=[c])

    if TARGET_COL in df.columns:
        df = df.drop(columns=[TARGET_COL])

    for f in feature_names:
        if f not in df.columns:
            df[f] = 0.0

    df = df[feature_names].fillna(df.median())

    # === Predict ===
    X_scaled = scaler.transform(df).astype(np.float32)
    X_tensor = torch.tensor(X_scaled).to(DEVICE)

    with torch.no_grad():
        outputs = model(X_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

    df_result = df.copy()
    df_result["pred_label"] = [class_names[i] for i in preds]
    for i, cname in enumerate(class_names):
        df_result[f"prob_{cname}"] = probs[:, i]

    # === Save output ===
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.basename(csv_path)
    out_path = os.path.join(save_dir, f"predicted_{base}")
    df_result.to_csv(out_path, index=False)

    print(f"✅ Predictions saved to: {out_path}")
    return out_path