"""Train and export the 2-stage hierarchical facial expression model.

Stage 1: smile vs non-smile (MLP (128, 64) on 22 scaled geometric features)
Stage 2: sad vs neutral specialist (MLP (128, 64) on 22 scaled geometric features)
Inference combines Stage 1 and Stage 2 using soft probabilities.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path(__file__).resolve().parent
DATA_CSV = MODEL_DIR / "data" / "geometric_features_rafdb.csv"
ARTIFACT_PATH = MODEL_DIR.parent / "models" / "fer_2stage.joblib"

META_COLS = {
    "image_path", "source", "subject_id", "label",
    "face_found", "n_faces", "iod_px", "error",
}


def predict_hierarchical_soft(stage1_clf, stage2_clf, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combine Stage 1 P(smile) with Stage 2 P(sad|non-smile), P(neutral|non-smile)."""
    p_s1 = stage1_clf.predict_proba(X)
    smile_idx = list(stage1_clf.classes_).index(1)
    p_smile = p_s1[:, smile_idx]
    p_non_smile = 1.0 - p_smile

    p_s2 = stage2_clf.predict_proba(X)
    s2_classes = list(stage2_clf.classes_)
    p_sad_cond = p_s2[:, s2_classes.index("sad")]
    p_neut_cond = p_s2[:, s2_classes.index("neutral")]

    probs = np.column_stack([
        p_non_smile * p_neut_cond,
        p_non_smile * p_sad_cond,
        p_smile,
    ])
    class_names = np.array(["neutral", "sad", "smile"])
    preds = class_names[np.argmax(probs, axis=1)]
    return preds, probs


def main() -> None:
    df = pd.read_csv(DATA_CSV)
    feature_cols = [c for c in df.columns if c not in META_COLS]
    df = df.dropna(subset=feature_cols).reset_index(drop=True)

    X = df[feature_cols].to_numpy(dtype=float)
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Stage 1: smile (1) vs non-smile (0)
    y_train_s1 = (y_train == "smile").astype(int)
    stage1 = MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42
    )
    stage1.fit(X_train_s, y_train_s1)

    # Stage 2: sad vs neutral specialist
    ns_mask = y_train != "smile"
    stage2 = MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42
    )
    stage2.fit(X_train_s[ns_mask], y_train[ns_mask])

    # Evaluate on held-out 20% test split
    y_pred, _ = predict_hierarchical_soft(stage1, stage2, X_test_s)
    acc = accuracy_score(y_test, y_pred)
    mf1 = f1_score(y_test, y_pred, average="macro")
    print(f"2-Stage Soft MLP Test Accuracy: {acc:.4f} | Macro F1: {mf1:.4f}")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion Matrix (neutral, sad, smile):")
    print(confusion_matrix(y_test, y_pred, labels=["neutral", "sad", "smile"]))

    # Refit on 100% of data for deployment
    full_scaler = StandardScaler().fit(X)
    X_s = full_scaler.transform(X)
    stage1 = MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42
    ).fit(X_s, (y == "smile").astype(int))
    full_ns_mask = y != "smile"
    stage2 = MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42
    ).fit(X_s[full_ns_mask], y[full_ns_mask])

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_label": "Best geometric",
        "mode": "best_geometric",
        "scaler": full_scaler,
        "stage1": stage1,
        "stage2": stage2,
        "feature_cols": feature_cols,
        "classes": ["neutral", "sad", "smile"],
        "test_accuracy": float(acc),
        "test_macro_f1": float(mf1),
    }
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)
    print(f"\nSaved deployment bundle to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
