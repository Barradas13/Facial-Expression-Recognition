"""Train and export the 'Overall best' facial expression model (19 + 90).

Features:
    - 19 pruned geometric features (excluding face_width, nose_to_mouth_corner_right, mar)
    - 90 PCA components of roll-aligned 468 FaceMesh landmarks
Classifier:
    - 1-Stage SVC (kernel='rbf', C=2.0) with StandardScaler
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_DIR = Path(__file__).resolve().parent
GEO_CSV = MODEL_DIR / "data" / "geometric_features_rafdb.csv"
LM_CSV = MODEL_DIR / "data" / "landmark_features_rafdb.csv"
ARTIFACT_PATH = MODEL_DIR.parent / "models" / "overall_best.joblib"

META_COLS = {
    "image_path", "source", "subject_id", "label",
    "face_found", "n_faces", "iod_px", "error",
}
DROPPED_GEOM = {"face_width", "nose_to_mouth_corner_right", "mar"}


def align_landmarks_468(lm_df: pd.DataFrame) -> np.ndarray:
    """Center, roll-align, and scale 468 landmarks using outer eye corners (33, 263)."""
    x_cols = [f"x_{i}" for i in range(468)]
    y_cols = [f"y_{i}" for i in range(468)]
    X = lm_df[x_cols].to_numpy(dtype=float)
    Y = lm_df[y_cols].to_numpy(dtype=float)

    cx = (X[:, 33] + X[:, 263]) / 2.0
    cy = (Y[:, 33] + Y[:, 263]) / 2.0
    X = X - cx[:, None]
    Y = Y - cy[:, None]

    dx = X[:, 263] - X[:, 33]
    dy = Y[:, 263] - Y[:, 33]
    d = np.sqrt(dx ** 2 + dy ** 2)
    d = np.where(d > 0, d, 1.0)
    cos = dx / d
    sin = dy / d

    X_rot = (X * cos[:, None] + Y * sin[:, None]) / d[:, None]
    Y_rot = (-X * sin[:, None] + Y * cos[:, None]) / d[:, None]
    return np.hstack([X_rot, Y_rot])


def fit_pipeline(X_g: np.ndarray, X_lm: np.ndarray, y: np.ndarray):
    """Fit scalers, PCA(90), and SVC(C=2.0) on training arrays."""
    sc_geom = StandardScaler().fit(X_g)
    sc_lm = StandardScaler().fit(X_lm)
    pca = PCA(n_components=90, random_state=42).fit(sc_lm.transform(X_lm))

    X_comb = np.hstack([sc_geom.transform(X_g), pca.transform(sc_lm.transform(X_lm))])
    sc_comb = StandardScaler().fit(X_comb)
    svc = SVC(C=2.0, kernel="rbf", probability=True, random_state=42)
    svc.fit(sc_comb.transform(X_comb), y)
    return sc_geom, sc_lm, pca, sc_comb, svc


def transform_features(X_g: np.ndarray, X_lm: np.ndarray, sc_geom, sc_lm, pca, sc_comb) -> np.ndarray:
    X_comb = np.hstack([sc_geom.transform(X_g), pca.transform(sc_lm.transform(X_lm))])
    return sc_comb.transform(X_comb)


def main() -> None:
    geo_df = pd.read_csv(GEO_CSV)
    lm_df = pd.read_csv(LM_CSV)

    geom_cols = [c for c in geo_df.columns if c not in META_COLS and c not in DROPPED_GEOM]
    valid_mask = ~geo_df[geom_cols].isna().any(axis=1)
    geo_df = geo_df.loc[valid_mask].reset_index(drop=True)
    lm_df = lm_df.loc[valid_mask].reset_index(drop=True)

    X_g = geo_df[geom_cols].to_numpy(dtype=float)
    X_lm = align_landmarks_468(lm_df)
    y = geo_df["label"].to_numpy()

    idx = np.arange(len(y))
    idx_tr, idx_te, y_tr, y_te = train_test_split(idx, y, test_size=0.2, random_state=42, stratify=y)

    sc_g, sc_lm, pca, sc_c, svc = fit_pipeline(X_g[idx_tr], X_lm[idx_tr], y_tr)
    X_te_in = transform_features(X_g[idx_te], X_lm[idx_te], sc_g, sc_lm, pca, sc_c)
    y_pred = svc.predict(X_te_in)

    acc = accuracy_score(y_te, y_pred)
    mf1 = f1_score(y_te, y_pred, average="macro")
    print(f"Overall Best (19 + 90 SVC) Test Accuracy: {acc:.4f} | Macro F1: {mf1:.4f}")
    print(classification_report(y_te, y_pred, digits=4))
    print("Confusion Matrix (neutral, sad, smile):")
    print(confusion_matrix(y_te, y_pred, labels=["neutral", "sad", "smile"]))

    # Refit on 100% of data for deployment
    sc_g_f, sc_lm_f, pca_f, sc_c_f, svc_f = fit_pipeline(X_g, X_lm, y)
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_label": "Overall best",
        "mode": "overall_best",
        "geom_cols": geom_cols,
        "sc_geom": sc_g_f,
        "sc_lm": sc_lm_f,
        "pca": pca_f,
        "sc_comb": sc_c_f,
        "svc": svc_f,
        "classes": list(svc_f.classes_),
        "test_accuracy": float(acc),
        "test_macro_f1": float(mf1),
    }
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)
    print(f"\nSaved 'Overall best' bundle to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
