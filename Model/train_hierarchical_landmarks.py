"""Train and evaluate 2-stage hierarchical facial expression models on landmarks and combined features."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
LM_META_COLS = {
    "image_path", "label", "face_found", "subject_id",
    "source", "n_faces", "iod_px", "error", "n_landmarks",
    "pose_x", "pose_y", "pose_z",
}
GEO_META_COLS = {
    "image_path", "label", "face_found", "subject_id",
    "source", "n_faces", "iod_px", "error",
}
MODEL_NAMES = ("DecisionTree", "RandomForest", "LogisticRegression", "KNN", "SVC")
CLASS_ORDER = ("neutral", "sad", "smile")

PARAM_GRIDS = {
    "DecisionTree": {
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "criterion": ["gini", "entropy"],
    },
    "RandomForest": {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    },
    "LogisticRegression": {
        "C": [0.01, 0.1, 1, 10, 100],
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "SVC": {
        "C": [0.1, 1, 3, 10, 50],
        "gamma": ["scale", "auto"],
    },
}


def align_landmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Translate, rotate, and scale all 478 landmarks using outer eye corners (33, 263)."""
    out = df.copy()
    x_cols = [f"x_{i}" for i in range(478)]
    y_cols = [f"y_{i}" for i in range(478)]
    X = out[x_cols].to_numpy()
    Y = out[y_cols].to_numpy()
    cx = (X[:, 33] + X[:, 263]) / 2.0
    cy = (Y[:, 33] + Y[:, 263]) / 2.0
    X = X - cx[:, None]
    Y = Y - cy[:, None]
    dx = X[:, 263] - X[:, 33]
    dy = Y[:, 263] - Y[:, 33]
    d = np.sqrt(dx**2 + dy**2)
    cos = dx / d
    sin = dy / d
    out[x_cols] = (X * cos[:, None] + Y * sin[:, None]) / d[:, None]
    out[y_cols] = (-X * sin[:, None] + Y * cos[:, None]) / d[:, None]
    return out


def build_estimator(model_name: str, params: dict | None = None, probability: bool = False, random_state: int = 42):
    """Instantiate one of the five supported classifiers with optional hyperparameters."""
    kw = dict(params or {})
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(random_state=random_state, **kw)
    if model_name == "RandomForest":
        return RandomForestClassifier(random_state=random_state, n_jobs=-1, **kw)
    if model_name == "LogisticRegression":
        return LogisticRegression(solver="lbfgs", max_iter=2000, random_state=random_state, **kw)
    if model_name == "KNN":
        return KNeighborsClassifier(n_jobs=-1, **kw)
    if model_name == "SVC":
        return SVC(kernel="rbf", probability=probability, random_state=random_state, **kw)
    raise ValueError(f"Unsupported model: {model_name}")


def tune_estimator(model_name: str, X_train: np.ndarray, y_train: np.ndarray, cv_folds: int = 5, random_state: int = 42) -> dict:
    """Tune hyperparameters with StratifiedKFold GridSearchCV optimizing macro F1."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    grid = GridSearchCV(
        build_estimator(model_name, probability=False, random_state=random_state),
        PARAM_GRIDS[model_name],
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    print(f"  [{model_name}] best={grid.best_params_} | cv_f1={grid.best_score_:.4f}")
    return grid.best_params_


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute overall macro metrics and per-class recall for neutral, sad, and smile."""
    per_class = recall_score(y_true, y_pred, labels=list(CLASS_ORDER), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "neutral_recall": float(per_class[0]),
        "sad_recall": float(per_class[1]),
        "smile_recall": float(per_class[2]),
    }


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], title: str, save_path: Path) -> dict:
    """Plot and save a confusion matrix figure with summary metrics matching project style."""
    metrics = compute_metrics(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6.8))
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(title)
    report_text = (
        f"Accuracy  : {metrics['accuracy']:.4f}\n"
        f"Precision : {metrics['precision']:.4f}\n"
        f"Recall    : {metrics['recall']:.4f}\n"
        f"F1-score  : {metrics['f1_macro']:.4f}"
    )
    fig.text(
        0.5, 0.02, report_text,
        ha="center", va="bottom",
        fontsize=11, family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="gray"),
    )
    plt.subplots_adjust(bottom=0.24)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved figure -> {save_path} | Acc={metrics['accuracy']:.4f} F1={metrics['f1_macro']:.4f}")
    return metrics


def predict_hierarchical_soft(stage1_clf, stage2_clf, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combine Stage 1 P(smile) with Stage 2 P(sad|non-smile) and P(neutral|non-smile)."""
    p_s1 = stage1_clf.predict_proba(X)
    p_smile = p_s1[:, list(stage1_clf.classes_).index(1)]
    p_non_smile = 1.0 - p_smile

    p_s2 = stage2_clf.predict_proba(X)
    s2_classes = list(stage2_clf.classes_)
    p_neut_cond = p_s2[:, s2_classes.index("neutral")]
    p_sad_cond = p_s2[:, s2_classes.index("sad")]

    probs = np.column_stack([p_non_smile * p_neut_cond, p_non_smile * p_sad_cond, p_smile])
    preds = np.array(CLASS_ORDER)[np.argmax(probs, axis=1)]
    return preds, probs


def train_and_eval_2stage(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
    title_suffix: str = "",
    random_state: int = 42,
) -> tuple[dict, object, object, dict]:
    """Tune, train, and evaluate a 2-stage soft hierarchical model and save its confusion matrix."""
    y_train_s1 = (y_train == "smile").astype(int)
    params_s1 = tune_estimator(model_name, X_train, y_train_s1, random_state=random_state)
    stage1 = build_estimator(model_name, params_s1, probability=True, random_state=random_state)
    stage1.fit(X_train, y_train_s1)

    ns_mask = y_train != "smile"
    X_train_s2, y_train_s2 = X_train[ns_mask], y_train[ns_mask]
    params_s2 = tune_estimator(model_name, X_train_s2, y_train_s2, random_state=random_state)
    stage2 = build_estimator(model_name, params_s2, probability=True, random_state=random_state)
    stage2.fit(X_train_s2, y_train_s2)

    y_pred, _ = predict_hierarchical_soft(stage1, stage2, X_test)
    title = f"Confusion Matrix — {model_name} 2-Stage{title_suffix}"
    metrics = save_confusion_matrix(y_test, y_pred, list(CLASS_ORDER), title, out_dir / f"{model_name}.png")
    best_params = {"stage1": params_s1, "stage2": params_s2}
    return metrics, stage1, stage2, best_params


def main() -> None:
    """Run 2-stage hierarchical evaluation standalone on aligned RAF-DB landmarks."""
    df = pd.read_csv(ROOT_DIR / "Model" / "data" / "landmark_features_rafdb.csv")
    feat_cols = [c for c in df.columns if c not in LM_META_COLS]
    df = df.dropna(subset=feat_cols).reset_index(drop=True)
    df = align_landmarks(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df[feat_cols].to_numpy(dtype=float),
        df["label"].to_numpy(),
        test_size=0.2,
        random_state=42,
        stratify=df["label"].to_numpy(),
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)
    out_dir = ROOT_DIR / "Result" / "ConfusionMatricesLandmarks_rafdb" / "2stage"

    for name in MODEL_NAMES:
        Xtr, Xte = (X_train, X_test) if name in ("DecisionTree", "RandomForest") else (X_train_s, X_test_s)
        train_and_eval_2stage(name, Xtr, y_train, Xte, y_test, out_dir)


if __name__ == "__main__":
    main()
