"""Run systematic RAF-DB feature & 2-stage experiments and save only the top-3 models."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pca import pca
from train_hierarchical_landmarks import (
    CLASS_ORDER,
    GEO_META_COLS,
    LM_META_COLS,
    MODEL_NAMES,
    ROOT_DIR,
    align_landmarks,
    build_estimator,
    save_confusion_matrix,
    train_and_eval_2stage,
    tune_estimator,
)

GEO_PATH = ROOT_DIR / "Model" / "data" / "geometric_features_rafdb.csv"
LM_PATH = ROOT_DIR / "Model" / "data" / "landmark_features_rafdb.csv"
RESULT_DIR = ROOT_DIR / "Result"
BEST_MODELS_DIR = ROOT_DIR / "models" / "best"
PCA_KS = (30, 60, 100, 150, 250)


def load_merged_rafdb() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load, merge, clean, and roll-align the RAF-DB landmark and geometric tables."""
    df_geo = pd.read_csv(GEO_PATH)
    df_lm = pd.read_csv(LM_PATH)
    geo_cols = [c for c in df_geo.columns if c not in GEO_META_COLS]
    lm_cols = [c for c in df_lm.columns if c not in LM_META_COLS]
    df = df_lm[["image_path", "label"] + lm_cols].merge(
        df_geo[["image_path"] + geo_cols], on="image_path"
    )
    df = df.dropna(subset=lm_cols + geo_cols).reset_index(drop=True)
    df[lm_cols] = align_landmarks(df[lm_cols])
    return df, lm_cols, geo_cols


def combine_scaled(X_lm_part: np.ndarray, X_geo_s: np.ndarray) -> np.ndarray:
    """Concatenate landmark/PCA features and geometric features with equal block variance scaling."""
    return np.hstack([
        X_lm_part / np.sqrt(X_lm_part.shape[1]),
        X_geo_s / np.sqrt(X_geo_s.shape[1]),
    ])


def train_and_eval_single(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
    title_suffix: str,
) -> tuple[dict, object, dict]:
    """Tune, train, and evaluate a single-stage 3-class classifier and save its figure."""
    best_params = tune_estimator(model_name, X_train, y_train, random_state=42)
    clf = build_estimator(model_name, best_params, probability=False, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    title = f"Confusion Matrix — {model_name}{title_suffix}"
    metrics = save_confusion_matrix(y_test, y_pred, list(CLASS_ORDER), title, out_dir / f"{model_name}.png")
    return metrics, clf, best_params


def update_top_k(top_list: list[dict], candidate: dict, k: int = 3) -> list[dict]:
    """Insert a candidate result and retain only the top-k entries by Macro F1 then accuracy."""
    top_list.append(candidate)
    top_list.sort(key=lambda r: (r["metrics"]["f1_macro"], r["metrics"]["accuracy"]), reverse=True)
    return top_list[:k]


def make_record(experiment: str, model_name: str, metrics: dict, best_params: dict, fig_path: Path) -> dict:
    """Build a flat summary row dictionary for CSV export."""
    return {
        "experiment": experiment,
        "model": model_name,
        "accuracy": round(metrics["accuracy"], 6),
        "precision": round(metrics["precision"], 6),
        "recall": round(metrics["recall"], 6),
        "f1_macro": round(metrics["f1_macro"], 6),
        "neutral_recall": round(metrics["neutral_recall"], 6),
        "sad_recall": round(metrics["sad_recall"], 6),
        "smile_recall": round(metrics["smile_recall"], 6),
        "best_params": json.dumps(best_params, sort_keys=True),
        "figure_path": str(fig_path.relative_to(ROOT_DIR)),
    }


def main() -> None:
    """Execute experiment groups B, C2, C3a, C3b on RAF-DB and persist summary and top-3 models."""
    df, lm_cols, geo_cols = load_merged_rafdb()
    all_cols = lm_cols + geo_cols
    X_train_df, X_test_df, y_train_s, y_test_s = train_test_split(
        df[all_cols], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    y_train, y_test = y_train_s.to_numpy(), y_test_s.to_numpy()
    print(f"Dataset merged: {df.shape} | Train: {len(y_train)} | Test: {len(y_test)}")

    X_train_lm_raw = X_train_df[lm_cols].to_numpy(dtype=float)
    X_test_lm_raw = X_test_df[lm_cols].to_numpy(dtype=float)
    scaler_lm = StandardScaler().fit(X_train_lm_raw)
    X_train_s_lm = scaler_lm.transform(X_train_lm_raw)
    X_test_s_lm = scaler_lm.transform(X_test_lm_raw)

    scaler_geo = StandardScaler().fit(X_train_df[geo_cols].to_numpy(dtype=float))
    X_train_s_geo = scaler_geo.transform(X_train_df[geo_cols].to_numpy(dtype=float))
    X_test_s_geo = scaler_geo.transform(X_test_df[geo_cols].to_numpy(dtype=float))

    records: list[dict] = []
    top3: list[dict] = []

    # Group B: PCA k sweep + 22 geometric features (single-stage)
    best_b_f1 = -1.0
    best_k = PCA_KS[0]
    best_pca_res = None
    for k in PCA_KS:
        exp_name = f"Combined_PCA_k{k}"
        out_dir = RESULT_DIR / "ConfusionMatricesCombined" / f"PCA_k{k}"
        print(f"\n=== Group B: {exp_name} ===")
        pca_res = pca(X_train_s_lm, n_components=k, property_axis=1)
        X_train_comb = combine_scaled(pca_res.projected_data, X_train_s_geo)
        X_test_comb = combine_scaled(pca_res.transform(X_test_s_lm), X_test_s_geo)

        for name in MODEL_NAMES:
            metrics, clf, params = train_and_eval_single(
                name, X_train_comb, y_train, X_test_comb, y_test, out_dir, f" (PCA k={k} + Geo)"
            )
            records.append(make_record(exp_name, name, metrics, params, out_dir / f"{name}.png"))
            top3 = update_top_k(top3, {
                "experiment": exp_name,
                "model": name,
                "metrics": metrics,
                "bundle": {
                    "mode": "single",
                    "feature_type": f"combined_pca_k{k}",
                    "model": clf,
                    "scaler_lm": scaler_lm,
                    "scaler_geo": scaler_geo,
                    "pca_result": pca_res,
                    "lm_feature_cols": lm_cols,
                    "geo_feature_cols": geo_cols,
                    "classes": list(clf.classes_),
                    "metrics": metrics,
                    "best_params": params,
                },
            })
            if metrics["f1_macro"] > best_b_f1:
                best_b_f1 = metrics["f1_macro"]
                best_k = k
                best_pca_res = pca_res

    # Group C2: 2-Stage on aligned landmarks (RAF-DB)
    exp_name = "Landmarks_2stage"
    out_dir = RESULT_DIR / "ConfusionMatricesLandmarks_rafdb" / "2stage"
    print(f"\n=== Group C2: {exp_name} ===")
    for name in MODEL_NAMES:
        is_tree = name in ("DecisionTree", "RandomForest")
        Xtr, Xte = (X_train_lm_raw, X_test_lm_raw) if is_tree else (X_train_s_lm, X_test_s_lm)
        metrics, s1, s2, params = train_and_eval_2stage(
            name, Xtr, y_train, Xte, y_test, out_dir, " (Landmarks)"
        )
        records.append(make_record(exp_name, name, metrics, params, out_dir / f"{name}.png"))
        top3 = update_top_k(top3, {
            "experiment": exp_name,
            "model": name,
            "metrics": metrics,
            "bundle": {
                "mode": "2stage",
                "feature_type": "aligned_landmarks",
                "stage1": s1,
                "stage2": s2,
                "scaler_lm": None if is_tree else scaler_lm,
                "scaler_geo": None,
                "pca_result": None,
                "lm_feature_cols": lm_cols,
                "geo_feature_cols": [],
                "classes": list(CLASS_ORDER),
                "metrics": metrics,
                "best_params": params,
            },
        })

    # Group C3a: 2-Stage Combined with best PCA k + 22 geometric features
    exp_name = f"Combined_2stage_PCA_k{best_k}"
    out_dir = RESULT_DIR / "ConfusionMatricesCombined" / f"2stage_PCA_k{best_k}"
    print(f"\n=== Group C3a: {exp_name} (best_k={best_k}) ===")
    X_train_best_pca = combine_scaled(best_pca_res.projected_data, X_train_s_geo)
    X_test_best_pca = combine_scaled(best_pca_res.transform(X_test_s_lm), X_test_s_geo)
    for name in MODEL_NAMES:
        metrics, s1, s2, params = train_and_eval_2stage(
            name, X_train_best_pca, y_train, X_test_best_pca, y_test, out_dir, f" (PCA k={best_k} + Geo)"
        )
        records.append(make_record(exp_name, name, metrics, params, out_dir / f"{name}.png"))
        top3 = update_top_k(top3, {
            "experiment": exp_name,
            "model": name,
            "metrics": metrics,
            "bundle": {
                "mode": "2stage",
                "feature_type": f"combined_pca_k{best_k}",
                "stage1": s1,
                "stage2": s2,
                "scaler_lm": scaler_lm,
                "scaler_geo": scaler_geo,
                "pca_result": best_pca_res,
                "lm_feature_cols": lm_cols,
                "geo_feature_cols": geo_cols,
                "classes": list(CLASS_ORDER),
                "metrics": metrics,
                "best_params": params,
            },
        })

    # Group C3b: 2-Stage Full Combined (956 aligned landmarks + 22 geometric, no PCA)
    exp_name = "Combined_2stage_Full"
    out_dir = RESULT_DIR / "ConfusionMatricesCombined" / "2stage"
    print(f"\n=== Group C3b: {exp_name} ===")
    X_train_full = combine_scaled(X_train_s_lm, X_train_s_geo)
    X_test_full = combine_scaled(X_test_s_lm, X_test_s_geo)
    for name in MODEL_NAMES:
        metrics, s1, s2, params = train_and_eval_2stage(
            name, X_train_full, y_train, X_test_full, y_test, out_dir, " (Full Combined)"
        )
        records.append(make_record(exp_name, name, metrics, params, out_dir / f"{name}.png"))
        top3 = update_top_k(top3, {
            "experiment": exp_name,
            "model": name,
            "metrics": metrics,
            "bundle": {
                "mode": "2stage",
                "feature_type": "combined_full",
                "stage1": s1,
                "stage2": s2,
                "scaler_lm": scaler_lm,
                "scaler_geo": scaler_geo,
                "pca_result": None,
                "lm_feature_cols": lm_cols,
                "geo_feature_cols": geo_cols,
                "classes": list(CLASS_ORDER),
                "metrics": metrics,
                "best_params": params,
            },
        })

    summary_df = pd.DataFrame(records).sort_values(["f1_macro", "accuracy"], ascending=False).reset_index(drop=True)
    summary_path = RESULT_DIR / "experiment_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved experiment summary -> {summary_path}")

    if BEST_MODELS_DIR.exists():
        for old in BEST_MODELS_DIR.glob("*.joblib"):
            old.unlink()
    BEST_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for rank, item in enumerate(top3, start=1):
        out_model = BEST_MODELS_DIR / f"top{rank}_{item['experiment']}_{item['model']}.joblib"
        joblib.dump(item["bundle"], out_model, compress=3)
        print(f"Saved Top-{rank} model -> {out_model} (F1={item['metrics']['f1_macro']:.4f}, Acc={item['metrics']['accuracy']:.4f})")

    print("\n=== LEADERBOARD (Top 15 by Macro F1) ===")
    cols = ["experiment", "model", "f1_macro", "accuracy", "sad_recall", "neutral_recall", "smile_recall"]
    print(summary_df[cols].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
