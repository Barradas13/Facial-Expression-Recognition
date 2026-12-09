# Model Training & Inference (`Model/`)

## Exported Models & Scripts

| Label | Script | Output Artifact | Result Matrix | Dataset | Method & Features | Test Acc | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Overall best** | `train_overall_best.py` | `models/overall_best.joblib` | `Result/BestGeometric_and_OverallBest/Overall_best_19plus90_SVC.png` | RAF-DB (`10,129`) | **19** pruned geom + **90** PCA roll-aligned landmarks → 1-Stage `SVC (RBF, C=2.0)` | **0.7917** | **0.7416** |
| **Best geometric** | `train_hierarchical.py` | `models/fer_2stage.joblib` | `Result/BestGeometric_and_OverallBest/Best_geometric_2stage_MLP.png` | RAF-DB (`10,129`) | **22** geometric features (`22+0`) → 2-Stage Soft `MLP (128, 64)` (`smile` vs `non-smile` → `sad` vs `neutral`) | **0.7493** | **0.6841** |
| Baseline Geometric | `ModelGeometrics.py` | `models/randomforest_model.pkl` | `Model/ConfusionMatrices/*.png` | Kaggle (`3,989`) | 12 geometric features → `RF`, `LR`, `KNN`, `DT` | 0.6742 (RF) | 0.6445 (RF) |
| Combined + PCA | `Combined.py` | `models/combined+pca/*.pkl` | `Result/ConfusionMatricesCombined/` | RAF-DB (`10,129`) | Geometric + PCA landmarks → `SVC`, `LR`, `RF`, `KNN`, `DT` | — | — |
| Landmarks Only | `ModelLandmarks.py`, `ModelLandmarks_2model.py` | — | `Result/ConfusionMatricesLandmarks*/` | Kaggle / RAF-DB | 468/478 landmarks (raw, aligned, 2-stage) | — | — |

## Inference Wrapper (`fer_recognizer.py`)

```python
from fer_recognizer import FERModel

model = FERModel(model_name="overall_best")    # "Overall best" (19+90 SVC)
# or:
model = FERModel(model_name="best_geometric")  # "Best geometric" (22+0 2-Stage Soft MLP)

label = model.recognize(img)  # returns "smile", "neutral", or "sad" (or None)
```
