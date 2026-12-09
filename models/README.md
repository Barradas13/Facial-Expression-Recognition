# Exported Models (`models/`)

| Artifact | Label | Training Script | Dataset | Features | Algorithm | Test Acc | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `overall_best.joblib` | **Overall best** | `Model/train_overall_best.py` | RAF-DB (`10,129`) | **19** pruned geom + **90** PCA roll-aligned landmarks | 1-Stage `SVC (RBF, C=2.0)` + `StandardScaler` | **0.7917** | **0.7416** |
| `fer_2stage.joblib` | **Best geometric** | `Model/train_hierarchical.py` | RAF-DB (`10,129`) | **22** geometric features only (`22+0`) | 2-Stage Soft `MLP (128, 64)` + `StandardScaler` | **0.7493** | **0.6841** |
| `combined+pca/SVC.pkl` | Combined+PCA SVC | `Model/Combined.py` | RAF-DB (`10,129`) | Geometric + PCA landmarks | `SVC` | — | — |
| `combined+pca/LogisticRegression.pkl` | Combined+PCA LR | `Model/Combined.py` | RAF-DB (`10,129`) | Geometric + PCA landmarks | `LogisticRegression` | — | — |
| `randomforest_model.pkl` | Baseline Geom RF | `Model/ModelGeometrics.py` | Kaggle (`3,989`) | 12 geometric features | 1-Stage `RandomForest` | 0.6742 | 0.6445 |
