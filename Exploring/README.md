# Explore Stage (`Exploring/`)

`explore_fer.ipynb` is the OSEMN *Explore* stage: it only reads the CSVs written by
Obtain (`manifest_rafdb.csv`, `rejected_images_rafdb.csv`, `geometric_features_rafdb.csv`,
`landmark_features_rafdb.csv`, `landmark_index.csv`) from `../data` and turns them into
diagnostic plots saved at 300 dpi in `../data/figures/`.

No images, no MediaPipe, no OpenCV — the only imports are `numpy`, `pandas`,
`matplotlib` and `pathlib`.

## Environment (Poetry)

Python **3.12** (same as the `Obtain` stage and the notebook's kernel).

```powershell
cd Exploring
poetry install                     # runtime deps + dev group (ipykernel, nbconvert)
poetry run python -m ipykernel install --user --name exploring-fer-py3.12 --display-name "Python 3.12 (Exploring FER)"
```

Then in VS Code / Jupyter pick the kernel **Python 3.12 (Exploring FER)**, or select the
interpreter returned by `poetry env info -p`.

## Run

```powershell
# interactively
poetry run jupyter notebook explore_fer.ipynb

# headless (figures are rewritten in ../data/figures)
poetry run jupyter nbconvert --to notebook --execute --inplace explore_fer.ipynb
```

Before running, make sure the Obtain outputs exist in `Exploring/../data` (run
`Obtain/obtain_fer.ipynb` first, or point `OUTPUTS_DIR` — cell 0 — at its `output_dir`).
