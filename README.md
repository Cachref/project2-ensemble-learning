# Project 2: Ensemble Learning and Intelligent Classification

Reproduction and extension of Mahajan et al. (2024), "A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets", *Health and Technology* 14:597–613, [doi:10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w).

We study reproducibility, ensemble methods, neural networks, robustness, explainability and, as an optional extension, bandit-based model selection.

## Structure

Each member works on a separate branch and folder.

| Folder | Diseases | Datasets | Member |
|---|---|---|---|
| `diabetes/` | Diabetes | D8–D11 | Achref |
| `heart/` | Heart disease | D1–D4 | Yassine |
| `liver/` | Liver disease | D5–D7 | Hachem |
| `kidney/` | Kidney disease | D12–D14 | Ahmed |

Each folder contains its notebook(s), `README.md`, `requirements.txt` and its data or download instructions.

## Installation

```bash
git clone https://github.com/Cachref/project2-ensemble-learning.git
cd project2-ensemble-learning
python -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows
# source .venv/bin/activate        # Linux or macOS
```

Dependencies differ between parts, so use a separate environment for each one if needed.

## Running a part

```bash
cd diabetes                        # or heart, liver, kidney
pip install -r requirements.txt
jupyter notebook
```

Open the notebook in that folder and run the cells from top to bottom. See the folder's README for settings and details.

For diabetes, open `Achref_Diabetes_Notebook.ipynb` (Python 3.13.12). Saved results are reused by default; set the `RUN_*` switches to `True` to recompute.

## Reproducibility

- Preprocessing is fitted on training data only.
- Validation schemes differ between parts; each folder states its own protocol and seeds.
- Diabetes uses stratified 5-fold cross-validation with 3 repeats and seed 42.
- Small numerical differences can occur between library versions and thread counts.

## Diabetes data sources

- D8: [Early Stage Diabetes Risk Prediction (UCI)](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset)
- D9: [Diabetes (Kaggle)](https://www.kaggle.com/abdallamahgoub/diabetes)
- D10: [Diabetes Dataset 2019 (Kaggle)](https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019)
- D11: Diabetic Retinopathy Debrecen (UCI Machine Learning Repository)
