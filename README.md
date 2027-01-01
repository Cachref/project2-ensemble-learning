# Project 2: Ensemble Learning and Intelligent Classification (diabetes, D8-D11)

Reference paper: Mahajan et al. (2024), "A comparative evaluation of machine learning
ensemble approaches for disease prediction using multiple datasets",
Health and Technology 14:597-613, doi:10.1007/s12553-024-00835-w.

## Contents
- `Project2_Week12_Notebook_fixed.ipynb`: final code (data, models, experiments, XAI, bandit)
- `Project2_Week11_Notebook.ipynb`: first baseline
- `data_raw/`: the four datasets (D8-D11)
- `paper/`: published numbers used for comparison
- `results/`, `figures/`: saved outputs

## How to run
    pip install -r requirements.txt
    jupyter notebook Project2_Week12_Notebook_fixed.ipynb

Run the cells from top to bottom, from the project folder. By default, saved results are
reused. Set RUN_EXPERIMENTS, RUN_ANN_OPT, RUN_ANN_V2 or RUN_WEEK12 to True to recompute.
Sections 13-21 also reuse saved files when they exist.

## Protocol
- Raw and de-duplicated versions of the data; de-duplicated is the reference.
- Stratified 5-fold cross-validation, 3 repeats, seed 42 (some analyses use one repeat;
  extra checks use seeds 123 and 2024).
- Preprocessing is fitted on training folds only.

## Assumptions (not specified in the paper)
- The 15 paper variants use fixed settings, not grid search.
- Dagging and LogitBoost are our own implementations.
- D9 impossible zeros are treated as missing for the optimised ANNs and tuned trees,
  but not for the 15 paper variants.
- D10: one unlabelled row is dropped.

## Limitations
Four datasets only, overlapping folds (p-values are indicative), stacking not tuned,
no external validation. Results can vary slightly with the number of numerical threads.

## Versions
`requirements.txt` lists the environment of the final notebook run. Some saved Week 11
results were produced with scikit-learn 1.9.1, so recomputed values may differ slightly.
