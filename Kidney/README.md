# Kidney prediction experiments • Week 12

Open Kidney_Week12_Results.html to present the completed experiments. The editable report is Kidney_Week12_Draft.docx. Use the Tunisian Arabic speaker notes in the final section of the HTML for rehearsal.

## Re-run from this folder (Python 3.12)

    python -m pip install -r requirements.txt
    python src/experiment.py
    python src/present.py

Four parallel workers train the models. To limit numerical-library threads on Linux/macOS, prefix the experiment command with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. The source CSVs in data_raw/ came from the Week 11 project. week11_reference.csv contains the original fold-level comparators. Dataset and model choices are documented in the report. Rendered figures and numerical results are in results/. The results page embeds all plots for offline use.

## Files to inspect

- folds.csv contains one row per dataset view, outer split, condition and model. Five folds per repeat, three repeats. Fold numbering starts at 0.
- tuning.csv records the winning inner-grid setting, inner ROC-AUC and convergence warnings for each outer fit.
- predictions.csv holds out-of-fold probabilities with original row indices for reproducibility. Row indices are excluded from model inputs.
- xai.csv holds held-out permutation importance for the tuned Extra Trees model.
- paired_week11.csv contains matching Week 11 and Week 12 fold scores. Model configurations differ between weeks, so the comparison includes both hyperparameter and implementation changes.
- summary.csv contains unweighted fold means. Repeated folds reuse patients. D12 and D13 appear to describe the same cohort.
