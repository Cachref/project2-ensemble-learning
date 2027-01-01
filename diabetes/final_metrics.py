# Run from the project folder: prints the metrics still missing from the report (de-duplicated data).
import pandas as pd
files = ["results/folds_ann_v2.csv", "results/w12b_folds_tuned_baselines.csv"]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df[df.version == "dedup"]
cols = ["accuracy", "precision", "recall", "f1", "auc", "auprc"]
print(df.groupby(["dataset", "model"])[cols].mean().round(3).to_string())
