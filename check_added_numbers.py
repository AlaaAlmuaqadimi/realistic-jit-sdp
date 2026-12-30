"""Recomputes the numbers that the review added to the paper from the CSV files of the replication package.
Run from the root of https://github.com/AlaaAlmuaqadimi/realistic-jit-sdp :  python check_added_numbers.py
Needs only pandas and scipy. P1 = random split, P3-G90 = realistic split."""
import pandas as pd
from scipy.stats import wilcoxon

MODELS = ["LR", "RF", "XGB"]
KEYS = ["dataset", "project", "model"]


def delta(a, b):
    a, b = a.to_numpy(), b.to_numpy()
    return ((a[:, None] > b).sum() - (a[:, None] < b).sum()) / (len(a) * len(b))


full = pd.concat([pd.read_csv("results/per_project_protocol.csv").assign(dataset="ApacheJIT"),
                  pd.read_csv("results_kamei/per_project_protocol.csv").assign(dataset="Kamei")])
cut = pd.read_csv("results_combined/incomplete_labels_splits.csv")

for name, d in (("FULL DATA", full), ("LAST TWO YEARS REMOVED", cut)):
    d = d[d.model.isin(MODELS)]
    print("\n" + name)
    for scope in ("All", "ApacheJIT", "Kamei"):
        x = d if scope == "All" else d[d.dataset == scope]
        for metric in ("pr_auc", "f1", "mcc", "roc_auc", "precision", "recall"):
            t = x.pivot_table(index=KEYS, columns="protocol", values=metric)
            a, b = t["P1"], t["P3-G90"]
            m = t.groupby(level=[0, 1]).mean()
            print(f"{scope:10}{metric:10} pairs={len(t)} median drop={(a - b).median():+.4f} "
                  f"p={wilcoxon(a, b, alternative='greater').pvalue:.5f} delta={delta(a, b):+.3f} | "
                  f"one value per project: p={wilcoxon(m['P1'], m['P3-G90'], alternative='greater').pvalue:.5f}")
