"""How much of the performance drop can come from incomplete labels? (analysis added for the journal revision)

A commit is labeled defect-inducing only after a later fix is traced back to it, so the most recent commits carry fewer defect
labels than they should. Two checks separate this effect from the effect of time order:

(a) P1, P2 and P3-G90 are repeated, with the settings of run_all.py, after removing the commits of the last 24 months of every project.
(b) The paired rolling windows saved by run_all.py are grouped by the time between the end of the test period and the last commit
    of the project.

    python incomplete_labels.py              # (a) and (b), about 12 minutes on 12 cores; run run_all.py for both datasets first
    python incomplete_labels.py --windows    # (b) only, printed and not saved

Writes results_combined/incomplete_labels_splits.csv (every run of (a)) and results_combined/incomplete_labels_tests.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from jitsdp import config as C  # noqa: E402
from jitsdp import data  # noqa: E402
from jitsdp.experiments import eval_split  # noqa: E402
from jitsdp.protocols import p1_random, p2_chrono, p3_latency  # noqa: E402
from jitsdp.stats import wilcoxon  # noqa: E402

OUT = ROOT / "results_combined"
MONTHS = 24                                       # length of the period that is removed in (a)
SETS = {"ApacheJIT": ("apachejit", "results"), "Kamei": ("kamei", "results_kamei")}
P3 = f"P3-G{C.DEFAULT_GAP}"
METRICS = ["pr_auc", "f1", "mcc", "pr_auc_lift"]


def one_project(project, g):
    combos = [(m, C.DEFAULT_STRATEGY) for m in C.MODELS]
    splits = [p1_random(g, s) for s in C.P1_SEEDS] + [p2_chrono(g), p3_latency(g, C.DEFAULT_GAP)]
    return [r for s in splits for r in eval_split(s, project, combos, n_jobs=2, baselines=False)[0]]


def shorter_histories(workers):
    out = []
    for name, (key, _) in SETS.items():
        C.use_dataset(key)
        df = data.load()
        kept = data.exclusion_table(df).query("retained").project.tolist()
        last = df.groupby(C.PROJECT)["date"].transform("max")
        cut = df[df[C.PROJECT].isin(kept) & (df["date"] <= last - pd.DateOffset(months=MONTHS))]
        ex = data.exclusion_table(cut)            # the same exclusion rule, applied to the shorter histories
        print(f"{name}: {len(cut):,} commits left; excluded now: {ex[~ex.retained].project.tolist() or 'none'}", flush=True)
        rows = Parallel(n_jobs=workers, verbose=5)(
            delayed(one_project)(p, cut[cut[C.PROJECT] == p]) for p in ex[ex.retained].project)
        out.append(pd.DataFrame([r for rs in rows for r in rs]).assign(dataset=name))
    return pd.concat(out, ignore_index=True)


def split_tests(t):
    m = t.groupby(["dataset", "project", "protocol", "model"])[METRICS].mean().reset_index()
    rows = []
    for scope in ["All", *SETS]:
        d = m if scope == "All" else m[m.dataset == scope]
        for metric in METRICS:
            p = d.pivot_table(index=["dataset", "project", "model"], columns="protocol", values=metric)
            for a, b in (("P1", P3), ("P1", "P2"), ("P2", P3)):
                rows.append(dict(analysis=f"last {MONTHS} months removed", scope=scope, comparison=f"{a} vs {b}",
                                 metric=metric, **wilcoxon(p[a], p[b], "greater")))
    return rows


def window_tests():
    out = []
    for name, (_, folder) in SETS.items():
        w = pd.read_csv(ROOT / folder / "raw" / "window_results.csv", parse_dates=["test_start"]).assign(dataset=name)
        last = pd.read_csv(ROOT / folder / "data_per_project.csv", parse_dates=["last"]).set_index("project")["last"]
        end = w.test_start + pd.DateOffset(months=C.WIN_TEST_MONTHS)
        w["years"] = (w.project.map(last) - end).dt.days / 365.25
        out.append(w[w.model.isin(C.MODELS)])
    w = pd.concat(out, ignore_index=True)
    rows = []
    for label, lo, hi in (("all windows", -1, 99), ("test period < 1 year before the last commit", -1, 1),
                          ("1 to 2 years", 1, 2), (">= 2 years", 2, 99)):
        for scope in ["All", *SETS]:
            x = w[(w.years >= lo) & (w.years < hi)]
            x = x if scope == "All" else x[x.dataset == scope]
            for metric in ("pr_auc", "pr_auc_lift", "f1", "prevalence"):
                p = x.pivot_table(index=["dataset", "project", "window", "model"], columns="setting", values=metric)
                rows.append(dict(analysis="paired windows, " + label, scope=scope, comparison="random vs realistic",
                                 metric=metric, **wilcoxon(p["random"], p["realistic"], "greater")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    tests = window_tests()
    if not args.windows:
        splits = shorter_histories(args.workers)
        splits.to_csv(OUT / "incomplete_labels_splits.csv", index=False)
        tests += split_tests(splits)
    tests = pd.DataFrame(tests)
    if not args.windows:
        tests.to_csv(OUT / "incomplete_labels_tests.csv", index=False)
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
