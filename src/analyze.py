"""Summaries, statistics and figures. Macro F1 is the main metric (as in the proposal).

  python -m src.analyze --split val      (validation results, any time)
  python -m src.analyze --split test     (after src.evaluate_test)
"""
import argparse
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

BASE = "none"


def label(a):
    return C.LABELS.get(a, a)


def load_results(split):
    runs = pd.read_csv(C.RESULTS_DIR / "runs.csv").drop_duplicates("run_id", keep="last")
    if split == "val":
        d = runs.rename(columns={"val_acc": "acc", "val_f1": "f1"})
    else:
        d = pd.read_csv(C.RESULTS_DIR / "test_results.csv").drop_duplicates("run_id", keep="last")
        d = d.merge(runs[["run_id", "train_seconds"]], on="run_id", how="left")
    d = d[d["aug"].isin(C.AUGMENTATIONS)]
    return d[["run_id", "aug", "frac", "seed", "acc", "f1", "train_seconds"]]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m, running, adj = len(p), 0.0, np.empty(len(p))
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def summary_table(d):
    g = d.groupby(["frac", "aug"]).agg(f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                                       acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                                       train_sec=("train_seconds", "mean"),
                                       n_seeds=("seed", "nunique")).reset_index()
    g["strategy"] = g["aug"].map(label)
    order = {a: i for i, a in enumerate(C.AUGMENTATIONS)}
    return g.sort_values(["frac", "aug"], key=lambda s: s.map(order) if s.name == "aug" else s)


def gain_table(d):
    """Macro-F1 gain of each strategy over A0 at each training size (H2: is the gain larger when data is smaller?)."""
    rows = []
    for frac, g in d.groupby("frac"):
        wide = g.pivot(index="seed", columns="aug", values="f1")
        if BASE not in wide:
            continue
        for a in [x for x in C.AUGMENTATIONS if x in wide.columns and x != BASE]:
            diff = (wide[a] - wide[BASE]).dropna()
            rows.append(dict(frac=frac, aug=a, strategy=label(a), baseline_f1=wide[BASE].mean(),
                             f1=wide[a].mean(), gain=diff.mean(),
                             rel_gain_pct=100 * diff.mean() / wide[BASE].mean()))
    return pd.DataFrame(rows)


def baseline_tests(d, metric="f1"):
    """Each strategy vs A0 (H0/H1): paired t-test across seeds, Cohen's dz, Holm within each size.
    Needs at least 2 seeds."""
    rows = []
    for frac, g in d.groupby("frac"):
        wide = g.pivot(index="seed", columns="aug", values=metric)
        if BASE not in wide:
            continue
        fam = []
        for a in [x for x in C.AUGMENTATIONS if x in wide.columns and x != BASE]:
            diff = (wide[a] - wide[BASE]).dropna().values
            if len(diff) < 2:
                continue
            sd = diff.std(ddof=1)
            p = stats.ttest_rel(wide[a], wide[BASE], nan_policy="omit").pvalue
            fam.append(dict(frac=frac, aug=a, strategy=label(a), mean_diff=diff.mean(),
                            dz=diff.mean() / sd if sd > 0 else np.nan,
                            p=1.0 if np.isnan(p) else p))
        if fam:
            for r, q in zip(fam, holm([r["p"] for r in fam])):
                r["p_holm"] = q
            rows.extend(fam)
    return pd.DataFrame(rows)


def friedman(d, metric="f1"):
    wide = d.pivot_table(index=["frac", "seed"], columns="aug", values=metric).dropna()
    cols = [a for a in C.AUGMENTATIONS if a in wide.columns]
    if len(cols) < 3 or len(wide) < 3:
        return None
    stat, p = stats.friedmanchisquare(*[wide[a] for a in cols])
    return dict(chi2=stat, p=p, n_blocks=len(wide), n_strategies=len(cols))


def _test_setup():
    from .data import classes_of, get_split
    sp = get_split()
    classes = classes_of(sp)
    cidx = {c: i for i, c in enumerate(classes)}
    y = sp[sp["split"] == "test"]["label"].map(cidx).values
    return classes, y


def _preds(run_id):
    return np.load(C.RESULTS_DIR / "test_preds" / f"{run_id}.npy")


def macro_f1_boot(y, p, idx, k):
    yb, pb = y[idx], p[idx]
    f = np.zeros(len(idx))
    for c in range(k):
        t, q = (yb == c), (pb == c)
        tp, den = (t & q).sum(1), t.sum(1) + q.sum(1)
        f += np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return f / k


def bootstrap_vs_baseline(n_boot=1000, seed=0):
    """Test set only: resample test images, 95% CI of the macro-F1 gain of each strategy over A0."""
    classes, y = _test_setup()
    idx = np.random.RandomState(seed).randint(0, len(y), size=(n_boot, len(y)))
    res = pd.read_csv(C.RESULTS_DIR / "test_results.csv")
    rows = []
    for frac in sorted(res["frac"].unique()):
        def runs_of(a):
            return res[(res.aug == a) & (res.frac == frac)].sort_values("seed")

        def boot(a):
            return np.mean([macro_f1_boot(y, _preds(r), idx, len(classes)) for r in runs_of(a).run_id], axis=0)
        if runs_of(BASE).empty:
            continue
        base_boot, base_f1 = boot(BASE), runs_of(BASE).f1.mean()
        for a in [x for x in C.AUGMENTATIONS if x != BASE and not runs_of(x).empty]:
            b = boot(a) - base_boot
            rows.append(dict(frac=frac, aug=a, strategy=label(a), gain=runs_of(a).f1.mean() - base_f1,
                             ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5)))
    return pd.DataFrame(rows)


def per_class_and_confusion():
    """RQ6: per-class F1, which classes gain most from augmentation, which stay misclassified."""
    from sklearn.metrics import confusion_matrix, f1_score
    classes, y = _test_setup()
    k = len(classes)
    res = pd.read_csv(C.RESULTS_DIR / "test_results.csv")
    rows, cms = [], {}
    for (frac, aug), g in res.groupby(["frac", "aug"]):
        preds = [_preds(r) for r in g.run_id]
        mean = np.mean([f1_score(y, p, labels=range(k), average=None, zero_division=0) for p in preds], axis=0)
        rows += [dict(frac=frac, aug=aug, strategy=label(aug), cls=c, f1=v) for c, v in zip(classes, mean)]
        cms[(frac, aug)] = confusion_matrix(np.tile(y, len(preds)), np.concatenate(preds), labels=range(k))
    pc = pd.DataFrame(rows)
    pc.to_csv(C.RESULTS_DIR / "per_class_f1_test.csv", index=False)

    wide = pc.pivot_table(index=["frac", "aug"], columns="cls", values="f1")
    gains = []
    for frac in sorted(res["frac"].unique()):
        if (frac, BASE) not in wide.index:
            continue
        for a in [x for x in C.AUGMENTATIONS if x != BASE and (frac, x) in wide.index]:
            gains.append(wide.loc[(frac, a)] - wide.loc[(frac, BASE)])
    if gains:
        avg = pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False)
        print("\nAverage per-class F1 gain over A0 (all strategies and sizes):")
        print(avg.round(4).to_string())

    big = max(res["frac"])
    at_big = res[res.frac == big].groupby("aug")["f1"].mean()
    best = at_big.drop(BASE, errors="ignore").idxmax() if len(at_big.drop(BASE, errors="ignore")) else BASE
    print(f"\nBest strategy at {big:.0%} data: {label(best)}")
    pairs = []
    for name, a in [("A0 baseline", BASE), (label(best), best)]:
        if (big, a) not in cms:
            continue
        cm = cms[(big, a)]
        off = [(cm[i, j], cm[i, j] / cm[i].sum(), classes[i], classes[j])
               for i in range(k) for j in range(k) if i != j and cm[i].sum() > 0]
        top = sorted(off, reverse=True)[:5]
        print(f"\nMost frequent confusions, {name} (true -> predicted):")
        for n, share, t, p in top:
            print(f"  {t} -> {p}: {n} ({share:.1%} of {t})")
        pairs.append((name, cm))
    if pairs:
        fig, axes = plt.subplots(1, len(pairs), figsize=(7 * len(pairs), 6.5))
        for ax, (name, cm) in zip(np.atleast_1d(axes), pairs):
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(k))
            ax.set_xticklabels(classes, rotation=90, fontsize=7)
            ax.set_yticks(range(k))
            ax.set_yticklabels(classes, fontsize=7)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{name} ({big:.0%} data, row-normalised)", fontsize=9)
        fig.tight_layout()
        C.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.FIG_DIR / "confusion_test.png", dpi=150)
        plt.close(fig)


def plot_curves(d, split):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for aug in C.AUGMENTATIONS:
        g = d[d.aug == aug].groupby("frac")["f1"].agg(["mean", "std"]).reset_index()
        if len(g):
            ax.errorbar(g["frac"] * 100, g["mean"], yerr=g["std"].fillna(0), marker="o",
                        capsize=3, label=label(aug))
    ax.set_xlabel("Training data used (% of training split)")
    ax.set_ylabel(f"{split} macro F1" + (" (mean ± SD over seeds)" if d["seed"].nunique() > 1 else ""))
    ax.set_xticks([f * 100 for f in C.TRAIN_FRACTIONS])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"macro_f1_vs_size_{split}.png", dpi=150)
    plt.close(fig)


def best_epoch_report():
    r = pd.read_csv(C.RESULTS_DIR / "runs.csv").drop_duplicates("run_id", keep="last")
    r = r[r["aug"].isin(C.AUGMENTATIONS)]
    r["at_limit"] = r["best_epoch"] >= r["epochs"] - 1
    return r.groupby("aug").agg(mean_best_epoch=("best_epoch", "mean"),
                                share_best_at_last_two_epochs=("at_limit", "mean"),
                                n_runs=("run_id", "size")).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    a = ap.parse_args()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    d = load_results(a.split)
    n_seeds = d["seed"].nunique()
    print(f"{len(d)} runs loaded ({a.split}), {n_seeds} seed(s)")

    s = summary_table(d)
    s.to_csv(C.RESULTS_DIR / f"summary_{a.split}.csv", index=False)
    print("\nMacro F1 / accuracy / training time per condition:")
    print(s[["frac", "strategy", "f1_mean", "f1_sd", "acc_mean", "train_sec", "n_seeds"]].round(4).to_string(index=False))

    g = gain_table(d)
    g.to_csv(C.RESULTS_DIR / f"gain_vs_baseline_{a.split}.csv", index=False)
    if len(g):
        pv = g.pivot(index="strategy", columns="frac", values="gain")
        print("\nMacro-F1 gain over A0 baseline, by training size (H2: larger gain at smaller sizes?):")
        print(pv.round(4).to_string())
        lo, hi = min(pv.columns), max(pv.columns)
        print(f"\nStrategies whose gain is larger at {lo:.0%} than at {hi:.0%}:",
              [i for i in pv.index if pv.loc[i, lo] > pv.loc[i, hi]])

    if n_seeds >= 2:
        t = baseline_tests(d)
        t.to_csv(C.RESULTS_DIR / f"baseline_tests_{a.split}.csv", index=False)
        print("\nEach strategy vs A0 (paired t-test over seeds, Holm within each size):")
        print(t.round(4).to_string(index=False))
        print("\nFriedman test across strategies:", friedman(d))
    else:
        print("\nOnly one seed: significance tests (H0/H1) cannot be run. Report effect sizes only.")

    if a.split == "test":
        b = bootstrap_vs_baseline()
        b.to_csv(C.RESULTS_DIR / "bootstrap_vs_baseline_test.csv", index=False)
        print("\nBootstrap 95% CI (over test images) of macro-F1 gain vs A0:")
        print(b.round(4).to_string(index=False))
        per_class_and_confusion()

    be = best_epoch_report()
    be.to_csv(C.RESULTS_DIR / "best_epoch_report.csv", index=False)
    print("\nBest-epoch check (high share at the last epochs means training was cut short):")
    print(be.round(3).to_string(index=False))
    plot_curves(d, a.split)
    print("\nFigures saved in results/figures/")


if __name__ == "__main__":
    main()
