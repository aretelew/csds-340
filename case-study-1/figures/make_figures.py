"""Build the report's figures and tables from saved experiment results.

Nothing is retrained. Every number comes from a log or saved score file:
  - anthony/experiments/nontree/results.jsonl  (P1: train1, 5 x 10-fold CV)
  - anthony/experiments/final/inclass_screen.jsonl,
    anthony/experiments/final/report_inclass_strict.txt  (P2: train1, 10 x 10-fold CV)
  - final/cache/{A,B,C,C0}.npz  (P5: train1 + train2, 10 x 10-fold CV)

In every protocol, AUC and TPR at 1% FPR are computed once per repeat on the
pooled out-of-fold scores, then summarized as mean and SD (np.std, ddof=0)
over repeats. Methods within a protocol share the same folds (seeds 0..n-1).

Usage (from case-study-1/):  python figures/make_figures.py
Output goes to figures/out/.
"""
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "out"
P1_LOG = ROOT / "anthony/experiments/nontree/results.jsonl"
P2_JSONL = ROOT / "anthony/experiments/final/inclass_screen.jsonl"
P2_REPORT = ROOT / "anthony/experiments/final/report_inclass_strict.txt"
CACHE = ROOT / "final/cache"
N_BOOTSTRAP = 1000

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2563eb"
HIGHLIGHT = "#d9480f"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42,
})


def tprAtFPR(labels, outputs, desiredFPR=0.01):
    """Copied from evaluateClassifierTest.py (the grader)."""
    fpr, tpr, thres = roc_curve(labels, outputs)
    maxFprIndex = np.where(fpr <= desiredFPR)[0][-1]
    fprBelow = fpr[maxFprIndex]
    fprAbove = fpr[maxFprIndex + 1]
    tprBelow = tpr[maxFprIndex]
    tprAbove = tpr[maxFprIndex + 1]
    return ((tprAbove - tprBelow) / (fprAbove - fprBelow)
            * (desiredFPR - fprBelow) + tprBelow)


def readJsonl(path):
    """First record per name (a few configs were logged more than once)."""
    records = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        records.setdefault(record["name"], record)
    return records


def save(fig, name):
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def writeCsv(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def pm(mean, sd, digits=3):
    """AUC uses 4 digits: its SD across repeats is below 0.0005."""
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


# ---------------------------------------------------------------- Figure 1

def figureLogConstant():
    p1 = readJsonl(P1_LOG)
    constants = [10, 100, 1000, 3000, 10000, 100000]
    names = ["log10", "log100", "log1000", "log3000", "log1e4", "log1e5"]
    rows = [p1[f"LR C1 | {n}"] for n in names]
    raw = p1["LR C1 | id mean"]

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    panels = [("auc", "auc_sd", "AUC"), ("tpr1", "tpr1_sd", "TPR at 1% FPR")]
    for ax, (key, sdKey, label) in zip(axes, panels):
        means = np.array([r[key] for r in rows])
        sds = np.array([r[sdKey] for r in rows])
        ax.axvline(10000, color=MUTED, lw=0.8, alpha=0.35, zorder=0)
        ax.axhline(raw[key], color=MUTED, lw=1, ls="--", zorder=1)
        ax.errorbar(constants, means, yerr=sds, color=ACCENT, lw=1.6,
                    marker="o", ms=4.5, capsize=2.5, elinewidth=1, zorder=2)
        ax.plot([10000], [means[4]], marker="D", ms=7, color=HIGHLIGHT,
                zorder=3, ls="none")
        ax.set_xscale("log")
        ax.set_xticks(constants)
        ax.set_xticklabels(["10", "100", "1k", "3k", "10k", "100k"])
        ax.minorticks_off()
        ax.set_xlabel("Log-transform constant c")
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#e4e7eb", lw=0.6)
        ax.set_axisbelow(True)
        ax.annotate("raw features", xy=(100000, raw[key]), xytext=(0, 3),
                    textcoords="offset points", fontsize=7.5, color=MUTED,
                    va="bottom", ha="right")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig1_log_constant")

    writeCsv("fig1_log_constant", ["c", "AUC mean", "AUC SD", "TPR mean", "TPR SD"],
             [["raw (no transform)", f"{raw['auc']:.4f}", f"{raw['auc_sd']:.4f}",
               f"{raw['tpr1']:.4f}", f"{raw['tpr1_sd']:.4f}"]]
             + [[c, f"{r['auc']:.4f}", f"{r['auc_sd']:.4f}", f"{r['tpr1']:.4f}",
                 f"{r['tpr1_sd']:.4f}"] for c, r in zip(constants, rows)])
    best = constants[int(np.argmax([r["auc"] for r in rows]))]
    print("Figure 1 (P1, 5 repeats)")
    for c, r in zip(["raw"] + constants, [raw] + rows):
        print(f"  c={c!s:>7}  AUC {r['auc']:.5f} ± {r['auc_sd']:.5f}   "
              f"TPR {r['tpr1']:.4f} ± {r['tpr1_sd']:.4f}")
    print(f"  highest mean AUC at c={best}")


# ------------------------------------------------- Optional RF figure (P2)

def figureForestFeatures():
    p2 = readJsonl(P2_JSONL)
    labels = ["1", "2", "sqrt (≈5)"]
    rows = [p2[f"rf 1000 {mf} msl1 NaN"] for mf in ("1", "2", "sqrt")]

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    for ax, (key, label) in zip(axes, [("aucs", "AUC"), ("tprs", "TPR at 1% FPR")]):
        values = [np.array(r[key]) for r in rows]
        means = [v.mean() for v in values]
        sds = [v.std() for v in values]
        ax.errorbar(range(3), means, yerr=sds, color=ACCENT, lw=1.6, marker="o",
                    ms=4.5, capsize=2.5, elinewidth=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.4, 2.4)
        ax.set_xlabel("Features considered per split (max_features)")
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#e4e7eb", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5)
    save(fig, "figA_rf_max_features")
    print("\nOptional RF figure (P2, 10 repeats, 1000 trees, min_samples_leaf=1)")
    for label, r in zip(labels, rows):
        a, t = np.array(r["aucs"]), np.array(r["tprs"])
        print(f"  max_features={label:<10} AUC {a.mean():.4f} ± {a.std():.4f}   "
              f"TPR {t.mean():.3f} ± {t.std():.3f}")


# ---------------------------------------------------------------- Table 1

def parseReport(path):
    """Single-model rows from report_inclass_strict.txt (raw pooled OOF, not
    the 'mapped' lines)."""
    pattern = re.compile(r"^(\S+)\s+AUC ([\d.]+)±([\d.]+)\s+TPR@1% ([\d.]+)±([\d.]+)")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            rows.setdefault(match.group(1), [float(g) for g in match.groups()[1:]])
    return rows


def tableExperiments():
    p1 = readJsonl(P1_LOG)
    blockA = [
        ("LR, raw features, mean imputation", p1["LR C1 | id mean"],
         "Baseline"),
        ("LR, log(1+100x), mean imputation", p1["LR C1 | log100"],
         "Transform helps"),
        ("LR, log(1+100x), mean imputation + missing indicators",
         p1["LR C1 | log100+ind"], "Indicators did not improve results"),
        ("LR, log(1+10,000x), mean imputation", p1["LR C1 | log1e4"],
         "Retained transformation"),
    ]
    report = parseReport(P2_REPORT)
    p2 = readJsonl(P2_JSONL)
    # Cross-check the report against the per-repeat screen where both exist.
    for reportName, screenName in [("svc_log", "svc rbf C30 g0.001 log"),
                                   ("knn", "knn k151 distance"),
                                   ("tree", "tree d8 msl20 NaN"),
                                   ("rf", "rf 1000 1 msl1 NaN")]:
        assert abs(report[reportName][0] - p2[screenName]["auc"]) < 1e-4, reportName
    blockB = [
        ("LR, C=0.1", report["lr"], "Strong linear baseline"),
        ("RBF SVM, C=30, gamma=0.001", report["svc_log"], "Similar to LR"),
        ("kNN, k=151, distance-weighted", report["knn"],
         "Lower performance than leading models"),
        ("Decision tree, depth 8, min leaf 20", report["tree"],
         "Much lower performance"),
        ("RF, 1,000 trees, max_features=1", report["rf"],
         "Strong detection at 1% FPR"),
    ]

    rows = [["Block A: preprocessing (P1, 5 repeats)", "", "", ""]]
    rows += [[name, pm(r["auc"], r["auc_sd"], 4), pm(r["tpr1"], r["tpr1_sd"]), lesson]
             for name, r, lesson in blockA]
    rows += [["Block B: model families (P2, 10 repeats)", "", "", ""]]
    rows += [[name, pm(r[0], r[1], 4), pm(r[2], r[3]), lesson]
             for name, r, lesson in blockB]
    writeCsv("table1_experiments",
             ["Experiment/model", "AUC", "TPR at 1% FPR", "Decision or lesson"], rows)
    printTable("Table 1", ["Experiment/model", "AUC", "TPR at 1% FPR",
                           "Decision or lesson"], rows)


# ---------------------------------------------------------------- Table 2

def bootstrapDifferences(labels, candidateOof, referenceOof, metric, rng):
    """Same scheme as final/compare.py: N_BOOTSTRAP / repeats resamples of the
    3000 emails per repeat, each using that repeat's scores only, so the ten
    scores per email are never treated as independent observations."""
    differences = []
    for candidate, reference in zip(candidateOof, referenceOof):
        for _ in range(N_BOOTSTRAP // len(candidateOof)):
            sample = rng.integers(0, len(labels), len(labels))
            differences.append(metric(labels[sample], candidate[sample])
                               - metric(labels[sample], reference[sample]))
    return np.array(differences)


def tableFinal():
    labels = np.r_[np.loadtxt(ROOT / "spamTrain1.csv", delimiter=",")[:, -1],
                   np.loadtxt(ROOT / "spamTrain2.csv", delimiter=",")[:, -1]]
    models = [("A", "LR alone"),
              ("B", "LR averaged over three transformations*"),
              ("C", "LR + RF"),
              ("C0", "**LR + RBF SVM + RF (final)**")]
    caches = {key: np.load(CACHE / f"{key}.npz") for key, _ in models}

    # The saved per-repeat metrics must match a recomputation from the saved scores.
    for key, cache in caches.items():
        assert np.allclose(cache["aucs"], [roc_auc_score(labels, s) for s in cache["oof"]])
        assert np.allclose(cache["tprs"], [tprAtFPR(labels, s) for s in cache["oof"]])

    rows = [[name, pm(c["aucs"].mean(), c["aucs"].std(), 4),
             pm(c["tprs"].mean(), c["tprs"].std())]
            for (key, name), c in ((m, caches[m[0]]) for m in models)]
    writeCsv("table2_final", ["Model", "AUC, mean ± SD", "TPR at 1% FPR, mean ± SD"],
             [[r[0].replace("*", ""), r[1], r[2]] for r in rows])
    printTable("Table 2", ["Model", "AUC, mean ± SD", "TPR at 1% FPR, mean ± SD"], rows)

    print("\nPaired comparison, final ensemble (C0) minus LR (A):")
    rng = np.random.default_rng(0)
    final, lr = caches["C0"], caches["A"]
    for name, key, metric in [("AUC", "aucs", roc_auc_score),
                              ("TPR at 1% FPR", "tprs", tprAtFPR)]:
        perRepeat = final[key] - lr[key]
        boot = bootstrapDifferences(labels, final["oof"], lr["oof"], metric, rng)
        low, high = np.percentile(boot, [2.5, 97.5])
        print(f"  {name}: mean {perRepeat.mean():+.4f}, SD over repeats "
              f"{perRepeat.std():.4f}, range {perRepeat.min():+.4f} to "
              f"{perRepeat.max():+.4f}, ahead in {np.sum(perRepeat > 0)}/10 repeats; "
              f"bootstrap 95% interval {low:+.4f} to {high:+.4f}, "
              f"ahead in {np.mean(boot > 0):.0%} of resamples")

    # P1 used np.interp for TPR; check it agrees with the grader's formula.
    gap = max(abs(np.interp(0.01, *roc_curve(labels, s)[:2]) - tprAtFPR(labels, s))
              for c in caches.values() for s in c["oof"])
    print(f"\nnp.interp vs grader TPR formula, max difference over saved scores: {gap:.2e}")


def printTable(title, header, rows):
    print(f"\n{title}\n| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] + ["---:"] * (len(header) - 2) + ["---"]
                         if len(header) == 4 else ["---"] + ["---:"] * (len(header) - 1)) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figureLogConstant()
    figureForestFeatures()
    tableExperiments()
    tableFinal()
