"""Step 2: nested, time-ordered tuning of each model family + smoothing window.

Outer loop: the 3 contiguous thirds (first/middle/last) from common.make_splits.
Inner loop: the outer training rows (kept in time order) are cut into 3
contiguous blocks; each block is held out once. Hyperparameters (model setting
AND smoothing window) are chosen by mean inner score, refit on the full outer
training set, and scored once on the outer test third. Objective = mean of
micro and macro F1 (the two graded metrics, equally weighted).

Also records the outer score for every grid point. Those curves are for the
report's figures only and are never used for selection.

Run from case-study-2/:  python ethan/nested_tune.py
Writes ethan/results/nested.jsonl
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import features, load, make_splits, score, smooth_proba  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'nested.jsonl'
CLASSES = np.array([1, 2, 3, 4])
WINDOWS = [1, 3, 5, 7, 9]
RS = 0


def lda(s):
    if s == 'none':
        m = LinearDiscriminantAnalysis()
    else:
        m = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=s)
    return make_pipeline(StandardScaler(), m)


FAMILIES = {
    'lda': (['none', 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 'auto'], lda),
    'lr': (list(np.round(np.logspace(-3, 2, 11), 5)),
           lambda C: make_pipeline(StandardScaler(),
                                   LogisticRegression(C=C, max_iter=5000))),
    'mlp': ([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 3.0],
            lambda a: make_pipeline(StandardScaler(), MLPClassifier(
                (100,), alpha=a, max_iter=2000, random_state=RS))),
}


def inner_splits(train_idx):
    blocks = np.array_split(np.arange(len(train_idx)), 3)
    for b in blocks:
        mask = np.zeros(len(train_idx), bool)
        mask[b] = True
        yield train_idx[~mask], train_idx[mask]


def obj(y, pred):
    mi, ma = score(y, pred)
    return (mi + ma) / 2, mi, ma


def eval_windows(P, y):
    return {w: obj(y, CLASSES[smooth_proba(P, w).argmax(1)]) for w in WINDOWS}


def main(families=None):
    X, y = load()
    F = features(X, 'full')
    rows = []
    fams = families or list(FAMILIES)
    for fam in fams:
        grid, make = FAMILIES[fam]
        t0 = time.time()
        for oname, (otr, ote) in make_splits(len(y)).items():
            inner = {}   # (param, w) -> list of inner objectives
            for itr, ite in inner_splits(otr):
                for p in grid:
                    P = make(p).fit(F[itr], y[itr]).predict_proba(F[ite])
                    for w, (o, _, _) in eval_windows(P, y[ite]).items():
                        inner.setdefault((str(p), w), []).append(o)
            outer = {}
            for p in grid:
                P = make(p).fit(F[otr], y[otr]).predict_proba(F[ote])
                for w, v in eval_windows(P, y[ote]).items():
                    outer[(str(p), w)] = v
            for (p, w), v in outer.items():
                rows.append(dict(family=fam, outer=oname, param=p, window=w,
                                 inner=float(np.mean(inner[(p, w)])),
                                 outer_obj=v[0], outer_micro=v[1], outer_macro=v[2]))
            best = max(inner, key=lambda k: np.mean(inner[k]))
            v = outer[best]
            rows.append(dict(family=fam, outer=oname, selected=True, param=best[0],
                             window=best[1], inner=float(np.mean(inner[best])),
                             outer_obj=v[0], outer_micro=v[1], outer_macro=v[2]))
            print(f'{fam:4s} {oname:6s} picked param={best[0]:>7s} w={best[1]} '
                  f'inner {np.mean(inner[best]):.4f} -> outer micro {v[1]:.4f} '
                  f'macro {v[2]:.4f}', flush=True)
        sel = [r for r in rows if r['family'] == fam and r.get('selected')]
        print(f'{fam:4s} NESTED mean outer micro {np.mean([r["outer_micro"] for r in sel]):.4f} '
              f'macro {np.mean([r["outer_macro"] for r in sel]):.4f}  ({time.time()-t0:.0f}s)\n',
              flush=True)
    mode = 'a' if families else 'w'
    with open(OUT, mode) as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:] or None)
