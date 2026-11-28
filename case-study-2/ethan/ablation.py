"""Step 3: feature-group ablation.

Groups that together make up the 'full' feature set (214 columns):
  time_axes  - time-domain stats on the 6 raw axes        (18 x 6 = 108)
  time_mag   - time-domain stats on |acc| and |gyr|        (18 x 2 = 36)
  freq_axes  - spectral stats on the 6 raw axes            (8 x 6  = 48)
  freq_mag   - spectral stats on |acc| and |gyr|           (8 x 2  = 16)
  corr       - within-sensor axis correlations             (6)
For each group: score 'full minus group' and 'group alone', with LDA and LR,
unsmoothed (w=1) and smoothed (w=5), on the three outer splits. Default model
settings so this is independent of the tuning step.

Run from case-study-2/:  python ethan/ablation.py
Writes ethan/results/ablation.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (_corr, _freq_stats, _time_stats, load, make_splits,  # noqa: E402
                    score, smooth_proba)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'ablation.jsonl'
CLASSES = np.array([1, 2, 3, 4])
MODELS = {
    'lda': lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
    'lr': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000)),
}


def groups(X):
    mags = np.stack([np.linalg.norm(X[:, :, 0:3], axis=2),
                     np.linalg.norm(X[:, :, 3:6], axis=2)], axis=2)
    return {'time_axes': _time_stats(X), 'time_mag': _time_stats(mags),
            'freq_axes': _freq_stats(X), 'freq_mag': _freq_stats(mags),
            'corr': _corr(X)}


def run(F, y, splits, model):
    res = {1: [], 5: []}
    for tr, te in splits.values():
        P = MODELS[model]().fit(F[tr], y[tr]).predict_proba(F[te])
        for w in res:
            res[w].append(score(y[te], CLASSES[smooth_proba(P, w).argmax(1)]))
    return {w: np.mean(v, axis=0) for w, v in res.items()}


def main():
    X, y = load()
    splits = make_splits(len(y))
    G = groups(X)
    configs = {'full': list(G)}
    for g in G:
        configs[f'-{g}'] = [k for k in G if k != g]
    for g in G:
        configs[f'only {g}'] = [g]
    # compact, orientation-invariant candidates
    configs['mags only'] = ['time_mag', 'freq_mag']
    configs['mags + time_axes'] = ['time_mag', 'freq_mag', 'time_axes']
    configs['mags + freq_axes'] = ['time_mag', 'freq_mag', 'freq_axes']
    rows = []
    print(f'{"config":16s} {"ncol":>4s} | ' + ' | '.join(
        f'{m} w{w} mic/mac' for m in MODELS for w in (1, 5)))
    for name, gs in configs.items():
        F = np.hstack([G[g] for g in gs])
        line = f'{name:16s} {F.shape[1]:4d} |'
        for m in MODELS:
            r = run(F, y, splits, m)
            for w in (1, 5):
                mi, ma = r[w]
                line += f' {mi:.3f}/{ma:.3f}   |'
                rows.append(dict(config=name, ncol=F.shape[1], model=m, window=w,
                                 micro=mi, macro=ma))
        print(line, flush=True)
    with open(OUT, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
