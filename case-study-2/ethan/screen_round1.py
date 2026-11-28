"""Round 1 screen: feature set x model family x temporal smoothing.

All models use default-ish hyperparameters (no tuning yet). The scaler is fit
on training rows only. Smoothing is a centered moving average of predicted
class probabilities over w consecutive test windows (w=1 means none).

Run from case-study-2/:  python ethan/screen_round1.py
Writes ethan/results/round1.jsonl and caches probabilities in ethan/cache/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import features, load, make_splits, score, smooth_proba  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache' / 'round1'
CACHE.mkdir(parents=True, exist_ok=True)
OUT = HERE / 'results' / 'round1.jsonl'

RS = 0
MODELS = {
    'baseline_enet_lr': lambda: make_pipeline(StandardScaler(), LogisticRegression(
        l1_ratio=0.9, solver='saga', C=1, max_iter=10000)),
    'lr': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000)),
    'lr_bal': lambda: make_pipeline(StandardScaler(), LogisticRegression(
        C=1, max_iter=5000, class_weight='balanced')),
    'lda': lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
    'gnb': lambda: make_pipeline(StandardScaler(), GaussianNB()),
    'knn15': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
    'svm_rbf': lambda: make_pipeline(StandardScaler(), SVC(
        C=1, probability=True, random_state=RS)),
    'svm_rbf_bal': lambda: make_pipeline(StandardScaler(), SVC(
        C=1, probability=True, class_weight='balanced', random_state=RS)),
    'mlp': lambda: make_pipeline(StandardScaler(), MLPClassifier(
        (100,), alpha=1e-3, max_iter=2000, random_state=RS)),
    'rf': lambda: RandomForestClassifier(500, n_jobs=-1, random_state=RS),
    'rf_bal': lambda: RandomForestClassifier(
        500, n_jobs=-1, class_weight='balanced', random_state=RS),
    'et': lambda: ExtraTreesClassifier(500, n_jobs=-1, random_state=RS),
    'hgb': lambda: HistGradientBoostingClassifier(random_state=RS),
}
FEATSETS = ['base', 'stats', 'full']
WINDOWS = [1, 3, 5, 9, 15]


def main():
    X, y = load()
    splits = make_splits(len(y))
    F = {k: features(X, k) for k in FEATSETS}
    print({k: v.shape[1] for k, v in F.items()}, flush=True)
    rows = []
    for fs in FEATSETS:
        for mname, make in MODELS.items():
            if mname == 'baseline_enet_lr' and fs != 'base':
                continue
            t0 = time.time()
            for sname, (tr, te) in splits.items():
                f = CACHE / f'{fs}__{mname}__{sname}.npy'
                if f.exists():
                    P = np.load(f)
                else:
                    m = make().fit(F[fs][tr], y[tr])
                    P = m.predict_proba(F[fs][te])
                    np.save(f, P)
                classes = np.array([1, 2, 3, 4])
                for w in WINDOWS:
                    pred = classes[smooth_proba(P, w).argmax(1)]
                    mi, ma = score(y[te], pred)
                    rows.append(dict(feats=fs, model=mname, split=sname,
                                     window=w, micro=mi, macro=ma))
            r = [x for x in rows if x['feats'] == fs and x['model'] == mname]
            raw = [x for x in r if x['window'] == 1]
            best_w = max(WINDOWS, key=lambda w: np.mean(
                [x['macro'] for x in r if x['window'] == w]))
            sm = [x for x in r if x['window'] == best_w]
            print(f'{fs:5s} {mname:17s} raw micro {np.mean([x["micro"] for x in raw]):.3f} '
                  f'macro {np.mean([x["macro"] for x in raw]):.3f} | '
                  f'w={best_w:2d} micro {np.mean([x["micro"] for x in sm]):.3f} '
                  f'macro {np.mean([x["macro"] for x in sm]):.3f}  ({time.time()-t0:.0f}s)',
                  flush=True)
    with open(OUT, 'w') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
