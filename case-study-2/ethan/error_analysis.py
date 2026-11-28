"""Step 1: where does the current best (full features + LDA + w=5) make mistakes?

Uses the cached round 1 probabilities (run screen_round1.py first).
For each error, measures distance (in windows) to the nearest true label change.
Run from case-study-2/:  python ethan/error_analysis.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, make_splits, smooth_proba  # noqa: E402

HERE = Path(__file__).resolve().parent
CLASSES = np.array([1, 2, 3, 4])
NAMES = ['rest', 'walk', 'run', 'car']


def dist_to_change(y):
    ch = np.flatnonzero(np.diff(y)) + 0.5  # change sits between i and i+1
    idx = np.arange(len(y))
    if len(ch) == 0:
        return np.full(len(y), np.inf)
    return np.min(np.abs(idx[:, None] - ch[None, :]), axis=1) + 0.5


def main(model='lda', feats='full'):
    X, y = load()
    total_cm = np.zeros((4, 4), int)
    out = []
    for sname, (tr, te) in make_splits(len(y)).items():
        P = np.load(HERE / 'cache' / 'round1' / f'{feats}__{model}__{sname}.npy')
        yt = y[te]
        d = dist_to_change(yt)
        for w in [1, 5]:
            pred = CLASSES[smooth_proba(P, w).argmax(1)]
            err = pred != yt
            near = (err & (d <= 2)).sum()
            out.append(f'{sname:6s} w={w}: errors {err.sum():3d} / {len(yt)}  '
                       f'within 2 windows of a change: {near:3d}  '
                       f'interior: {err.sum() - near:3d}')
            if w == 5:
                total_cm += confusion_matrix(yt, pred, labels=CLASSES)
                # list interior error runs
                bad = np.flatnonzero(err & (d > 2))
                if len(bad):
                    runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
                    for r in runs:
                        out.append(f'    interior run rows {te[r[0]]}-{te[r[-1]]} '
                                   f'(len {len(r)}): true {NAMES[yt[r[0]]-1]} '
                                   f'-> pred {[NAMES[c-1] for c in np.unique(pred[r])]}')
    print('\n'.join(out))
    print('\nconfusion (w=5, all splits; rows=true, cols=pred):')
    print('       ' + ' '.join(f'{n:>5s}' for n in NAMES))
    for n, row in zip(NAMES, total_cm):
        print(f'{n:>6s} ' + ' '.join(f'{v:5d}' for v in row))


if __name__ == '__main__':
    main(*sys.argv[1:])
