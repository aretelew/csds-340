"""Shared data loading, validation splits, features and scoring for case study 2.

Validation: rows are time-ordered and dependent, so no shuffling and no K-fold.
We use three contiguous holdouts (thirds of train_1):
  first  - test on rows [0, N/3),     train on the rest  (backward extrapolation)
  middle - test on rows [N/3, 2N/3),  train on the rest  (interpolation)
  last   - test on rows [2N/3, N),    train on the rest  (forward extrapolation)
Every candidate is scored on all three, so no choice rests on a single split.
Test labels are only touched after predictions are made.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.stats import kurtosis, skew
from sklearn.metrics import f1_score

DATA_DIR = Path(__file__).resolve().parent.parent
SENSORS = ['Acc_x', 'Acc_y', 'Acc_z', 'Gyr_x', 'Gyr_y', 'Gyr_z']


def load(suffix='_train_1'):
    X = np.stack([np.loadtxt(DATA_DIR / f'{s}{suffix}.csv', delimiter=',')
                  for s in SENSORS], axis=2)
    y = np.loadtxt(DATA_DIR / f'labels{suffix}.csv', dtype=int)
    return X, y


def make_splits(n):
    edges = [0, n // 3, 2 * n // 3, n]
    names = ['first', 'middle', 'last']
    idx = np.arange(n)
    splits = {}
    for k, name in enumerate(names):
        test = idx[edges[k]:edges[k + 1]]
        train = np.setdiff1d(idx, test)
        splits[name] = (train, test)
    return splits


def score(y_true, y_pred):
    return (f1_score(y_true, y_pred, average='micro'),
            f1_score(y_true, y_pred, average='macro'))


def smooth_proba(P, w):
    """Centered moving average of class probabilities over w windows."""
    if w <= 1:
        return P
    return uniform_filter1d(P, size=w, axis=0, mode='nearest')


# ---------------------------------------------------------------- features
def _channels(X):
    """6 raw axes plus orientation-invariant magnitudes of acc and gyro."""
    acc_mag = np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True)
    gyr_mag = np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)
    return np.concatenate([X, acc_mag, gyr_mag], axis=2)  # (N, 60, 8)


def _time_stats(C):
    q = np.percentile(C, [10, 25, 50, 75, 90], axis=1)
    d = np.diff(C, axis=1)
    centered = C - C.mean(axis=1, keepdims=True)
    zc = (np.diff(np.sign(centered), axis=1) != 0).mean(axis=1)
    ac1 = (centered[:, 1:] * centered[:, :-1]).mean(axis=1) / (
        centered.var(axis=1) + 1e-12)
    feats = [C.mean(1), C.std(1), C.min(1), C.max(1), C.max(1) - C.min(1),
             *q, q[3] - q[1],
             np.nan_to_num(skew(C, axis=1)), np.nan_to_num(kurtosis(C, axis=1)),
             np.sqrt((C ** 2).mean(1)),
             np.abs(d).mean(1), d.std(1), zc, ac1]
    return np.concatenate(feats, axis=1)


def _freq_stats(C):
    centered = C - C.mean(axis=1, keepdims=True)
    P = np.abs(np.fft.rfft(centered, axis=1)) ** 2  # (N, 31, ch)
    P = P[:, 1:]                                    # drop DC
    total = P.sum(1) + 1e-12
    bands = np.array_split(np.arange(P.shape[1]), 5)
    band_frac = [P[:, b].sum(1) / total for b in bands]
    pn = P / total[:, None, :]
    entropy = -(pn * np.log(pn + 1e-12)).sum(1)
    dom = P.argmax(1).astype(float)
    return np.concatenate([np.log(total), *band_frac, entropy, dom], axis=1)


def _corr(X):
    out = []
    for a, b in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]:
        xa = X[:, :, a] - X[:, :, a].mean(1, keepdims=True)
        xb = X[:, :, b] - X[:, :, b].mean(1, keepdims=True)
        out.append((xa * xb).mean(1) / (xa.std(1) * xb.std(1) + 1e-12))
    return np.stack(out, axis=1)


def features(X, kind='full'):
    if kind == 'base':      # the course baseline: mean + std of 6 axes
        return np.hstack([X.mean(1), X.std(1)])
    C = _channels(X)
    if kind == 'stats':     # time-domain stats on 8 channels
        return _time_stats(C)
    if kind == 'full':      # + frequency-domain + cross-axis correlation
        return np.hstack([_time_stats(C), _freq_stats(C), _corr(X)])
    raise ValueError(kind)


def evaluate_predict_test(predict_test, X=None, y=None):
    """Score a submission-style predict_test on all three splits.
    predict_test only ever receives test *data*; labels are used afterwards."""
    if X is None:
        X, y = load()
    out = {}
    for name, (tr, te) in make_splits(len(y)).items():
        pred = predict_test(X[tr], y[tr], X[te])
        out[name] = score(y[te], pred)
    return out
