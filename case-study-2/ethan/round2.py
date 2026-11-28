"""Round 2: post-processing, test-data use, and ensembling on top of LDA.

Every variant is a full submission-style predict(train_X, train_y, test_X)
scored on the 3 outer splits. Nothing is tuned on the outer test thirds:
  - HMM transition matrix is estimated from the *training labels* only
  - self-training threshold is fixed a priori (0.95; 0.99 shown as a check)
  - ensemble members use the settings the nested inner loops picked most often
    (LR C=0.0316, MLP alpha=3.0; LDA default)

Variants
  base         LDA, moving average w=5 (current best)
  raw          LDA, no smoothing (reference)
  scale_test   standardize test features with the test set's own mean/std
  scale_both   standardize with mean/std of train+test pooled
  hmm          LDA posteriors -> Viterbi decoding with transitions from train labels
  self95/99    self-training: add smoothed test preds with prob > t, refit LDA
  ens          average of LDA + LR + MLP probabilities, w=5

Run from case-study-2/:  python ethan/round2.py
Writes ethan/results/round2.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import features, load, make_splits, score, smooth_proba  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'round2.jsonl'
CLASSES = np.array([1, 2, 3, 4])
W = 5


def lda_proba(Ftr, ytr, Fte, scale='train'):
    if scale == 'train':
        s = StandardScaler().fit(Ftr)
        A, B = s.transform(Ftr), s.transform(Fte)
    elif scale == 'test':
        A = StandardScaler().fit_transform(Ftr)
        B = StandardScaler().fit_transform(Fte)
    elif scale == 'both':
        s = StandardScaler().fit(np.vstack([Ftr, Fte]))
        A, B = s.transform(Ftr), s.transform(Fte)
    m = LinearDiscriminantAnalysis().fit(A, ytr)
    return m.predict_proba(B), m


def ma_pred(P, w=W):
    return CLASSES[smooth_proba(P, w).argmax(1)]


def viterbi(P, prior, T):
    """P: posteriors (n, k). Emission ~ P / prior (scaled likelihood)."""
    logE = np.log(P + 1e-12) - np.log(prior)
    logT = np.log(T)
    n, k = P.shape
    delta = np.log(prior) + logE[0]
    back = np.zeros((n, k), int)
    for t in range(1, n):
        cand = delta[:, None] + logT
        back[t] = cand.argmax(0)
        delta = cand.max(0) + logE[t]
    path = np.zeros(n, int)
    path[-1] = delta.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return CLASSES[path]


def transitions(y):
    T = np.ones((4, 4))  # add-one smoothing
    for a, b in zip(y[:-1], y[1:]):
        T[a - 1, b - 1] += 1
    return T / T.sum(1, keepdims=True)


# ------------------------------------------------------------- variants
def v_raw(Ftr, ytr, Fte):
    return ma_pred(lda_proba(Ftr, ytr, Fte)[0], 1)


def v_base(Ftr, ytr, Fte):
    return ma_pred(lda_proba(Ftr, ytr, Fte)[0])


def v_scale_test(Ftr, ytr, Fte):
    return ma_pred(lda_proba(Ftr, ytr, Fte, 'test')[0])


def v_scale_both(Ftr, ytr, Fte):
    return ma_pred(lda_proba(Ftr, ytr, Fte, 'both')[0])


def v_hmm(Ftr, ytr, Fte):
    P, m = lda_proba(Ftr, ytr, Fte)
    prior = np.bincount(ytr, minlength=5)[1:] / len(ytr)
    return viterbi(P, prior, transitions(ytr))


def make_self(t):
    def v(Ftr, ytr, Fte):
        P = smooth_proba(lda_proba(Ftr, ytr, Fte)[0], W)
        keep = P.max(1) > t
        F2 = np.vstack([Ftr, Fte[keep]])
        y2 = np.concatenate([ytr, CLASSES[P[keep].argmax(1)]])
        return ma_pred(lda_proba(F2, y2, Fte)[0])
    return v


def v_ens(Ftr, ytr, Fte):
    s = StandardScaler().fit(Ftr)
    A, B = s.transform(Ftr), s.transform(Fte)
    ps = [LinearDiscriminantAnalysis().fit(A, ytr).predict_proba(B),
          LogisticRegression(C=0.0316, max_iter=5000).fit(A, ytr).predict_proba(B),
          MLPClassifier((100,), alpha=3.0, max_iter=2000, random_state=0)
          .fit(A, ytr).predict_proba(B)]
    return ma_pred(np.mean(ps, axis=0))


VARIANTS = {'raw': v_raw, 'base': v_base, 'scale_test': v_scale_test,
            'scale_both': v_scale_both, 'hmm': v_hmm,
            'self95': make_self(0.95), 'self99': make_self(0.99), 'ens': v_ens}


def main():
    X, y = load()
    F = features(X, 'full')
    rows = []
    print(f'{"variant":11s} | {"first":>13s} | {"middle":>13s} | {"last":>13s} | '
          f'{"mean mic/mac":>13s} | worst macro')
    for name, fn in VARIANTS.items():
        res = {}
        for sname, (tr, te) in make_splits(len(y)).items():
            res[sname] = score(y[te], fn(F[tr], y[tr], F[te]))
            rows.append(dict(variant=name, split=sname, micro=res[sname][0],
                             macro=res[sname][1]))
        mean = np.mean(list(res.values()), axis=0)
        print(f'{name:11s} | ' + ' | '.join(f'{a:.3f}/{b:.3f}' for a, b in res.values())
              + f' | {mean[0]:.3f}/{mean[1]:.3f} | {min(b for _, b in res.values()):.3f}',
              flush=True)
    with open(OUT, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
