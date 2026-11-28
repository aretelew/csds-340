"""Compare candidates against a reference: mean difference, paired wins over
CV repeats, share of bootstrap resamples won, and both cross-set differences.

Usage (from case-study-1/):
    python final/compare.py <reference_id> <candidate_id> [<candidate_id> ...]

Uses the scores saved by evaluate.py in final/cache/.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluate import loadData, tprAtFPR

HERE = Path(__file__).resolve().parent
N_BOOTSTRAP = 1000


def load(candidateId):
    return np.load(HERE / "cache" / f"{candidateId}.npz")


def bootstrapWinFraction(labels, candidateScores, referenceScores, metric, rng):
    """Fraction of resamples of the emails where the candidate beats the
    reference, pooled over all CV repeats."""
    wins = 0
    total = 0
    for candidateRepeat, referenceRepeat in zip(candidateScores, referenceScores):
        for _ in range(N_BOOTSTRAP // len(candidateScores)):
            sample = rng.integers(0, len(labels), len(labels))
            difference = (metric(labels[sample], candidateRepeat[sample])
                          - metric(labels[sample], referenceRepeat[sample]))
            wins += difference > 0
            total += 1
    return wins / total


def main(referenceId, candidateIds):
    features1, labels1, features2, labels2 = loadData()
    labels = np.r_[labels1, labels2]
    reference = load(referenceId)
    rng = np.random.default_rng(0)

    for candidateId in candidateIds:
        candidate = load(candidateId)
        print(f"{candidateId} vs {referenceId}")
        for metricName, metric, key in [("AUC", roc_auc_score, "aucs"),
                                        ("TPR@1%", tprAtFPR, "tprs")]:
            difference = candidate[key] - reference[key]
            winFraction = bootstrapWinFraction(labels, candidate["oof"],
                                               reference["oof"], metric, rng)
            cross12 = (metric(labels2, candidate["scores12"])
                       - metric(labels2, reference["scores12"]))
            cross21 = (metric(labels1, candidate["scores21"])
                       - metric(labels1, reference["scores21"]))
            print(f"  {metricName:<7} mean diff {difference.mean():+.4f}   "
                  f"repeat wins {np.sum(difference > 0)}/{len(difference)}   "
                  f"bootstrap wins {winFraction:.0%}   "
                  f"cross-set diffs {cross12:+.4f} (1->2) {cross21:+.4f} (2->1)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
