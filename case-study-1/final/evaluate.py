"""Evaluate one candidate classifySpam.py on train1 + train2.

Usage (from case-study-1/):
    python final/evaluate.py <candidate_id> <path/to/classifySpam.py>

Runs the candidate's own predictTest:
  - 10 repeats x stratified 10-fold CV on train1 + train2 (same splits for
    every candidate), metrics on the pooled out-of-fold scores per repeat
  - train1 -> train2 and train2 -> train1 (veto only)
  - one timed predictTest trained on all 3000 emails
Scores go to final/cache/<candidate_id>.npz and a summary line to stdout.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
N_REPEATS = 10
N_FOLDS = 10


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


def loadCandidate(path, singleThreaded):
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if singleThreaded and hasattr(module, "makeModel"):
        # Folds already run in parallel; n_jobs does not change the fitted
        # models (seeds are fixed), only how many cores one fit uses.
        originalMakeModel = module.makeModel

        def makeModel(name):
            model = originalMakeModel(name)
            nJobsParams = {k: 1 for k in model.get_params() if k.endswith("n_jobs")}
            return model.set_params(**nJobsParams)

        module.makeModel = makeModel
    return module


def runFold(path, trainFeatures, trainLabels, testFeatures):
    module = loadCandidate(path, singleThreaded=True)
    return module.predictTest(trainFeatures, trainLabels, testFeatures)


def loadData():
    train1 = np.loadtxt(DATA / "spamTrain1.csv", delimiter=",")
    train2 = np.loadtxt(DATA / "spamTrain2.csv", delimiter=",")
    return train1[:, :-1], train1[:, -1], train2[:, :-1], train2[:, -1]


def main(candidateId, path):
    path = str(Path(path).resolve())
    features1, labels1, features2, labels2 = loadData()
    features = np.r_[features1, features2]
    labels = np.r_[labels1, labels2]

    jobs = [(features1, labels1, features2), (features2, labels2, features1)]
    foldIndices = []
    for repeat in range(N_REPEATS):
        folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=repeat)
        for trainIndices, testIndices in folds.split(features, labels):
            jobs.append((features[trainIndices], labels[trainIndices],
                         features[testIndices]))
            foldIndices.append((repeat, testIndices))

    start = time.time()
    results = Parallel(n_jobs=-1)(delayed(runFold)(path, *job) for job in jobs)
    parallelSeconds = time.time() - start

    scores12, scores21 = results[0], results[1]
    oofScores = np.empty((N_REPEATS, len(labels)))
    for (repeat, testIndices), scores in zip(foldIndices, results[2:]):
        oofScores[repeat, testIndices] = scores

    aucs = np.array([roc_auc_score(labels, s) for s in oofScores])
    tprs = np.array([tprAtFPR(labels, s) for s in oofScores])

    # Timed run as the grader does it: all 3000 emails, candidate's own n_jobs
    module = loadCandidate(path, singleThreaded=False)
    start = time.time()
    module.predictTest(features, labels, features2)
    fullSeconds = time.time() - start

    (HERE / "cache").mkdir(exist_ok=True)
    np.savez(HERE / "cache" / f"{candidateId}.npz", oof=oofScores,
             scores12=scores12, scores21=scores21, aucs=aucs, tprs=tprs)

    print(f"{candidateId}")
    print(f"  CV 10x10 on 3000: AUC {aucs.mean():.4f} ± {aucs.std():.4f}   "
          f"TPR@1% {tprs.mean():.3f} ± {tprs.std():.3f}")
    print(f"  train1 -> train2: AUC {roc_auc_score(labels2, scores12):.4f}   "
          f"TPR@1% {tprAtFPR(labels2, scores12):.3f}")
    print(f"  train2 -> train1: AUC {roc_auc_score(labels1, scores21):.4f}   "
          f"TPR@1% {tprAtFPR(labels1, scores21):.3f}")
    print(f"  predictTest on 3000 emails: {fullSeconds:.0f}s   "
          f"(all CV runs: {parallelSeconds:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
