# Experiment history

What we actually tried, in order, with the numbers we observed and where
they came from. Everything before Oct 29 used spamTrain1 only (1500 emails).
"AUC / TPR" means AUC and TPR at 1% FPR from repeated stratified 10-fold CV
(5 or 10 repeats) unless stated otherwise.

## Phase 1: feature transforms and missing values (Anthony, ~Oct 23)

Source: `anthony/experiments/nontree/e1.log`, `e2.log`, `NOTES.md`

| What we tried (all logistic regression, C=1) | AUC / TPR |
|---|---|
| Raw features, mean imputation | 0.893 / 0.32 |
| log(1 + 10x) | 0.898 / 0.32 |
| log(1 + 100x) | 0.910 / 0.40 |
| log(1 + 1000x) | 0.920 / 0.41 |
| **log(1 + 10,000x)** | **0.922 / 0.51** |
| sqrt(x) | 0.917 / 0.43 |
| Quantile transform | 0.918 / 0.49 |
| Presence flags only (word appears yes/no) | 0.916 / 0.45 |
| log + presence flags | ~0.918 / 0.42–0.45 |
| log + aggregate features (totals) | 0.910 / 0.44 |
| Missing filled with median | 0.907 / 0.32 |
| Missing filled with 0 | 0.906 / 0.31 |
| Missing-value indicator features | 0.905 / 0.37 |
| Iterative imputation (predict missing from other words) | 0.920 / 0.44 (same as mean fill, 40x slower) |

**Decision:** log(1 + 10,000x), mean imputation computed on training data,
no extra features. Each larger log constant helped until 10,000.

## Phase 2: screening model families (Anthony, Oct 23–24)

Sources: `anthony/experiments/trees/summary.md`, `nontree/NOTES.md`,
`final/report_inclass_strict.txt`

Course models (10 repeats):

| Model | AUC / TPR | Notes |
|---|---|---|
| Logistic regression | 0.922 / 0.53 | |
| SVM, RBF, on log features | 0.923 / 0.49 | |
| SVM, RBF, on sqrt features | 0.919 / 0.53 | |
| Linear SVM | 0.922 / 0.52 | |
| ADALINE (ridge) | 0.918 / 0.52 | |
| Perceptron | 0.917 / 0.49 | unstable across repeats |
| kNN (k=151) | 0.904 / 0.49 | |
| Decision tree (depth 8) | 0.861 / 0.20 | |
| Random forest, max_features=1 | 0.917 / 0.54 | best TPR of the course models |
| AdaBoost on stumps | 0.918 / 0.46 | |

Beyond the course list (5 or 10 repeats):

| Model | AUC / TPR | Notes |
|---|---|---|
| Spline logistic regression | 0.925 / 0.49 | best single AUC |
| MLP (16 units, strong regularization) | 0.923 / 0.56 | best single TPR |
| MLP (32 units, weak regularization) | 0.876 / 0.40 | overfit (from Ethan's bagging screen) |
| Gradient boosting, 4-leaf trees | 0.921 / 0.50 | deeper trees did worse |
| Gradient boosting, defaults | 0.915 / 0.46 | |
| Random forest with sqrt features per split | 0.909 / 0.46 | max_features=1 was better |
| Trees with 0 or median fill instead of NaN | ~0.905 / 0.36–0.41 | leaving NaN was better |

**Takeaway:** the best models were all near 0.92 AUC. Linear and additive
models did as well as anything, and shallow trees beat deep ones.

## Phase 3: choosing an ensemble (Anthony, Oct 24)

Source: `anthony/experiments/final/report_inclass_strict.txt`, `README.md`

- Scored all 385 equal-weight combinations of 2–4 course models. Random
  forest + linear models were at the top (e.g. LR + SVM + RF: 0.925 / 0.56).
- **Selection check:** picking the best combination on one half of the data
  and scoring it on the other half gave 0.921 / 0.53. Averaging all models
  with no selection gave 0.922 / 0.54. So searching combinations mostly
  found luck.
- **Decision:** a small ensemble of different model types, LR + RBF SVM +
  RF, equal weights.

## Phase 4: our own follow-up screens (Ethan, Oct 26)

Sources: `ethan/results/ensemble_screen.txt`, `classweight_screen.txt`,
`bagging_screen.jsonl`

| What we tried | Result vs LR + SVM + RF (0.924 / 0.57) |
|---|---|
| Add a bagged MLP | same (0.924 / 0.57) |
| Bagged versions of LR and SVM | TPR −0.013, AUC same |
| Best bagged model of each family | AUC +0.001, TPR −0.034 |
| Weight non-spam 2x in training | TPR −0.009 |
| Weight non-spam 4x in training | AUC −0.001, TPR −0.019 |

**Decision:** no bagging and no class weights. Nothing beat the plain
three-model ensemble on TPR.

## Phase 5: finishing the pre-submission model (Anthony, Oct 26)

Source: git history

- **Combining scores:** switched from percentile mapping to z-scores, using
  each model's 5-fold CV scores on the training data. Same AUC (0.925), TPR
  0.530 → 0.538, and simpler to explain.
- **Tuned settings:** LR C=1, SVM C=50 and gamma=0.002, RF 3000 trees.
  Chosen on 20 repeats of 10-fold CV and checked on 20 fresh repeats: TPR
  0.580 → 0.592 (better in 18/20), AUC 0.9249 → 0.9252.
- Pre-submitted Oct 26. **Result: 3rd of ~23**, AUC 0.889 / TPR 0.400 on
  spamTrain2. [Confirm against the leaderboard.]

## Phase 6: after spamTrain2 was released (Oct 29–30)

Sources: `final/RESULTS.md`, analysis in this session

- **Compared the two sets:** same distributions, no duplicates, missing
  values at a flat 20% unrelated to the label. Combined them for 3000 emails.
- **Same model, both directions:** train1 → train2 gives 0.889 / 0.400,
  train2 → train1 gives 0.925 / 0.512. So spamTrain2 is the harder set, and
  test-set noise is large.
- **Wrote the plan and decision rule before testing.**
- **Final comparison, 3000 emails, 10x10 CV:**

| Model | AUC / TPR | Outcome |
|---|---|---|
| LR alone | 0.908 / 0.469 | reference |
| LR averaged over 3 transforms | 0.905 / 0.401 | worse on everything |
| LR + RF | 0.910 / 0.494 | rejected: TPR fell by 0.037 on train1 → train2 |
| **LR + SVM + RF** | **0.911 / 0.473** | **kept**: AUC better than LR in 10/10 repeats |

- **Final decision:** submit the pre-submission model unchanged. It is
  retrained on all 3000 emails when graded.
