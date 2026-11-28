# Report figures and tables

`make_figures.py` builds everything from saved results; it retrains nothing.
Run from `case-study-1/`:

```
python figures/make_figures.py
```

Output goes to `out/` (PDF + 300-dpi PNG for figures, CSV for tables).

| Output | Source |
|--------|--------|
| `fig1_log_constant`: LR AUC and TPR vs log constant c | `../anthony/experiments/nontree/results.jsonl` (train1, 5 × 10-fold CV) |
| `figA_rf_max_features` (optional): RF AUC and TPR vs max_features | `../anthony/experiments/final/inclass_screen.jsonl` (train1, 10 × 10-fold CV) |
| `table1_experiments`: preprocessing and model-family experiments | Block A: `nontree/results.jsonl`. Block B: `final/report_inclass_strict.txt`, cross-checked against `inclass_screen.jsonl` |
| `table2_final`: final ensemble vs simpler alternatives | `../final/cache/{A,B,C,C0}.npz` (train1 + train2, 10 × 10-fold CV) |

`final/cache/` is gitignored. Regenerate it with
`python final/evaluate.py <ID> final/candidates/<file>.py` from `case-study-1/`.
