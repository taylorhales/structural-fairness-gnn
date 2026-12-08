# Final report results

Generated 2026-11-21 16:32 by scripts/make_report_results.sh from commit 4a468cc.
WARNING: uncommitted code changes when this ran:
```
?? scripts/report_results.sh
?? src/key_numbers.py
```

Settings: MIMIC-IV baseline graph clinical_knn10 (kNN, k = 10), 5 patient-level splits;
3 training seeds (0-2) for baselines/ and seeds/, seed 0 elsewhere; mismatch from XGBoost
scores; Platt calibration on validation; gate q chosen on validation (tolerance 0.005);
threshold at 80% validation sensitivity.

| Folder | What it supports |
|---|---|
| KEY_NUMBERS.md | Every headline number, each with its source file |
| baselines/ | Main model comparison and Δg with bootstrap CIs, 3 seeds |
| seeds/ | Seed robustness: harm, accuracy, gate, all 15 runs |
| metrics/ | AUROC, AUPRC, specificity/precision at 80% sensitivity, Brier, ECE; CIs (seed 0) |
| mechanism/ | Mismatch mechanism, group-free Δ, gated fallback, trade-off, all 10 graphs |
| robustness/ | Mismatch from MLP / logistic regression; uncalibrated runs |
| sweep/ | Graph-construction sweep: structure, degree-group overlap, Δg |
| why/ | No-graph fairness, why mitigations fail, graph signal (3 datasets) |
| harm/ | Who is harmed: neighbors, body systems, diagnoses (small cells suppressed) |
| tips/ | Papers' original setup; German credit and Credit |
| run_log.txt | Full console output of this run |

All files are aggregate. No patient-level data.
