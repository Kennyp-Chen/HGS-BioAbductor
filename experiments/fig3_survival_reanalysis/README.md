# Figure 3a–b Survival Reanalysis Review Branch (`fix/fig3-survival-reanalysis`)

> **Transparency Note**: The default published branch (`HGS-BioAbductor`, commit `4913f87`) has been intentionally left **untouched** so that external reviewers and readers can verify the exact original implementation alongside the corrected survival reanalysis in this branch.

---

## Summary of Corrections Implemented in This Branch

1. **BCLC Patient-ID Alignment (`notebook/1_experiment_plots.ipynb` Cell 17 & `fig3_survival_reanalysis.py`)**:
   - Explicitly reindexes concatenated BCLC staging (`Jiang`, `Gao`, `Xing`) onto `df_test.index` (with strict index-equality and non-null assertions), fixing the alignment bug that caused the published BCLC 5-year naive binary AUROC of `0.4013` (correctly aligned naive binary AUROC: `0.6409`).
2. **Real Clinical OS Months & Unified Zero-Origin 3-Month Binning (`DataPreprocess/Preprocess/DATA_preprocess.py` & `fig3_survival_reanalysis.py`)**:
   - All survival evaluations (Harrell's C, Uno's IPCW C, IPCW time-dependent AUROC, Survival DCA, IPCW Brier score) are computed directly on **real clinical OS times in months** (anchored at $t = 0$).
   - Adds `zero_origin=True` support (`Bin = 1 + floor(OS_months / 3)`) to `discrete_time_bin` and includes 10-seed sensitivity analyses comparing legacy cohort-minimum binning (`orig_bin`) vs. unified zero-origin binning (`zero_origin_bin`).
3. **Censoring-Adjusted Time-Dependent AUROC (12–60 Months)**:
   - Replaces unadjusted 5-year binary ROC with `scikit-survival`'s `cumulative_dynamic_auc` (IPCW) across 12, 24, 36, 48, and 60 months—explicitly including **36 months** (where all three cohorts—Gao, Jiang, Xing—have active follow-up; 38/83 test patients at risk) alongside 60 months.
4. **Validation-Recalibrated Kaplan–Meier Survival DCA & IPCW Brier Scores (36m & 60m)**:
   - Applies identical **1D Breslow CoxPH recalibration strictly on the validation set (`n = 83`)** (zero test leakage) to map each model's risk score onto calibrated horizon-specific absolute mortality probabilities $\hat{p}_i(t) = 1 - \hat{S}(t \mid x_i)$ at 36 and 60 months, followed by Vickers et al. (2008) Kaplan–Meier-adjusted net benefit and IPCW Brier score evaluation on the held-out test set (`n = 83`).

---

## Quantitative Summary (Precomputed Results Included in `results/`)

### Seed-7 Archived Checkpoint (`HGS-HCC.ckpt`, Held-out Test Set $n = 83$, 28 Deaths)

| Model | Harrell's C | Uno IPCW C | 12m AUC | 24m AUC | 36m AUC | 48m AUC | 60m AUC | 36m Brier | 60m Brier |
|---|---|---|---|---|---|---|---|---|---|
| **HGS (archived ckpt)** | **0.7828** | **0.7794** | 0.9305 | 0.7932 | **0.7917** | **0.8160** | **0.8642** | **0.1781** | **0.1622** |
| **Cox (published)** | 0.7720 | 0.7340 | **0.9511** | **0.8399** | 0.7279 | 0.7013 | 0.7529 | 0.1957 | 0.2308 |
| **BCLC (ID-aligned)** | 0.6414 | 0.5978 | 0.6286 | 0.6363 | 0.7106 | 0.7405 | 0.7053 | 0.1976 | 0.2177 |

### 10-Seed Sensitivity Analysis (Seeds 0–9, Real Clinical OS Months)

| Binning Scheme | HGS Harrell's C | Cox Harrell's C | BCLC Harrell's C | HGS Uno C | HGS 36m AUC | HGS 60m AUC |
|---|---|---|---|---|---|---|
| `orig_bin` (legacy cohort-min) | **0.7506 ± 0.0553** | 0.6678 ± 0.0545 | 0.6940 ± 0.0343 | **0.7417 ± 0.0684** | **0.7618 ± 0.0596** | **0.8442 ± 0.0695** |
| `zero_origin_bin` ($t=0$ unified) | **0.7479 ± 0.0504** | 0.6678 ± 0.0545 | 0.6940 ± 0.0343 | **0.7367 ± 0.0663** | **0.7481 ± 0.0574** | **0.8392 ± 0.0599** |

---

## Included Files in `results/`

- `results/Figure3_Before_vs_After_Comparison.pdf` / `.png` — Side-by-side comparison of published vs. revised Figure 3a–b
- `results/Figure3_revised_IPCW_ROC_SurvivalDCA.pdf` / `.png` — High-resolution revised 3-panel Figure 3 (IPCW AUC 12–60m + 36m & 60m Calibrated Survival DCA)
- `results/reanalysis_summary_seed7.json` — Exact numeric outputs for Seed 7
- `results/summary_orig_bin.csv` — Per-seed metrics across seeds 0–9 (original binning)
- `results/summary_zero_origin_bin.csv` — Per-seed metrics across seeds 0–9 (unified zero-origin 3-month binning)

## How to Reproduce

```bash
# Seed-7 reanalysis from archived HGS-HCC.ckpt
python experiments/fig3_survival_reanalysis/fig3_survival_reanalysis.py \
  --mode seed7 \
  --ckpt Results/Interpret/PRO-HCC-hcluster/HGS-HCC.ckpt.ckpt

# Full 10-seed sensitivity analysis (original + zero-origin binning)
python experiments/fig3_survival_reanalysis/fig3_survival_reanalysis.py --mode 10seeds
```
