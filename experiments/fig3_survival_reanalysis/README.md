# Figure 3a–b Survival Reanalysis Review Branch (`fix/fig3-survival-reanalysis`)

> **Transparency Note**: The default published branch (`HGS-BioAbductor`, commit `4913f87`) has been intentionally left **untouched** so that external reviewers and readers can verify the exact original implementation alongside the corrected survival reanalysis in this branch.

---

## Summary of Corrections & Sensitivity Analyses Included in This Branch

1. **BCLC Patient-ID Alignment (`notebook/1_experiment_plots.ipynb` Cell 17 & `fig3_survival_reanalysis.py`)**:
   - Explicitly reindexes concatenated BCLC staging (`Jiang`, `Gao`, `Xing`) onto `df_test.index` with strict assertions, fixing the cohort-order misalignment (`0.4013` → `0.6409` naive binary AUROC).
2. **Real Clinical OS Months & Unified Zero-Origin 3-Month Binning (`DataPreprocess/Preprocess/DATA_preprocess.py`)**:
   - All survival evaluations use **real clinical OS times in months** (anchored at $t = 0$).
   - Adds `zero_origin=True` (`Bin = 1 + floor(OS_months / 3)`) alongside legacy cohort-minimum binning (`orig_bin`) across all 10 random splits (seeds 0–9).
3. **Censoring-Adjusted Time-Dependent AUROC (12–60m) & 1,000-Bootstrap CIs (`fig3_bootstrap_and_sensitivity.py`)**:
   - Computes Harrell's C, Uno's IPCW C, IPCW time-dependent AUROC (12/24/36/48/60m), and 1,000-bootstrap 95% confidence intervals and paired $\Delta$AUC two-sided p-values.
4. **Cohort-Positivity Sensitivity Analysis: Jiang + Xing Only (Excluding Gao) (`fig3_bootstrap_and_sensitivity.py`)**:
   - Holds all fitted models fixed and restricts both evaluation and IPCW censoring-weight estimation strictly to the **Jiang and Xing** cohorts (excluding Gao, whose maximum follow-up is `49.83` months).
5. **Validation-Recalibrated Kaplan–Meier Survival DCA & 10-Seed Robustness (`fig3_survival_reanalysis.py`, `fig3_bootstrap_and_sensitivity.py`, `plot_fig3_and_supp18.py`)**:
   - Applies 1D Breslow CoxPH recalibration strictly on each split's validation set (`n = 83`) to map risk scores to absolute 36m and 60m mortality probabilities $\hat{p}_i(t) = 1 - \hat{S}(t \mid x_i)$, followed by Vickers et al. (2008) KM-adjusted net benefit and IPCW Brier scores across both Seed 7 and all 10 splits.

---

## Quantitative Summary (All 10-Seed Means ± Sample SD [`ddof = 1`] Verified Directly from CSVs)

### Table 1: Seed-7 Archived Checkpoint (`HGS-HCC.ckpt`) — Pooled ($n = 83$) vs. Jiang + Xing Only ($n = 48$)

| Evaluation Set | Model | Harrell's C | Uno IPCW C | 12m AUC | 24m AUC | 36m AUC | 48m AUC | 60m AUC | 60m Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled ($n=83$)** | **HGS (archived)** | **0.7828** | **0.7794** | 0.9305 | 0.7932 | **0.7917** | **0.8160** | **0.8642** | **0.1622** |
| | Cox (published) | 0.7720 | 0.7340 | **0.9511** | **0.8399** | 0.7279 | 0.7013 | 0.7529 | 0.2308 |
| | BCLC (ID-aligned) | 0.6414 | 0.5978 | 0.6286 | 0.6363 | 0.7106 | 0.7405 | 0.7053 | 0.2177 |
| **Jiang + Xing Only ($n=48$)** | **HGS (archived)** | **0.7971** | **0.7795** | **1.0000** | 0.7735 | **0.7928** | **0.7911** | **0.8485** | — |
| | Cox (published) | 0.7741 | 0.7222 | 0.9852 | **0.8254** | 0.6357 | 0.6565 | 0.7159 | — |
| | BCLC (ID-aligned) | 0.7123 | 0.6611 | 0.8924 | 0.6965 | 0.7228 | 0.7121 | 0.6798 | — |

### Table 2: 10-Seed Sensitivity Analysis (Seeds 0–9, Real Clinical OS Months, Sample SD `ddof = 1`)

| Evaluation Set / Binning | Model | Harrell's C | Uno IPCW C | 12m AUC | 24m AUC | 36m AUC | 48m AUC | 60m AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Pooled (`orig_bin`)** | **HGS** | **0.7506 ± 0.0553** | **0.7417 ± 0.0670** | **0.8465 ± 0.0534** | **0.7915 ± 0.0662** | 0.7429 ± 0.0751 | **0.8035 ± 0.0753** | **0.8575 ± 0.0694** |
| **Pooled (`zero_origin_bin`)** | **HGS** | **0.7479 ± 0.0504** | **0.7367 ± 0.0607** | **0.8416 ± 0.0646** | **0.8001 ± 0.0644** | **0.7481 ± 0.0658** | **0.8031 ± 0.0681** | **0.8392 ± 0.0788** |
| | Cox (`real-OS`) | 0.6678 ± 0.0545 | 0.6568 ± 0.0547 | 0.7677 ± 0.0809 | 0.7135 ± 0.0693 | 0.6524 ± 0.0816 | 0.6459 ± 0.0830 | 0.6919 ± 0.1031 |
| | BCLC (ID-aligned) | 0.6940 ± 0.0343 | 0.6642 ± 0.0436 | 0.7155 ± 0.0744 | 0.7294 ± 0.0462 | 0.7467 ± 0.0379 | 0.7818 ± 0.0572 | 0.7989 ± 0.0647 |
| **Jiang + Xing Only (`orig_bin`)** | **HGS (sum-CDF)** | **0.7671 ± 0.0561** | **0.7393 ± 0.0663** | **0.8705 ± 0.0647** | **0.8152 ± 0.0887** | **0.7388 ± 0.0848** | **0.7905 ± 0.0706** | **0.8528 ± 0.0701** |
| **Jiang + Xing Only (`zero_origin_bin`)** | **HGS (sum-CDF)** | **0.7659 ± 0.0491** | **0.7339 ± 0.0655** | **0.8632 ± 0.0715** | **0.8240 ± 0.0823** | **0.7433 ± 0.0737** | **0.7659 ± 0.0883** | **0.8275 ± 0.0858** |
| | Cox (`real-OS`) | 0.6903 ± 0.0640 | 0.6522 ± 0.0726 | 0.8414 ± 0.0712 | 0.7347 ± 0.0954 | 0.6312 ± 0.0798 | 0.6313 ± 0.0764 | 0.6827 ± 0.1048 |
| | BCLC (ID-aligned) | 0.7092 ± 0.0464 | 0.6754 ± 0.0443 | 0.7758 ± 0.1027 | 0.7484 ± 0.0663 | 0.7302 ± 0.0463 | 0.7351 ± 0.0596 | 0.7556 ± 0.0683 |

### Table 3: 10-Seed Multi-Split Validation-Recalibrated Survival DCA & IPCW Brier Scores (Unified Zero-Origin Binning)

| Horizon | Model | IPCW Brier | NB @ $p_t=0.20$ | NB @ $p_t=0.30$ | NB @ $p_t=0.40$ | NB @ $p_t=0.50$ |
|---|---|---:|---:|---:|---:|---:|
| **36 months** | HGS (cal) | 0.1930 ± 0.0138 | **+0.1736 ± 0.0405** | +0.1324 ± 0.0451 | +0.0877 ± 0.0480 | +0.0255 ± 0.0406 |
| | Cox (cal) | 0.2053 ± 0.0191 | +0.1595 ± 0.0202 | +0.0845 ± 0.0484 | +0.0464 ± 0.0481 | +0.0277 ± 0.0471 |
| | BCLC (cal) | **0.1838 ± 0.0130** | +0.1544 ± 0.0205 | **+0.1365 ± 0.0320** | **+0.0955 ± 0.0260** | **+0.0548 ± 0.0398** |
| **60 months** | **HGS (cal)** | **0.1717 ± 0.0315** | **+0.2531 ± 0.0244** | **+0.1913 ± 0.0446** | **+0.1644 ± 0.0505** | **+0.1076 ± 0.0519** |
| *(60m `orig_bin`)* | *HGS (cal)* | *0.1674 ± 0.0372* | *+0.2457 ± 0.0243* | *+0.2084 ± 0.0469* | *+0.1609 ± 0.0553* | *+0.1121 ± 0.0762* |
| | Cox (cal) | 0.2143 ± 0.0363 | +0.2453 ± 0.0269 | +0.1439 ± 0.0570 | +0.1009 ± 0.0675 | +0.0668 ± 0.0524 |
| | BCLC (cal) | 0.1820 ± 0.0350 | +0.2393 ± 0.0374 | +0.1529 ± 0.0248 | +0.1330 ± 0.0450 | +0.0885 ± 0.0444 |

---

## Included Files in `results/`

- `results/Figure3ab_revised_2panel.pdf` / `.png` — Revised 2-panel Main Figure 3a–b (12–60m IPCW AUROC + 5-year calibrated Survival DCA)
- `results/Figure3_Before_vs_After_Comparison_2panel.pdf` / `.png` — Side-by-side comparison of published vs. revised 2-panel Figure 3a–b
- `results/Supplementary_Fig18_HCC_Survival_Sensitivity.pdf` / `.png` — 4-panel Supplementary Fig. 18 (Seed-7 3y DCA, 10-seed 3y & 5y DCA, Jiang + Xing-only sensitivity)
- `results/reanalysis_summary_seed7.json` & `results/round2_polina_full_results.json` — Complete JSON outputs including 1,000-bootstrap 95% CIs and paired $\Delta$AUC p-values
- `results/summary_orig_bin.csv` & `results/summary_zero_origin_bin.csv` — 10-seed pooled summaries
- `results/summary_jiang_xing_only_orig_bin.csv` & `results/summary_jiang_xing_only_zero_origin_bin.csv` — 10-seed Jiang + Xing-only (Gao excluded) summaries

## Scripts & Reproducibility

```bash
# Seed-7 reanalysis & 10-seed retraining (orig_bin + zero_origin_bin)
python experiments/fig3_survival_reanalysis/fig3_survival_reanalysis.py --mode all

# 1,000-bootstrap CIs, Jiang+Xing-only sensitivity & 10-seed Survival DCA
PYTHONPATH=. python experiments/fig3_survival_reanalysis/fig3_bootstrap_and_sensitivity.py

# Regenerate 2-panel Main Figure 3a-b and 4-panel Supplementary Fig. 18
PYTHONPATH=. python experiments/fig3_survival_reanalysis/plot_fig3_and_supp18.py
```
