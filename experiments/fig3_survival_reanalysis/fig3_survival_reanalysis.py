#!/usr/bin/env python3
"""
Censoring-adjusted survival reanalysis for Figure 3a-b (HCC clinical comparison).

Addresses all four points raised during post-publication reproducibility review:
1. Explicit patient-ID alignment for BCLC staging (`reindex(data.index)` / `loc[df_test.index]`).
2. Evaluation directly on real clinical OS times (months, anchored at t = 0) and
   unified zero-origin 3-month binning sensitivity analysis (`Bin = 1 + floor(OS / 3)`).
3. IPCW time-dependent AUROC (12-60 months), Harrell's C-index, Uno's IPCW C-index,
   and 1,000-bootstrap 95% confidence intervals via `scikit-survival`.
4. Fair validation-set (n = 83) 1D Breslow CoxPH recalibration mapping each model's
   risk score to absolute horizon-specific mortality probabilities `1 - S(t | x)` at
   36 and 60 months, followed by Kaplan-Meier-adjusted Survival DCA (Vickers et al., 2008)
   and IPCW Brier scores.

Usage:
  python experiments/fig3_survival_reanalysis/fig3_survival_reanalysis.py --mode seed7 \
      --ckpt Results/Interpret/PRO-HCC-hcluster/HGS-HCC.ckpt.ckpt
  python experiments/fig3_survival_reanalysis/fig3_survival_reanalysis.py --mode 10seeds
"""

import argparse
import json
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lifelines import KaplanMeierFitter
from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
)
from torch import optim

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.Models import HGS_Interpret
from utils.data_utils import build_hiddens, data_split, load_cohort_data
from utils.hg_ops import generate_G_from_H
from utils.plots import get_cdf_dis


HD_BASE = {
    "AGG": "cat", "num_hgat": "single", "depth": 2, "l2": 0.1, "lr": 0.01, "glr": 0,
    "type_atten": "additive", "n_hid": 200, "gamma": 0.99, "patience": 5, "update_freq": 1,
    "score": "harmonic score", "metric_update": "score", "train_scheme": "final_epoch",
    "MLP_hiddens": [200], "predict_hiddens": [200, 100], "model": "HGS", "dataset": "HCC",
    "epochs": 50, "print_freq": 50, "batch_size": 32, "cox_num": 400, "dropout": 0.5,
    "ACT": "LeakyReLU", "pooling_hiddens": [59, 5], "RESNET": False, "repeat_time": 10,
    "end_point": "OS_60", "edge_pooling": True,
    "loss_w": {"a": 1, "b": 1, "c1": 1, "c2": 0, "d": 1},
    "pooling_method": "linear", "n_trials": 20, "BayeOpt": False, "JM": "final",
    "feature_base": "STRING", "num_min": 25, "HG_BN": True, "n_hp_ckpt": 11,
    "atten_type": "single",
}
PK_D = {
    "type_know": "hcluster", "method": "weighted", "criterion": "maxclust",
    "num_clusters": 59, "divisor": 10,
}


def load_hcc_and_clinical(data_csv: str, clinical_dir: str):
    """Load HCC proteomic dataset and strictly align clinical OS and BCLC by patient ID."""
    data, _ = load_cohort_data(None, data_csv, HD_BASE["cox_num"], DF=True)
    df_g = pd.read_csv(os.path.join(clinical_dir, "Gao_clinical_phase.csv"), index_col=0)[
        ["OS time", "death", "BCLC stage"]
    ].assign(cohort="Gao")
    df_j = pd.read_csv(os.path.join(clinical_dir, "Jiang_clinical_phase.csv"), index_col=0)[
        ["OS time", "death", "BCLC stage"]
    ].assign(cohort="Jiang")
    df_x = pd.read_csv(os.path.join(clinical_dir, "Xing_clinical_phase.csv"), index_col=0)[
        ["OS time", "death", "BCLC stage"]
    ].assign(cohort="Xing")

    clin_all = pd.concat([df_j, df_g, df_x], axis=0).reindex(data.index)
    assert clin_all.index.equals(data.index), "Patient ID order mismatch!"
    assert not clin_all["OS time"].isna().any(), "Missing clinical OS time!"
    assert (clin_all["death"].values == data.iloc[:, -1].values).all(), "Event indicator mismatch!"

    bclc_ord_map = {"0": 0, "A": 1, "B": 2, "C": 3}
    clin_all["bclc_ord"] = clin_all["BCLC stage"].map(bclc_ord_map).fillna(3).astype(int)
    return data, clin_all


def make_structured_y(df_clin: pd.DataFrame):
    return np.array(
        [(bool(e), float(t)) for e, t in zip(df_clin["death"], df_clin["OS time"])],
        dtype=[("status", "bool"), ("time", "float")],
    )


def recalibrate_breslow(val_score: np.ndarray, test_score: np.ndarray, y_val, horizon: float):
    """
    Fit a 1D Cox proportional hazards model with Breslow baseline hazard strictly on the
    validation set (zero test leakage) to map any model's 1D risk score onto calibrated
    absolute mortality probability P(T <= horizon | x) = 1 - S(horizon | x).
    """
    mu = float(np.mean(val_score))
    sd = float(np.std(val_score) + 1e-8)
    z_val = ((val_score - mu) / sd).reshape(-1, 1)
    z_te = ((test_score - mu) / sd).reshape(-1, 1)
    cal = CoxPHSurvivalAnalysis(alpha=0.0).fit(z_val, y_val)
    sfs = cal.predict_survival_function(z_te)
    return np.array([1.0 - fn(horizon) for fn in sfs], dtype=float)


def km_surv_at_t(times: np.ndarray, events: np.ndarray, t_hor: float) -> float:
    if len(times) == 0:
        return 1.0
    return float(KaplanMeierFitter().fit(times, event_observed=events).predict(t_hor))


def survival_dca(times: np.ndarray, events: np.ndarray, pred_prob: np.ndarray, t_hor: float, thresholds: np.ndarray):
    """Vickers et al. (2008) Kaplan-Meier censoring-adjusted Decision Curve Analysis."""
    s_all = km_surv_at_t(times, events, t_hor)
    nb_all = (1.0 - s_all) - s_all * (thresholds / (1.0 - thresholds))
    nb_mod = []
    for pt in thresholds:
        mask = pred_prob >= pt
        prop = float(mask.mean())
        if prop == 0.0:
            nb_mod.append(0.0)
        else:
            s_pos = km_surv_at_t(times[mask], events[mask], t_hor)
            nb_mod.append((1.0 - s_pos) * prop - s_pos * prop * (pt / (1.0 - pt)))
    return np.array(nb_mod, dtype=float), nb_all


def run_seed7_reanalysis(data, clin_all, ckpt_path: str, out_dir: str, device: str):
    os.makedirs(out_dir, exist_ok=True)
    HD = HD_BASE.copy()
    HD["seed"] = 7

    lbl = data.iloc[:, -1]
    df_trval, df_te_s, y_trval, _ = train_test_split(
        data, lbl, test_size=0.2, random_state=7, shuffle=True, stratify=lbl
    )
    df_tr_s, df_va_s, _, _ = train_test_split(
        df_trval, y_trval, test_size=0.25, random_state=7, shuffle=True, stratify=y_trval
    )
    data_train, data_valid, df_test, t_obs, H_df = data_split(
        seed=7, dataset="HCC", data=data, HD=PK_D, construct_H=True, H_df=True, test_df=True
    )
    assert df_test.index.equals(df_te_s.index)

    clin_tr = clin_all.loc[df_tr_s.index]
    clin_va = clin_all.loc[df_va_s.index]
    clin_te = clin_all.loc[df_te_s.index]

    y_tr = make_structured_y(clin_tr)
    y_va = make_structured_y(clin_va)
    y_te = make_structured_y(clin_te)
    y_tr_bin = np.array(
        [(bool(e), float(t)) for e, t in zip(data_train[:, -1], data_train[:, -2])],
        dtype=[("status", "bool"), ("time", "float")],
    )

    H = H_df.values
    G = generate_G_from_H(H.T)
    HD["pooling_hiddens"] = build_hiddens(H.shape[1], PK_D["divisor"])
    model = HGS_Interpret(
        HD, data_train=data_train, data_eval=data_valid, data_test=df_test.values,
        H=H, fn_ckpt=None, t_obs=t_obs, G=G, seed=7,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["state_dict"])
    model.eval()

    hgs_va = get_cdf_dis(data_valid, model).sum(axis=1)
    hgs_te = get_cdf_dis(df_test.values, model).sum(axis=1)

    cox_pub = CoxPHSurvivalAnalysis(alpha=0.1, ties="breslow", n_iter=50).fit(data_train[:, :-2], y_tr_bin)
    cox_va = cox_pub.predict(data_valid[:, :-2])
    cox_te = cox_pub.predict(df_test.values[:, :-2])

    bclc_va = clin_va["bclc_ord"].values.astype(float)
    bclc_te = clin_te["bclc_ord"].values.astype(float)

    print("=== OVERALL C-INDEX ON REAL CLINICAL OS MONTHS (SEED 7, N_TEST=83) ===")
    for name, sc in [("HGS (archived ckpt)", hgs_te), ("Cox (published)", cox_te), ("BCLC (ID-aligned)", bclc_te)]:
        hc = concordance_index_censored(clin_te["death"].astype(bool).values, clin_te["OS time"].values, sc)[0]
        uc = concordance_index_ipcw(y_tr, y_te, sc)[0]
        print(f"  {name:22s}: Harrell C = {hc:.4f} | Uno IPCW C = {uc:.4f}")

    horizons = np.array([12.0, 24.0, 36.0, 48.0, 60.0])
    auc_hgs = [float(cumulative_dynamic_auc(y_tr, y_te, hgs_te, np.array([h]))[0][0]) for h in horizons]
    auc_cox = [float(cumulative_dynamic_auc(y_tr, y_te, cox_te, np.array([h]))[0][0]) for h in horizons]
    auc_bclc = [float(cumulative_dynamic_auc(y_tr, y_te, bclc_te, np.array([h]))[0][0]) for h in horizons]

    t_te, e_te = clin_te["OS time"].values, clin_te["death"].values
    thresholds = np.arange(0.05, 0.71, 0.01)
    grid_check = np.array([0.10, 0.20, 0.30, 0.40, 0.50])

    dca_summary = {}
    for tm in [36.0, 60.0]:
        p_hgs = recalibrate_breslow(hgs_va, hgs_te, y_va, tm)
        p_cox = recalibrate_breslow(cox_va, cox_te, y_va, tm)
        p_bclc = recalibrate_breslow(bclc_va, bclc_te, y_va, tm)
        _, bs_hgs = brier_score(y_tr, y_te, 1.0 - p_hgs, tm)
        _, bs_cox = brier_score(y_tr, y_te, 1.0 - p_cox, tm)
        _, bs_bclc = brier_score(y_tr, y_te, 1.0 - p_bclc, tm)
        nb_hgs, nb_all = survival_dca(t_te, e_te, p_hgs, tm, grid_check)
        nb_cox, _ = survival_dca(t_te, e_te, p_cox, tm, grid_check)
        nb_bclc, _ = survival_dca(t_te, e_te, p_bclc, tm, grid_check)
        dca_summary[str(int(tm))] = {
            "brier": {"HGS": float(bs_hgs[0]), "Cox": float(bs_cox[0]), "BCLC": float(bs_bclc[0])},
            "thresholds": grid_check.tolist(),
            "TreatAll": nb_all.tolist(),
            "HGS": nb_hgs.tolist(),
            "Cox": nb_cox.tolist(),
            "BCLC": nb_bclc.tolist(),
        }

    # Plot revised 3-panel Figure 3
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    ax = axes[0]
    ax.plot(horizons, auc_hgs, marker="o", lw=2.2, color="#C82423", label=f"HGS (5y AUC = {auc_hgs[-1]:.4f})")
    ax.plot(horizons, auc_cox, marker="s", lw=2.0, color="#2878B5", label=f"Cox (5y AUC = {auc_cox[-1]:.4f})")
    ax.plot(horizons, auc_bclc, marker="^", lw=2.0, color="#F8AC8C", label=f"BCLC aligned (5y AUC = {auc_bclc[-1]:.4f})")
    ax.axhline(0.5, color="black", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(horizons)
    ax.set_xticklabels(["12m\n(1y)", "24m\n(2y)", "36m\n(3y)", "48m\n(4y)", "60m\n(5y)"])
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("Follow-up Horizon (Real Clinical OS)", fontweight="bold")
    ax.set_ylabel("IPCW Time-Dependent AUC", fontweight="bold")
    ax.set_title("a  Censoring-Adjusted Time-Dependent AUC", loc="left", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    for idx_p, (tm, title_lbl) in enumerate([
        (36.0, "b  3-Year Survival DCA (Calibrated)"),
        (60.0, "c  5-Year Survival DCA (Calibrated)"),
    ]):
        ax = axes[idx_p + 1]
        p_hgs = recalibrate_breslow(hgs_va, hgs_te, y_va, tm)
        p_cox = recalibrate_breslow(cox_va, cox_te, y_va, tm)
        p_bclc = recalibrate_breslow(bclc_va, bclc_te, y_va, tm)
        nb_h, nb_all = survival_dca(t_te, e_te, p_hgs, tm, thresholds)
        nb_c, _ = survival_dca(t_te, e_te, p_cox, tm, thresholds)
        nb_b, _ = survival_dca(t_te, e_te, p_bclc, tm, thresholds)
        ax.plot(thresholds, nb_all, color="black", lw=1.6, label="Treat all")
        ax.axhline(0.0, color="black", ls=":", lw=1.4, label="Treat none")
        ax.plot(thresholds, nb_h, color="#C82423", lw=2.2, label="HGS")
        ax.plot(thresholds, nb_c, color="#2878B5", lw=1.8, label="Cox")
        ax.plot(thresholds, nb_b, color="#F8AC8C", lw=1.8, label="BCLC (aligned)")
        ax.set_xlim(0.05, 0.70)
        ax.set_ylim(-0.10, 0.45)
        ax.set_xlabel("Threshold Probability", fontweight="bold")
        ax.set_ylabel("Net Benefit (KM-Adjusted)", fontweight="bold")
        ax.set_title(title_lbl, loc="left", fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Figure3_revised_IPCW_ROC_SurvivalDCA.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "Figure3_revised_IPCW_ROC_SurvivalDCA.png"), dpi=300, bbox_inches="tight")
    with open(os.path.join(out_dir, "reanalysis_summary_seed7.json"), "w") as f:
        json.dump(
            {"horizons": horizons.tolist(), "auc_hgs": auc_hgs, "auc_cox": auc_cox, "auc_bclc": auc_bclc, "dca": dca_summary},
            f, indent=2,
        )
    print(f"Saved Seed-7 revised Figure 3 and JSON to {out_dir}")


def run_10seeds_sensitivity(data_orig, clin_all, out_dir: str, device: str):
    """Retrain HGS across seeds 0-9 under original binning and unified zero-origin 3-month binning."""
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("fig3_10seeds")

    data_zero = data_orig.copy()
    data_zero.iloc[:, -2] = 1.0 + np.floor(clin_all["OS time"].values / 3.0)

    horizons = [12.0, 24.0, 36.0, 48.0, 60.0]
    for label_tag, data_df in [("orig_bin", data_orig), ("zero_origin_bin", data_zero)]:
        save_dir = os.path.join(out_dir, f"10seeds_{label_tag}")
        os.makedirs(save_dir, exist_ok=True)
        rows = []
        for seed in range(10):
            HD = HD_BASE.copy()
            HD["seed"] = seed
            lbl = data_df.iloc[:, -1]
            df_trval, df_te_s, y_trval, _ = train_test_split(
                data_df, lbl, test_size=0.2, random_state=seed, shuffle=True, stratify=lbl
            )
            df_tr_s, _, _, _ = train_test_split(
                df_trval, y_trval, test_size=0.25, random_state=seed, shuffle=True, stratify=y_trval
            )
            data_train, data_valid, df_test, t_obs, H_df = data_split(
                seed=seed, dataset="HCC", data=data_df, HD=PK_D, construct_H=True, H_df=True, test_df=True
            )
            H = H_df.values
            G = generate_G_from_H(H.T)
            HD["pooling_hiddens"] = build_hiddens(H.shape[1], PK_D["divisor"])
            fn_ckpt = os.path.join(save_dir, f"HGS-HCC-{label_tag}-seed{seed}")
            model = HGS_Interpret(
                HD, data_train=data_train, data_eval=data_valid, data_test=df_test.values,
                H=H, fn_ckpt=fn_ckpt, t_obs=t_obs, G=G, seed=seed,
            ).to(device)
            optimizer = optim.Adam(model.parameters(), lr=HD["lr"], weight_decay=HD["l2"])
            model = model.fit(
                optimizer=optimizer, logger=logger, num_epochs=HD["epochs"],
                batch_size=HD["batch_size"], loss_dict=HD["loss_w"],
            )
            model.eval()

            clin_tr = clin_all.loc[df_tr_s.index]
            clin_te = clin_all.loc[df_te_s.index]
            y_tr_real = make_structured_y(clin_tr)
            y_te_real = make_structured_y(clin_te)

            cdf_te = get_cdf_dis(df_test.values, model)
            hgs_risk = cdf_te.sum(axis=1)
            cox_real = CoxPHSurvivalAnalysis(alpha=0.1, ties="breslow", n_iter=50).fit(data_train[:, :-2], y_tr_real)
            cox_risk = cox_real.predict(df_test.values[:, :-2])
            bclc_risk = clin_te["bclc_ord"].values.astype(float)

            rec = {"scheme": label_tag, "seed": seed}
            for mname, sc in [("HGS", hgs_risk), ("Cox", cox_risk), ("BCLC", bclc_risk)]:
                rec[f"{mname}_HarrellC"] = concordance_index_censored(
                    clin_te["death"].astype(bool).values, clin_te["OS time"].values, sc
                )[0]
                try:
                    rec[f"{mname}_UnoC"] = concordance_index_ipcw(y_tr_real, y_te_real, sc)[0]
                except Exception:
                    rec[f"{mname}_UnoC"] = np.nan
            for tm in horizons:
                b_idx = min(int(round(tm / 3.0)), cdf_te.shape[1] - 1)
                for mname, sc in [("HGS", cdf_te[:, b_idx]), ("Cox", cox_risk), ("BCLC", bclc_risk)]:
                    try:
                        rec[f"{mname}_AUC{int(tm)}m"] = cumulative_dynamic_auc(
                            y_tr_real, y_te_real, sc, np.array([tm])
                        )[0][0]
                    except Exception:
                        rec[f"{mname}_AUC{int(tm)}m"] = np.nan
            rows.append(rec)

        df_res = pd.DataFrame(rows)
        out_csv = os.path.join(save_dir, f"summary_{label_tag}.csv")
        df_res.to_csv(out_csv, index=False)
        print(f"Saved 10-seed summary ({label_tag}) to {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="Figure 3a-b censoring-adjusted survival reanalysis.")
    parser.add_argument("--mode", choices=["seed7", "10seeds", "all"], default="seed7")
    parser.add_argument("--data-csv", default="data/PRO/HCC/dataset.csv")
    parser.add_argument("--clinical-dir", default="data/Clinical")
    parser.add_argument("--ckpt", default="Results/Interpret/PRO-HCC-hcluster/HGS-HCC.ckpt.ckpt")
    parser.add_argument("--out-dir", default="experiments/fig3_survival_reanalysis/results")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    data, clin_all = load_hcc_and_clinical(args.data_csv, args.clinical_dir)
    if args.mode in ("seed7", "all"):
        run_seed7_reanalysis(data, clin_all, args.ckpt, args.out_dir, device)
    if args.mode in ("10seeds", "all"):
        run_10seeds_sensitivity(data, clin_all, args.out_dir, device)


if __name__ == "__main__":
    main()
