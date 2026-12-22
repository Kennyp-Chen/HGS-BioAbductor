import os, json, torch
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
)
from models.Models import HGS_Interpret
from utils.data_utils import build_hiddens, data_split, load_cohort_data
from utils.hg_ops import generate_G_from_H
from utils.plots import get_cdf_dis

torch.cuda.set_device('cuda:0')
out_dir = 'Results/AuthorCorrection_2026/round2_polina'
os.makedirs(out_dir, exist_ok=True)

HD_BASE = {
    'AGG': 'cat', 'num_hgat': 'single', 'depth': 2, 'l2': 0.1, 'lr': 0.01, 'glr': 0,
    'type_atten': 'additive', 'n_hid': 200, 'gamma': 0.99, 'patience': 5, 'update_freq': 1,
    'score': 'harmonic score', 'metric_update': 'score', 'train_scheme': 'final_epoch',
    'MLP_hiddens': [200], 'predict_hiddens': [200, 100], 'model': 'HGS', 'dataset': 'HCC',
    'epochs': 50, 'print_freq': 50, 'batch_size': 32, 'cox_num': 400, 'dropout': 0.5,
    'ACT': 'LeakyReLU', 'pooling_hiddens': [59, 5], 'RESNET': False, 'repeat_time': 10,
    'end_point': 'OS_60', 'edge_pooling': True,
    'loss_w': {'a': 1, 'b': 1, 'c1': 1, 'c2': 0, 'd': 1},
    'pooling_method': 'linear', 'n_trials': 20, 'BayeOpt': False, 'JM': 'final',
    'feature_base': 'STRING', 'num_min': 25, 'HG_BN': True, 'n_hp_ckpt': 11,
    'atten_type': 'single',
}
PK_D = {'type_know': 'hcluster', 'method': 'weighted', 'criterion': 'maxclust', 'num_clusters': 59, 'divisor': 10}

data_orig, _ = load_cohort_data(None, 'data/PRO/HCC/dataset.csv', 400, DF=True)
df_g = pd.read_csv('data/Clinical/Gao_clinical_phase.csv', index_col=0)[['OS time', 'death', 'BCLC stage']].assign(cohort='Gao')
df_j = pd.read_csv('data/Clinical/Jiang_clinical_phase.csv', index_col=0)[['OS time', 'death', 'BCLC stage']].assign(cohort='Jiang')
df_x = pd.read_csv('data/Clinical/Xing_clinical_phase.csv', index_col=0)[['OS time', 'death', 'BCLC stage']].assign(cohort='Xing')
clin_all = pd.concat([df_j, df_g, df_x], axis=0).reindex(data_orig.index)
clin_all['bclc_ord'] = clin_all['BCLC stage'].map({'0': 0, 'A': 1, 'B': 2, 'C': 3}).fillna(3).astype(int)

data_zero = data_orig.copy()
data_zero.iloc[:, -2] = 1.0 + np.floor(clin_all['OS time'].values / 3.0)

def make_y(df_c):
    return np.array([(bool(e), float(t)) for e, t in zip(df_c['death'], df_c['OS time'])], dtype=[('status', 'bool'), ('time', 'float')])

def recalibrate_breslow(val_score, test_score, y_val, horizon):
    mu, sd = float(np.mean(val_score)), float(np.std(val_score) + 1e-8)
    z_val = ((val_score - mu) / sd).reshape(-1, 1)
    z_te = ((test_score - mu) / sd).reshape(-1, 1)
    cal = CoxPHSurvivalAnalysis(alpha=0.0).fit(z_val, y_val)
    sfs = cal.predict_survival_function(z_te)
    return np.array([1.0 - fn(horizon) for fn in sfs], dtype=float)

def km_surv_at_t(times, events, t_hor):
    n = len(times)
    if n == 0:
        return 1.0
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    uniq = np.unique(times[(events == 1) & (times <= t_hor)])
    surv = 1.0
    for ut in uniq:
        at_risk = np.sum(times >= ut)
        d = np.sum((times == ut) & (events == 1))
        if at_risk > 0:
            surv *= (1.0 - d / at_risk)
    return float(surv)

def survival_dca(times, events, pred_prob, t_hor, thresholds):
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

def bootstrap_auc_suite(y_tr_ref, y_te_eval, s_hgs, s_cox, s_bclc, horizon, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_te_eval)
    b_h, b_c, b_b, d_hb, d_hc = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_te_eval[idx]
        if yb['status'].sum() == 0 or (yb['time'] >= horizon).sum() == 0 or (yb['time'] < horizon).sum() == 0:
            continue
        try:
            ah = cumulative_dynamic_auc(y_tr_ref, yb, s_hgs[idx], np.array([horizon]))[0][0]
            ac = cumulative_dynamic_auc(y_tr_ref, yb, s_cox[idx], np.array([horizon]))[0][0]
            ab = cumulative_dynamic_auc(y_tr_ref, yb, s_bclc[idx], np.array([horizon]))[0][0]
            if np.isfinite(ah) and np.isfinite(ac) and np.isfinite(ab):
                b_h.append(ah); b_c.append(ac); b_b.append(ab)
                d_hb.append(ah - ab); d_hc.append(ah - ac)
        except Exception:
            pass
    def ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    p_hb = float(2 * min(np.mean(np.array(d_hb) <= 0), np.mean(np.array(d_hb) >= 0)))
    p_hc = float(2 * min(np.mean(np.array(d_hc) <= 0), np.mean(np.array(d_hc) >= 0)))
    return {
        'n_valid_boot': len(b_h),
        'HGS_ci': ci(b_h), 'Cox_ci': ci(b_c), 'BCLC_ci': ci(b_b),
        'delta_HGS_BCLC': float(np.mean(d_hb)), 'p_HGS_BCLC': p_hb,
        'delta_HGS_Cox': float(np.mean(d_hc)), 'p_HGS_Cox': p_hc,
    }

# =====================================================================
# PART 1: SEED 7 ARCHIVED CHECKPOINT — JIANG + XING ONLY (EXCLUDING GAO)
# =====================================================================
HD = HD_BASE.copy(); HD['seed'] = 7
lbl = data_orig.iloc[:, -1]
df_trval, df_te_s, y_trval, _ = train_test_split(data_orig, lbl, test_size=0.2, random_state=7, shuffle=True, stratify=lbl)
df_tr_s, df_va_s, _, _ = train_test_split(df_trval, y_trval, test_size=0.25, random_state=7, shuffle=True, stratify=y_trval)
data_train, data_valid, df_test, t_obs, H_df = data_split(seed=7, dataset='HCC', data=data_orig, HD=PK_D, construct_H=True, H_df=True, test_df=True)

clin_tr = clin_all.loc[df_tr_s.index]
clin_va = clin_all.loc[df_va_s.index]
clin_te = clin_all.loc[df_te_s.index]

H = H_df.values; G = generate_G_from_H(H.T)
HD['pooling_hiddens'] = build_hiddens(H.shape[1], PK_D['divisor'])
model = HGS_Interpret(HD, data_train=data_train, data_eval=data_valid, data_test=df_test.values, H=H, fn_ckpt=None, t_obs=t_obs, G=G, seed=7).cuda()
model.load_state_dict(torch.load('Results/Interpret/PRO-HCC-hcluster/HGS-HCC.ckpt.ckpt', map_location='cuda:0')['state_dict'])
model.eval()

cdf_va = get_cdf_dis(data_valid, model)
cdf_te = get_cdf_dis(df_test.values, model)
hgs_sum_va = cdf_va.sum(axis=1)
hgs_sum_te = cdf_te.sum(axis=1)

y_tr_bin = np.array([(bool(e), float(t)) for e, t in zip(data_train[:, -1], data_train[:, -2])], dtype=[('status', 'bool'), ('time', 'float')])
y_tr_real = make_y(clin_tr)
y_va_real = make_y(clin_va)
y_te_real = make_y(clin_te)

cox_pub = CoxPHSurvivalAnalysis(alpha=0.1, ties='breslow', n_iter=50).fit(data_train[:, :-2], y_tr_bin)
cox_real = CoxPHSurvivalAnalysis(alpha=0.1, ties='breslow', n_iter=50).fit(data_train[:, :-2], y_tr_real)
cox_pub_te = cox_pub.predict(df_test.values[:, :-2])
cox_real_te = cox_real.predict(df_test.values[:, :-2])
bclc_te = clin_te['bclc_ord'].values.astype(float)

# Restrict to Jiang + Xing ONLY (re-estimating censoring weights on Jiang + Xing train set)
jx_tr_mask = clin_tr['cohort'].isin(['Jiang', 'Xing']).values
jx_va_mask = clin_va['cohort'].isin(['Jiang', 'Xing']).values
jx_te_mask = clin_te['cohort'].isin(['Jiang', 'Xing']).values

y_tr_jx = make_y(clin_tr.loc[jx_tr_mask])
y_va_jx = make_y(clin_va.loc[jx_va_mask])
y_te_jx = make_y(clin_te.loc[jx_te_mask])

print('=== PART 1: SEED 7 JIANG + XING ONLY (EXCLUDING GAO) ===')
print(f'Train JX: n={jx_tr_mask.sum()}, deaths={int(clin_tr.loc[jx_tr_mask, "death"].sum())}')
print(f'Valid JX: n={jx_va_mask.sum()}, deaths={int(clin_va.loc[jx_va_mask, "death"].sum())}')
print(f'Test  JX: n={jx_te_mask.sum()}, deaths={int(clin_te.loc[jx_te_mask, "death"].sum())}, >=36m={int((clin_te.loc[jx_te_mask, "OS time"]>=36).sum())}, >=60m={int((clin_te.loc[jx_te_mask, "OS time"]>=60).sum())}')

horizons = [12.0, 24.0, 36.0, 48.0, 60.0]
seed7_jx = {'n_test': int(jx_te_mask.sum()), 'deaths_test': int(clin_te.loc[jx_te_mask, 'death'].sum()), 'c_index': {}, 'auc_sumCDF': {}, 'auc_horizonCDF': {}}

for mname, sc in [
    ('HGS (sum-CDF)', hgs_sum_te[jx_te_mask]),
    ('Cox (published)', cox_pub_te[jx_te_mask]),
    ('Cox (real-OS)', cox_real_te[jx_te_mask]),
    ('BCLC (aligned)', bclc_te[jx_te_mask]),
]:
    hc = float(concordance_index_censored(y_te_jx['status'], y_te_jx['time'], sc)[0])
    uc = float(concordance_index_ipcw(y_tr_jx, y_te_jx, sc)[0])
    seed7_jx['c_index'][mname] = {'HarrellC': hc, 'UnoC': uc}
    print(f'  {mname:18s}: Harrell C = {hc:.4f} | Uno IPCW C = {uc:.4f}')

print('\n  IPCW Time-Dependent AUC on Jiang+Xing ONLY (models fixed, censoring weights re-estimated on Jiang+Xing):')
for tm in horizons:
    b_idx = min(int(round(tm / 3.0)), cdf_te.shape[1] - 1)
    s_h_sum = hgs_sum_te[jx_te_mask]
    s_h_hor = cdf_te[jx_te_mask, b_idx]
    s_cp = cox_pub_te[jx_te_mask]
    s_cr = cox_real_te[jx_te_mask]
    s_b = bclc_te[jx_te_mask]
    ah_sum = float(cumulative_dynamic_auc(y_tr_jx, y_te_jx, s_h_sum, np.array([tm]))[0][0])
    ah_hor = float(cumulative_dynamic_auc(y_tr_jx, y_te_jx, s_h_hor, np.array([tm]))[0][0])
    acp = float(cumulative_dynamic_auc(y_tr_jx, y_te_jx, s_cp, np.array([tm]))[0][0])
    acr = float(cumulative_dynamic_auc(y_tr_jx, y_te_jx, s_cr, np.array([tm]))[0][0])
    ab = float(cumulative_dynamic_auc(y_tr_jx, y_te_jx, s_b, np.array([tm]))[0][0])
    bt = bootstrap_auc_suite(y_tr_jx, y_te_jx, s_h_sum, s_cp, s_b, tm)
    seed7_jx['auc_sumCDF'][str(int(tm))] = {'HGS': ah_sum, 'Cox_pub': acp, 'Cox_real': acr, 'BCLC': ab, 'bootstrap': bt}
    seed7_jx['auc_horizonCDF'][str(int(tm))] = {'HGS': ah_hor, 'Cox_pub': acp, 'Cox_real': acr, 'BCLC': ab}
    print(f'    {int(tm):2d}m: HGS(sum)={ah_sum:.4f} {bt["HGS_ci"]} | HGS(hor)={ah_hor:.4f} | Cox(pub)={acp:.4f} | Cox(real)={acr:.4f} | BCLC={ab:.4f} {bt["BCLC_ci"]} | d(H-B)={bt["delta_HGS_BCLC"]:+.4f} (p={bt["p_HGS_BCLC"]:.4f})')

# Also check pooled seed-7 using sum-CDF vs horizon-CDF to make sure everything is 100% consistent
print('\n  [Sanity Check] Seed 7 POOLED (sum-CDF vs horizon-CDF):')
seed7_pooled_boot = {}
for tm in horizons:
    b_idx = min(int(round(tm / 3.0)), cdf_te.shape[1] - 1)
    ah_sum = float(cumulative_dynamic_auc(y_tr_real, y_te_real, hgs_sum_te, np.array([tm]))[0][0])
    ah_hor = float(cumulative_dynamic_auc(y_tr_real, y_te_real, cdf_te[:, b_idx], np.array([tm]))[0][0])
    acp = float(cumulative_dynamic_auc(y_tr_real, y_te_real, cox_pub_te, np.array([tm]))[0][0])
    ab = float(cumulative_dynamic_auc(y_tr_real, y_te_real, bclc_te, np.array([tm]))[0][0])
    bt_sum = bootstrap_auc_suite(y_tr_real, y_te_real, hgs_sum_te, cox_pub_te, bclc_te, tm)
    seed7_pooled_boot[str(int(tm))] = {'HGS_sum': ah_sum, 'HGS_hor': ah_hor, 'Cox_pub': acp, 'BCLC': ab, 'bootstrap_sum': bt_sum}
    print(f'    {int(tm):2d}m: HGS(sum)={ah_sum:.4f} {bt_sum["HGS_ci"]} | HGS(hor)={ah_hor:.4f} | Cox(pub)={acp:.4f} | BCLC={ab:.4f} | d(H-B)={bt_sum["delta_HGS_BCLC"]:+.4f} (p={bt_sum["p_HGS_BCLC"]:.4f})')

# =====================================================================
# PART 2 & 3: 10-SEED JIANG+XING ONLY + 10-SEED SURVIVAL DCA & BRIER
# =====================================================================
thresholds_full = np.round(np.arange(0.05, 0.71, 0.01), 2)
grid_check = np.array([0.10, 0.20, 0.30, 0.40, 0.50])

all_10seed_results = {}
for scheme, data_df, ckpt_dir in [
    ('orig_bin', data_orig, 'Results/AuthorCorrection_2026/10seeds_orig_bin'),
    ('zero_origin_bin', data_zero, 'Results/AuthorCorrection_2026/10seeds_zero_origin_bin'),
]:
    rows_jx = []
    rows_pooled_sum = []
    dca_curves = {36: {'TreatAll': [], 'HGS': [], 'Cox': [], 'BCLC': [], 'Brier_HGS': [], 'Brier_Cox': [], 'Brier_BCLC': []},
                  60: {'TreatAll': [], 'HGS': [], 'Cox': [], 'BCLC': [], 'Brier_HGS': [], 'Brier_Cox': [], 'Brier_BCLC': []}}
    dca_jx60 = {'TreatAll': [], 'HGS': [], 'Cox': [], 'BCLC': [], 'Brier_HGS': [], 'Brier_Cox': [], 'Brier_BCLC': []}

    for seed in range(10):
        HD_s = HD_BASE.copy(); HD_s['seed'] = seed
        lbl_s = data_df.iloc[:, -1]
        df_trval_s, df_te_s, y_trval_s, _ = train_test_split(data_df, lbl_s, test_size=0.2, random_state=seed, shuffle=True, stratify=lbl_s)
        df_tr_s, df_va_s, _, _ = train_test_split(df_trval_s, y_trval_s, test_size=0.25, random_state=seed, shuffle=True, stratify=y_trval_s)
        d_tr, d_va, d_te_df, t_obs_s, H_df_s = data_split(seed=seed, dataset='HCC', data=data_df, HD=PK_D, construct_H=True, H_df=True, test_df=True)

        H_s = H_df_s.values; G_s = generate_G_from_H(H_s.T)
        HD_s['pooling_hiddens'] = build_hiddens(H_s.shape[1], PK_D['divisor'])
        m_s = HGS_Interpret(HD_s, data_train=d_tr, data_eval=d_va, data_test=d_te_df.values, H=H_s, fn_ckpt=None, t_obs=t_obs_s, G=G_s, seed=seed).cuda()
        ckpt_file = os.path.join(ckpt_dir, f'HGS-HCC-{scheme}-seed{seed}.ckpt')
        m_s.load_state_dict(torch.load(ckpt_file, map_location='cuda:0')['state_dict'])
        m_s.eval()

        clin_tr_s = clin_all.loc[df_tr_s.index]
        clin_va_s = clin_all.loc[df_va_s.index]
        clin_te_s = clin_all.loc[df_te_s.index]
        y_tr_s = make_y(clin_tr_s)
        y_va_s = make_y(clin_va_s)
        y_te_s = make_y(clin_te_s)

        cdf_va_s = get_cdf_dis(d_va, m_s)
        cdf_te_s = get_cdf_dis(d_te_df.values, m_s)
        hgs_va_s = cdf_va_s.sum(axis=1)
        hgs_te_s = cdf_te_s.sum(axis=1)

        cox_s = CoxPHSurvivalAnalysis(alpha=0.1, ties='breslow', n_iter=50).fit(d_tr[:, :-2], y_tr_s)
        cox_va_s = cox_s.predict(d_va[:, :-2])
        cox_te_s = cox_s.predict(d_te_df.values[:, :-2])

        bclc_va_s = clin_va_s['bclc_ord'].values.astype(float)
        bclc_te_s = clin_te_s['bclc_ord'].values.astype(float)

        # 1) Pooled sum-CDF check (for comparison with horizon-CDF in CSV)
        rec_p = {'scheme': scheme, 'seed': seed}
        for tm in horizons:
            rec_p[f'HGS_sum_AUC{int(tm)}m'] = float(cumulative_dynamic_auc(y_tr_s, y_te_s, hgs_te_s, np.array([tm]))[0][0])
        rows_pooled_sum.append(rec_p)

        # 2) Jiang + Xing only sensitivity (models held fixed, censoring weights re-estimated on Jiang+Xing train)
        jx_tr_m = clin_tr_s['cohort'].isin(['Jiang', 'Xing']).values
        jx_va_m = clin_va_s['cohort'].isin(['Jiang', 'Xing']).values
        jx_te_m = clin_te_s['cohort'].isin(['Jiang', 'Xing']).values
        y_tr_jxs = make_y(clin_tr_s.loc[jx_tr_m])
        y_va_jxs = make_y(clin_va_s.loc[jx_va_m])
        y_te_jxs = make_y(clin_te_s.loc[jx_te_m])

        rec_jx = {'scheme': scheme, 'seed': seed, 'n_test_JX': int(jx_te_m.sum()), 'deaths_JX': int(clin_te_s.loc[jx_te_m, 'death'].sum())}
        for mname, sc in [('HGS', hgs_te_s[jx_te_m]), ('Cox', cox_te_s[jx_te_m]), ('BCLC', bclc_te_s[jx_te_m])]:
            rec_jx[f'{mname}_HarrellC'] = float(concordance_index_censored(y_te_jxs['status'], y_te_jxs['time'], sc)[0])
            try:
                rec_jx[f'{mname}_UnoC'] = float(concordance_index_ipcw(y_tr_jxs, y_te_jxs, sc)[0])
            except Exception:
                rec_jx[f'{mname}_UnoC'] = np.nan
        for tm in horizons:
            b_idx = min(int(round(tm / 3.0)), cdf_te_s.shape[1] - 1)
            for mname, sc in [
                ('HGS_hor', cdf_te_s[jx_te_m, b_idx]),
                ('HGS_sum', hgs_te_s[jx_te_m]),
                ('Cox', cox_te_s[jx_te_m]),
                ('BCLC', bclc_te_s[jx_te_m]),
            ]:
                try:
                    rec_jx[f'{mname}_AUC{int(tm)}m'] = float(cumulative_dynamic_auc(y_tr_jxs, y_te_jxs, sc, np.array([tm]))[0][0])
                except Exception:
                    rec_jx[f'{mname}_AUC{int(tm)}m'] = np.nan
        rows_jx.append(rec_jx)

        # 3) Multi-split Survival DCA (36m and 60m, pooled)
        t_te_s, e_te_s = clin_te_s['OS time'].values, clin_te_s['death'].values
        for tm in [36, 60]:
            p_h = recalibrate_breslow(hgs_va_s, hgs_te_s, y_va_s, float(tm))
            p_c = recalibrate_breslow(cox_va_s, cox_te_s, y_va_s, float(tm))
            p_b = recalibrate_breslow(bclc_va_s, bclc_te_s, y_va_s, float(tm))
            _, bs_h = brier_score(y_tr_s, y_te_s, 1.0 - p_h, float(tm))
            _, bs_c = brier_score(y_tr_s, y_te_s, 1.0 - p_c, float(tm))
            _, bs_b = brier_score(y_tr_s, y_te_s, 1.0 - p_b, float(tm))
            nb_h, nb_all = survival_dca(t_te_s, e_te_s, p_h, float(tm), thresholds_full)
            nb_c, _ = survival_dca(t_te_s, e_te_s, p_c, float(tm), thresholds_full)
            nb_b, _ = survival_dca(t_te_s, e_te_s, p_b, float(tm), thresholds_full)
            dca_curves[tm]['TreatAll'].append(nb_all.tolist())
            dca_curves[tm]['HGS'].append(nb_h.tolist())
            dca_curves[tm]['Cox'].append(nb_c.tolist())
            dca_curves[tm]['BCLC'].append(nb_b.tolist())
            dca_curves[tm]['Brier_HGS'].append(float(bs_h[0]))
            dca_curves[tm]['Brier_Cox'].append(float(bs_c[0]))
            dca_curves[tm]['Brier_BCLC'].append(float(bs_b[0]))

        # 4) Jiang+Xing 60m Survival DCA
        t_jx_te, e_jx_te = clin_te_s.loc[jx_te_m, 'OS time'].values, clin_te_s.loc[jx_te_m, 'death'].values
        p_h_jx = recalibrate_breslow(hgs_va_s[jx_va_m], hgs_te_s[jx_te_m], y_va_jxs, 60.0)
        p_c_jx = recalibrate_breslow(cox_va_s[jx_va_m], cox_te_s[jx_te_m], y_va_jxs, 60.0)
        p_b_jx = recalibrate_breslow(bclc_va_s[jx_va_m], bclc_te_s[jx_te_m], y_va_jxs, 60.0)
        _, bs_hj = brier_score(y_tr_jxs, y_te_jxs, 1.0 - p_h_jx, 60.0)
        _, bs_cj = brier_score(y_tr_jxs, y_te_jxs, 1.0 - p_c_jx, 60.0)
        _, bs_bj = brier_score(y_tr_jxs, y_te_jxs, 1.0 - p_b_jx, 60.0)
        nb_hj, nb_allj = survival_dca(t_jx_te, e_jx_te, p_h_jx, 60.0, thresholds_full)
        nb_cj, _ = survival_dca(t_jx_te, e_jx_te, p_c_jx, 60.0, thresholds_full)
        nb_bj, _ = survival_dca(t_jx_te, e_jx_te, p_b_jx, 60.0, thresholds_full)
        dca_jx60['TreatAll'].append(nb_allj.tolist())
        dca_jx60['HGS'].append(nb_hj.tolist())
        dca_jx60['Cox'].append(nb_cj.tolist())
        dca_jx60['BCLC'].append(nb_bj.tolist())
        dca_jx60['Brier_HGS'].append(float(bs_hj[0]))
        dca_jx60['Brier_Cox'].append(float(bs_cj[0]))
        dca_jx60['Brier_BCLC'].append(float(bs_bj[0]))

    df_jx = pd.DataFrame(rows_jx)
    df_jx.to_csv(os.path.join(out_dir, f'summary_jiang_xing_only_{scheme}.csv'), index=False)

    print(f'\n=== 10-SEED JIANG+XING ONLY ({scheme}) ===')
    for c in ['HGS_HarrellC', 'Cox_HarrellC', 'BCLC_HarrellC', 'HGS_UnoC', 'Cox_UnoC', 'BCLC_UnoC',
              'HGS_hor_AUC36m', 'HGS_sum_AUC36m', 'Cox_AUC36m', 'BCLC_AUC36m',
              'HGS_hor_AUC60m', 'HGS_sum_AUC60m', 'Cox_AUC60m', 'BCLC_AUC60m']:
        print(f'  {c:18s}: {df_jx[c].mean():.4f} ± {df_jx[c].std(ddof=1):.4f}')

    print(f'\n=== 10-SEED SURVIVAL DCA & BRIER ({scheme}, POOLED) ===')
    for tm in [36, 60]:
        bh, bc, bb = np.array(dca_curves[tm]['Brier_HGS']), np.array(dca_curves[tm]['Brier_Cox']), np.array(dca_curves[tm]['Brier_BCLC'])
        print(f'  t={tm}m Brier: HGS={bh.mean():.4f}±{bh.std(ddof=1):.4f} | Cox={bc.mean():.4f}±{bc.std(ddof=1):.4f} | BCLC={bb.mean():.4f}±{bb.std(ddof=1):.4f}')
        arr_all = np.array(dca_curves[tm]['TreatAll'])
        arr_h = np.array(dca_curves[tm]['HGS'])
        arr_c = np.array(dca_curves[tm]['Cox'])
        arr_b = np.array(dca_curves[tm]['BCLC'])
        for pt in grid_check:
            idx = int(np.where(thresholds_full == pt)[0][0])
            w_hb = int((arr_h[:, idx] > arr_b[:, idx]).sum())
            w_hc = int((arr_h[:, idx] > arr_c[:, idx]).sum())
            print(f'    pt={pt:.2f}: All={arr_all[:,idx].mean():+.4f} | HGS={arr_h[:,idx].mean():+.4f}±{arr_h[:,idx].std(ddof=1):.4f} | Cox={arr_c[:,idx].mean():+.4f}±{arr_c[:,idx].std(ddof=1):.4f} | BCLC={arr_b[:,idx].mean():+.4f}±{arr_b[:,idx].std(ddof=1):.4f} (HGS>BCLC {w_hb}/10, HGS>Cox {w_hc}/10)')

    bhj, bcj, bbj = np.array(dca_jx60['Brier_HGS']), np.array(dca_jx60['Brier_Cox']), np.array(dca_jx60['Brier_BCLC'])
    print(f'  JX-only 60m Brier: HGS={bhj.mean():.4f}±{bhj.std(ddof=1):.4f} | Cox={bcj.mean():.4f}±{bcj.std(ddof=1):.4f} | BCLC={bbj.mean():.4f}±{bbj.std(ddof=1):.4f}')

    all_10seed_results[scheme] = {
        'thresholds': thresholds_full.tolist(),
        'dca_pooled': dca_curves,
        'dca_jx60': dca_jx60,
        'jx_summary': {c: {'mean': float(df_jx[c].mean()), 'sd': float(df_jx[c].std(ddof=1))} for c in df_jx.columns if c not in ('scheme', 'seed')},
    }

with open(os.path.join(out_dir, 'round2_polina_full_results.json'), 'w') as f:
    json.dump({'seed7_jx': seed7_jx, 'seed7_pooled_boot': seed7_pooled_boot, 'ten_seed': all_10seed_results}, f, indent=2)
print('\nDONE! Saved to', out_dir)
