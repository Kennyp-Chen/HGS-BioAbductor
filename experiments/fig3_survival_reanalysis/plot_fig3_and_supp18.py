import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sklearn.model_selection import train_test_split
import torch
from models.Models import HGS_Interpret
from utils.data_utils import build_hiddens, data_split, load_cohort_data
from utils.hg_ops import generate_G_from_H
from utils.plots import get_cdf_dis

out_dir = 'Results/AuthorCorrection_2026/round2_polina'
os.makedirs(out_dir, exist_ok=True)

seed7_json = json.load(open('Results/AuthorCorrection_2026/reanalysis_summary_seed7.json'))
r2_json = json.load(open(f'{out_dir}/round2_polina_full_results.json'))

# Recompute exact Seed-7 full-grid DCA curves at 36m and 60m (fast, exact)
torch.cuda.set_device('cuda:0')
HD = {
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
    'atten_type': 'single', 'seed': 7
}
PK_D = {'type_know': 'hcluster', 'method': 'weighted', 'criterion': 'maxclust', 'num_clusters': 59, 'divisor': 10}
data, _ = load_cohort_data(None, 'data/PRO/HCC/dataset.csv', 400, DF=True)
df_g = pd.read_csv('data/Clinical/Gao_clinical_phase.csv', index_col=0)[['OS time', 'death', 'BCLC stage']].assign(cohort='Gao')
df_j = pd.read_csv('data/Clinical/Jiang_clinical_phase.csv', index_col=0)[['OS time', 'death', 'BCLC stage']].assign(cohort='Jiang')
df_x = pd.read_csv('data/Clinical/Xing_clinical_phase.csv', index_col=0)[['OS time', 'death', 'BCLC stage']].assign(cohort='Xing')
clin_all = pd.concat([df_j, df_g, df_x], axis=0).reindex(data.index)
clin_all['bclc_ord'] = clin_all['BCLC stage'].map({'0': 0, 'A': 1, 'B': 2, 'C': 3}).fillna(3).astype(int)

lbl = data.iloc[:, -1]
df_trval, df_te_s, y_trval, _ = train_test_split(data, lbl, test_size=0.2, random_state=7, shuffle=True, stratify=lbl)
df_tr_s, df_va_s, _, _ = train_test_split(df_trval, y_trval, test_size=0.25, random_state=7, shuffle=True, stratify=y_trval)
data_train, data_valid, df_test, t_obs, H_df = data_split(seed=7, dataset='HCC', data=data, HD=PK_D, construct_H=True, H_df=True, test_df=True)
clin_va = clin_all.loc[df_va_s.index]
clin_te = clin_all.loc[df_te_s.index]
make_y = lambda df_c: np.array([(bool(e), float(t)) for e, t in zip(df_c['death'], df_c['OS time'])], dtype=[('status', 'bool'), ('time', 'float')])
y_va = make_y(clin_va)
y_tr_bin = np.array([(bool(e), float(t)) for e, t in zip(data_train[:, -1], data_train[:, -2])], dtype=[('status', 'bool'), ('time', 'float')])

H = H_df.values; G = generate_G_from_H(H.T)
HD['pooling_hiddens'] = build_hiddens(H.shape[1], PK_D['divisor'])
model = HGS_Interpret(HD, data_train=data_train, data_eval=data_valid, data_test=df_test.values, H=H, fn_ckpt=None, t_obs=t_obs, G=G, seed=7).cuda()
model.load_state_dict(torch.load('Results/Interpret/PRO-HCC-hcluster/HGS-HCC.ckpt.ckpt', map_location='cuda:0')['state_dict'])
model.eval()

hgs_va = get_cdf_dis(data_valid, model).sum(axis=1)
hgs_te = get_cdf_dis(df_test.values, model).sum(axis=1)
cox_pub = CoxPHSurvivalAnalysis(alpha=0.1, ties='breslow', n_iter=50).fit(data_train[:, :-2], y_tr_bin)
cox_va = cox_pub.predict(data_valid[:, :-2])
cox_te = cox_pub.predict(df_test.values[:, :-2])
bclc_va = clin_va['bclc_ord'].values.astype(float)
bclc_te = clin_te['bclc_ord'].values.astype(float)

def recalibrate(val_score, test_score, y_val, horizon):
    mu, sd = float(np.mean(val_score)), float(np.std(val_score) + 1e-8)
    cal = CoxPHSurvivalAnalysis(alpha=0.0).fit(((val_score - mu) / sd).reshape(-1, 1), y_val)
    sfs = cal.predict_survival_function(((test_score - mu) / sd).reshape(-1, 1))
    return np.array([1.0 - fn(horizon) for fn in sfs], dtype=float)

def km_surv_at_t(times, events, t_hor):
    if len(times) == 0: return 1.0
    times = np.asarray(times, dtype=float); events = np.asarray(events, dtype=int)
    uniq = np.unique(times[(events == 1) & (times <= t_hor)])
    surv = 1.0
    for ut in uniq:
        at_risk = np.sum(times >= ut)
        d = np.sum((times == ut) & (events == 1))
        if at_risk > 0: surv *= (1.0 - d / at_risk)
    return float(surv)

def survival_dca(times, events, pred_prob, t_hor, thresholds):
    s_all = km_surv_at_t(times, events, t_hor)
    nb_all = (1.0 - s_all) - s_all * (thresholds / (1.0 - thresholds))
    nb_mod = []
    for pt in thresholds:
        mask = pred_prob >= pt
        prop = float(mask.mean())
        if prop == 0.0: nb_mod.append(0.0)
        else:
            s_pos = km_surv_at_t(times[mask], events[mask], t_hor)
            nb_mod.append((1.0 - s_pos) * prop - s_pos * prop * (pt / (1.0 - pt)))
    return np.array(nb_mod), nb_all

t_te, e_te = clin_te['OS time'].values, clin_te['death'].values
thresholds = np.arange(0.05, 0.71, 0.01)

COL_HGS = '#C82423'
COL_COX = '#2878B5'
COL_BCLC = '#F29F05'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})

# =========================================================
# 1. REVISED 2-PANEL MAIN FIGURE 3a-b (STRICTLY a AND b!)
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=300)

horizons = np.array(seed7_json['horizons'])
auc_hgs = seed7_json['auc_hgs']
auc_cox = seed7_json['auc_cox']
auc_bclc = seed7_json['auc_bclc']

ax = axes[0]
ax.plot(horizons, auc_hgs, marker='o', markersize=6.5, lw=2.3, color=COL_HGS,
        label=f'HGS (3y={auc_hgs[2]:.3f}, 5y={auc_hgs[4]:.3f})')
ax.plot(horizons, auc_cox, marker='s', markersize=6.0, lw=2.0, color=COL_COX,
        label=f'Cox (3y={auc_cox[2]:.3f}, 5y={auc_cox[4]:.3f})')
ax.plot(horizons, auc_bclc, marker='^', markersize=6.5, lw=2.0, color=COL_BCLC,
        label=f'BCLC aligned (3y={auc_bclc[2]:.3f}, 5y={auc_bclc[4]:.3f})')
ax.axhline(0.5, color='gray', ls='--', lw=1.0, alpha=0.7)
ax.set_xticks(horizons)
ax.set_xticklabels(['12m\n(1y)', '24m\n(2y)', '36m\n(3y)', '48m\n(4y)', '60m\n(5y)'], fontsize=10)
ax.set_ylim(0.45, 1.02)
ax.set_xlabel('Follow-up Horizon (Clinical OS)', fontsize=11, fontweight='bold')
ax.set_ylabel('IPCW Time-Dependent AUROC', fontsize=11, fontweight='bold')
ax.set_title('a   Censoring-Adjusted Time-Dependent AUROC', loc='left', fontsize=12, fontweight='bold', pad=8)
ax.grid(alpha=0.3, linestyle='--')
ax.legend(loc='lower right', fontsize=9, frameon=True, framealpha=0.92)

# Panel b: 5-Year (60m) Calibrated Survival DCA (Seed 7)
ax = axes[1]
p_h60 = recalibrate(hgs_va, hgs_te, y_va, 60.0)
p_c60 = recalibrate(cox_va, cox_te, y_va, 60.0)
p_b60 = recalibrate(bclc_va, bclc_te, y_va, 60.0)
nb_h60, nb_all60 = survival_dca(t_te, e_te, p_h60, 60.0, thresholds)
nb_c60, _ = survival_dca(t_te, e_te, p_c60, 60.0, thresholds)
nb_b60, _ = survival_dca(t_te, e_te, p_b60, 60.0, thresholds)
b60 = seed7_json['dca']['60']['brier']

ax.axvspan(0.20, 0.50, color='#E8F1F8', alpha=0.45, label='Clinical threshold range (0.20–0.50)')
ax.plot(thresholds, nb_all60, color='black', lw=1.6, label='Treat all')
ax.axhline(0.0, color='black', ls=':', lw=1.4, label='Treat none')
ax.plot(thresholds, nb_h60, color=COL_HGS, lw=2.3, label=f'HGS (Brier={b60["HGS"]:.3f})')
ax.plot(thresholds, nb_c60, color=COL_COX, lw=1.9, label=f'Cox (Brier={b60["Cox"]:.3f})')
ax.plot(thresholds, nb_b60, color=COL_BCLC, lw=1.9, label=f'BCLC aligned (Brier={b60["BCLC"]:.3f})')
ax.set_xlim(0.05, 0.70)
ax.set_ylim(-0.10, 0.45)
ax.set_xlabel('Threshold Probability (5-Year Mortality Risk)', fontsize=11, fontweight='bold')
ax.set_ylabel('Net Benefit (KM-Adjusted)', fontsize=11, fontweight='bold')
ax.set_title('b   5-Year Survival DCA (Calibrated)', loc='left', fontsize=12, fontweight='bold', pad=8)
ax.grid(alpha=0.3, linestyle='--')
ax.legend(loc='upper right', fontsize=8.5, frameon=True, framealpha=0.92)

plt.tight_layout(w_pad=2.2)
plt.savefig(f'{out_dir}/Figure3ab_revised_2panel.pdf', bbox_inches='tight')
plt.savefig(f'{out_dir}/Figure3ab_revised_2panel.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# =========================================================
# 2. NEW SUPPLEMENTARY FIG. 18 (4-PANEL SENSITIVITY SUITE)
# =========================================================
fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0), dpi=300)

# Panel a: Seed-7 3-Year (36m) Calibrated Survival DCA
ax = axes[0, 0]
p_h36 = recalibrate(hgs_va, hgs_te, y_va, 36.0)
p_c36 = recalibrate(cox_va, cox_te, y_va, 36.0)
p_b36 = recalibrate(bclc_va, bclc_te, y_va, 36.0)
nb_h36, nb_all36 = survival_dca(t_te, e_te, p_h36, 36.0, thresholds)
nb_c36, _ = survival_dca(t_te, e_te, p_c36, 36.0, thresholds)
nb_b36, _ = survival_dca(t_te, e_te, p_b36, 36.0, thresholds)
b36 = seed7_json['dca']['36']['brier']

ax.axvspan(0.20, 0.50, color='#E8F1F8', alpha=0.45)
ax.plot(thresholds, nb_all36, color='black', lw=1.5, label='Treat all')
ax.axhline(0.0, color='black', ls=':', lw=1.3, label='Treat none')
ax.plot(thresholds, nb_h36, color=COL_HGS, lw=2.2, label=f'HGS (Brier={b36["HGS"]:.3f})')
ax.plot(thresholds, nb_c36, color=COL_COX, lw=1.8, label=f'Cox (Brier={b36["Cox"]:.3f})')
ax.plot(thresholds, nb_b36, color=COL_BCLC, lw=1.8, label=f'BCLC aligned (Brier={b36["BCLC"]:.3f})')
ax.set_xlim(0.05, 0.70); ax.set_ylim(-0.10, 0.40)
ax.set_xlabel('Threshold Probability (3-Year Mortality Risk)', fontsize=10.5, fontweight='bold')
ax.set_ylabel('Net Benefit (KM-Adjusted)', fontsize=10.5, fontweight='bold')
ax.set_title('a   Seed-7 3-Year Survival DCA (All 3 Cohorts At Risk)', loc='left', fontsize=11.5, fontweight='bold', pad=6)
ax.grid(alpha=0.3, linestyle='--')
ax.legend(loc='upper right', fontsize=8.5, frameon=True, framealpha=0.92)

# Panel b: 10-Seed 3-Year (36m) Multi-Split Survival DCA (zero_origin_bin, Mean ± SD)
th_10 = np.array(r2_json['ten_seed']['zero_origin_bin']['thresholds'])
dca36 = r2_json['ten_seed']['zero_origin_bin']['dca_pooled']['36']
ax = axes[0, 1]
ax.axvspan(0.20, 0.50, color='#E8F1F8', alpha=0.45)
ax.plot(th_10, np.mean(dca36['TreatAll'], axis=0), color='black', lw=1.5, label='Treat all (mean)')
ax.axhline(0.0, color='black', ls=':', lw=1.3, label='Treat none')
for key, col, lbl_m in [
    ('HGS', COL_HGS, f'HGS (Brier={np.mean(dca36["Brier_HGS"]):.3f})'),
    ('Cox', COL_COX, f'Cox (Brier={np.mean(dca36["Brier_Cox"]):.3f})'),
    ('BCLC', COL_BCLC, f'BCLC aligned (Brier={np.mean(dca36["Brier_BCLC"]):.3f})'),
]:
    arr = np.array(dca36[key])
    mu, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
    ax.plot(th_10, mu, color=col, lw=2.1 if key=='HGS' else 1.7, label=lbl_m)
    ax.fill_between(th_10, mu - sd, mu + sd, color=col, alpha=0.14)
ax.set_xlim(0.05, 0.70); ax.set_ylim(-0.10, 0.40)
ax.set_xlabel('Threshold Probability (3-Year Mortality Risk)', fontsize=10.5, fontweight='bold')
ax.set_ylabel('Net Benefit (10-Seed Mean ± SD)', fontsize=10.5, fontweight='bold')
ax.set_title('b   10-Seed 3-Year Survival DCA (Unified Zero-Origin)', loc='left', fontsize=11.5, fontweight='bold', pad=6)
ax.grid(alpha=0.3, linestyle='--')
ax.legend(loc='upper right', fontsize=8.5, frameon=True, framealpha=0.92)

# Panel c: 10-Seed 5-Year (60m) Multi-Split Survival DCA (zero_origin_bin, Mean ± SD)
dca60 = r2_json['ten_seed']['zero_origin_bin']['dca_pooled']['60']
ax = axes[1, 0]
ax.axvspan(0.20, 0.50, color='#E8F1F8', alpha=0.45)
ax.plot(th_10, np.mean(dca60['TreatAll'], axis=0), color='black', lw=1.5, label='Treat all (mean)')
ax.axhline(0.0, color='black', ls=':', lw=1.3, label='Treat none')
for key, col, lbl_m in [
    ('HGS', COL_HGS, f'HGS (Brier={np.mean(dca60["Brier_HGS"]):.3f})'),
    ('Cox', COL_COX, f'Cox (Brier={np.mean(dca60["Brier_Cox"]):.3f})'),
    ('BCLC', COL_BCLC, f'BCLC aligned (Brier={np.mean(dca60["Brier_BCLC"]):.3f})'),
]:
    arr = np.array(dca60[key])
    mu, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
    ax.plot(th_10, mu, color=col, lw=2.1 if key=='HGS' else 1.7, label=lbl_m)
    ax.fill_between(th_10, mu - sd, mu + sd, color=col, alpha=0.14)
ax.set_xlim(0.05, 0.70); ax.set_ylim(-0.10, 0.45)
ax.set_xlabel('Threshold Probability (5-Year Mortality Risk)', fontsize=10.5, fontweight='bold')
ax.set_ylabel('Net Benefit (10-Seed Mean ± SD)', fontsize=10.5, fontweight='bold')
ax.set_title('c   10-Seed 5-Year Survival DCA (Unified Zero-Origin)', loc='left', fontsize=11.5, fontweight='bold', pad=6)
ax.grid(alpha=0.3, linestyle='--')
ax.legend(loc='upper right', fontsize=8.5, frameon=True, framealpha=0.92)

# Panel d: Jiang + Xing ONLY (Excluding Gao) IPCW Time-Dependent AUROC (10-Seed Mean ± SD + Seed 7)
ax = axes[1, 1]
jx_orig = pd.read_csv(f'{out_dir}/summary_jiang_xing_only_orig_bin.csv')
jx_zero = pd.read_csv(f'{out_dir}/summary_jiang_xing_only_zero_origin_bin.csv')
s7_jx = r2_json['seed7_jx']['auc_sumCDF']
hs = [12, 24, 36, 48, 60]

for col_prefix, df_src, color, ls, mk, label_str in [
    ('HGS_sum', jx_orig, COL_HGS, '-', 'o', 'HGS orig-bin (10-seed, 60m=0.853)'),
    ('HGS_sum', jx_zero, '#8B0000', '--', 'D', 'HGS zero-origin (10-seed, 60m=0.828)'),
    ('Cox', jx_orig, COL_COX, '-', 's', 'Cox real-OS (10-seed, 60m=0.683)'),
    ('BCLC', jx_orig, COL_BCLC, '-', '^', 'BCLC aligned (10-seed, 60m=0.756)'),
]:
    means = [df_src[f'{col_prefix}_AUC{h}m'].mean() for h in hs]
    sds = [df_src[f'{col_prefix}_AUC{h}m'].std(ddof=1) for h in hs]
    ax.plot(hs, means, color=color, ls=ls, marker=mk, markersize=5.5, lw=2.0, label=label_str)
    if col_prefix in ('HGS_sum', 'BCLC') and ls == '-':
        ax.fill_between(hs, np.array(means) - np.array(sds), np.array(means) + np.array(sds), color=color, alpha=0.12)

# Overlay Seed-7 JX-only HGS 60m point callout
s7_hgs_jx = [s7_jx[str(h)]['HGS'] for h in hs]
ax.plot(hs, s7_hgs_jx, color=COL_HGS, ls=':', marker='*', markersize=8, lw=1.4, alpha=0.85,
        label=f'HGS Seed-7 archived (60m={s7_hgs_jx[-1]:.3f})')
ax.axhline(0.5, color='gray', ls='--', lw=1.0, alpha=0.7)
ax.set_xticks(hs)
ax.set_xticklabels(['12m\n(1y)', '24m\n(2y)', '36m\n(3y)', '48m\n(4y)', '60m\n(5y)'], fontsize=10)
ax.set_ylim(0.45, 1.03)
ax.set_xlabel('Follow-up Horizon (Jiang + Xing Only, Gao Excluded)', fontsize=10.5, fontweight='bold')
ax.set_ylabel('IPCW Time-Dependent AUROC', fontsize=10.5, fontweight='bold')
ax.set_title('d   Cohort-Positivity Sensitivity: Jiang + Xing Only', loc='left', fontsize=11.5, fontweight='bold', pad=6)
ax.grid(alpha=0.3, linestyle='--')
ax.legend(loc='lower right', fontsize=7.8, frameon=True, framealpha=0.92)

plt.tight_layout(h_pad=2.4, w_pad=2.2)
plt.savefig(f'{out_dir}/Supplementary_Fig18_HCC_Survival_Sensitivity.pdf', bbox_inches='tight')
plt.savefig(f'{out_dir}/Supplementary_Fig18_HCC_Survival_Sensitivity.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print('Successfully saved Figure3ab_revised_2panel and Supplementary_Fig18!')
