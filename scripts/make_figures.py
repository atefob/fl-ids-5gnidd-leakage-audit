"""Rebuild the paper figures (300 dpi PNG + PDF) from results/final.
Usage: python scripts/make_figures.py   (run from the repository root)
Fig. 1 counts are taken from results/split_diagnostics/diagnose_output.txt."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results' / 'final'; OUT = ROOT / 'figures'; OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
C_AVG, C_PROX, C_ADA = '#f47230', '#257de0', '#00b894'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold',
                     'axes.titlecolor': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False})

def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ---------- Fig. 1: label conflicts and duplicates per class (diagnose phase, full corpus) ----------
classes = ['Benign', 'UDPFlood', 'HTTPFlood', 'SlowrateDoS', 'TCPConnectScan', 'SYNScan', 'UDPScan', 'SYNFlood', 'ICMPFlood']
total = dict(Benign=477737, HTTPFlood=140812, ICMPFlood=1155, SYNFlood=9721, SYNScan=20043, SlowrateDoS=73124,
             TCPConnectScan=20052, UDPFlood=457340, UDPScan=15906)
conflict = dict(Benign=281545, HTTPFlood=16, ICMPFlood=0, SYNFlood=0, SYNScan=4, SlowrateDoS=12, TCPConnectScan=3,
                UDPFlood=350853, UDPScan=2)
kept = dict(Benign=50519, HTTPFlood=136143, ICMPFlood=619, SYNFlood=8368, SYNScan=296, SlowrateDoS=72933,
            TCPConnectScan=219, UDPFlood=42471, UDPScan=328)
assert sum(total.values()) == 1215890 and sum(kept.values()) == 311896 and sum(conflict.values()) == 632435
fig, ax = plt.subplots(figsize=(6.6, 2.9))
y = np.arange(len(classes))[::-1]
segs = [('Retained (unique, label-consistent)', kept, C_PROX),
        ('Removed: exact duplicate, same label', {c: total[c] - kept[c] - conflict[c] for c in classes}, '#b8b8b8'),
        ('Removed: identical features, conflicting labels', conflict, C_AVG)]
left = np.zeros(len(classes))
for lab, d, col in segs:
    v = np.array([100 * d[c] / total[c] for c in classes])
    ax.barh(y, v, left=left, color=col, height=0.62, label=lab, edgecolor='white', linewidth=1.0)
    left += v
for yi, c in zip(y, classes):
    ax.text(101.5, yi, f'n = {total[c]:,}', va='center', ha='left', fontsize=7, color=INK2)
    if conflict[c] / total[c] > 0.05:
        ax.text(100 - 100 * conflict[c] / total[c] / 2, yi, f'{100*conflict[c]/total[c]:.0f}%', va='center', ha='center', fontsize=7, color='white', fontweight='bold')
ax.set_yticks(y, classes); ax.set_xlim(0, 100); ax.set_xlabel('Share of records in class (%)')
ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0)
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=6.8, handlelength=1.2, columnspacing=1.0)
save(fig, 'Figure_1')

# ---------- Fig. 2: validation macro-F1 versus mu ----------
s = pd.read_csv(R / 'v5_tune/summary.csv')
g = s.groupby(['alpha', 'method', 'mu'])['macro_f1'].agg(['mean', 'std']).reset_index()
fz = json.load(open(R / 'v5_tune/frozen_tuning.json'))['chosen']
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=False)
for ax, a in zip(axes, [0.5, 0.1]):
    for m, col, mk, nm in [('fedprox', C_PROX, 'o', 'FedProx'), ('adaptive', C_ADA, 's', 'Adaptive')]:
        d = g[(g.alpha == a) & (g.method == m)].sort_values('mu')
        ax.errorbar(d.mu, d['mean'], yerr=d['std'], color=col, marker=mk, ms=4.5, lw=1.6, capsize=2, elinewidth=0.8,
                    label=nm, markeredgecolor='white', markeredgewidth=0.6)
        sel = fz[f'{a}:{m}']; ys = d[d.mu == sel]['mean'].iloc[0]
        ax.plot(sel, ys, marker='o', ms=10, mfc='none', mec=INK, mew=1.0, zorder=5)
    ax.set_xscale('log'); ax.set_xlabel('Proximal coefficient μ (log scale)')
    ax.set_title(f'K = 5, α = {a}', loc='left')
axes[0].set_ylabel('Validation macro-F1 (mean ± SD, 3 seeds)')
axes[0].legend(loc='lower left', fontsize=7)
axes[1].annotate('selected μ', xy=(fz['0.1:fedprox'], 0.7746), xytext=(0.012, 0.86), fontsize=7, color=INK2,
                 arrowprops=dict(arrowstyle='-', color=INK2, lw=0.7))
save(fig, 'Figure_2')

# ---------- Fig. 3: paired seed-level test macro-F1 ----------
f = pd.read_csv(R / 'v5_final/summary.csv')
st = pd.read_csv(R / 'v5_final/paired_statistics.csv')
scen = [('moderate', 'K = 5, α = 0.5'), ('severe5', 'K = 5, α = 0.1'), ('severe10', 'K = 10, α = 0.1')]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), sharey=True)
for ax, (k, ttl) in zip(axes, scen):
    t = f[f.stage == k].pivot(index='seed', columns='method', values='macro_f1')
    for sd, r in t.iterrows():
        up = r.fedprox >= r.fedavg
        ax.plot([0, 1], [r.fedavg, r.fedprox], color=C_PROX if up else C_AVG, lw=1.0, alpha=0.85, marker='o', ms=3.2,
                markeredgecolor='white', markeredgewidth=0.4)
    ax.plot([0, 1], [t.fedavg.mean(), t.fedprox.mean()], color=INK, lw=2.2, marker='D', ms=4.5, zorder=5)
    row = st[(st.stage == k) & (st.method == 'fedprox')].iloc[0]
    n_up = int((t.fedprox > t.fedavg).sum())
    ax.set_title(ttl, loc='left', pad=22)
    ax.text(0.0, 1.02, f'Δ = {row.mean_delta:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}]\n{n_up}/10 seeds up · Holm p = {row.holm_primary:.2f}',
            transform=ax.transAxes, ha='left', va='bottom', fontsize=6.3, color=INK2)
    ax.set_xticks([0, 1], ['FedAvg', 'FedProx']); ax.set_xlim(-0.25, 1.25); ax.grid(axis='x', visible=False)
axes[0].set_ylabel('Test macro-F1'); axes[0].set_ylim(0.1, 1.0)
save(fig, 'Figure_3')

# ---------- Supplementary Fig. S1: row-normalized confusion matrices ----------
cm = pd.read_csv(R / 'v5_final/confusion_mean.csv')
names = ['Benign', 'HTTPFlood', 'ICMPFlood', 'SYNFlood', 'SYNScan', 'SlowrateDoS', 'TCPConnectScan', 'UDPFlood', 'UDPScan']
panels = [('centralized', 'centralized', 'Centralized reference'), ('severe5', 'fedavg', 'FedAvg (K = 5, α = 0.1)'),
          ('severe5', 'fedprox', 'FedProx (K = 5, α = 0.1)')]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), gridspec_kw=dict(wspace=0.08))
for ax, (stg, me, ttl) in zip(axes, panels):
    M = cm[(cm.stage == stg) & (cm.method == me)].set_index('true').loc[names, names].to_numpy()
    M = M / M.sum(1, keepdims=True)
    ax.imshow(M, cmap='Blues', vmin=0, vmax=1)
    for i in range(9):
        for j in range(9):
            if M[i, j] >= 0.005:
                ax.text(j, i, f'{M[i,j]:.2f}', ha='center', va='center', fontsize=5.2, color='white' if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(9), names, rotation=60, ha='right', fontsize=6); ax.set_yticks(range(9), names, fontsize=6)
    ax.grid(False); ax.set_title(ttl, loc='left'); ax.set_xlabel('Predicted'); ax.spines[:].set_visible(False)
    if ax is not axes[0]: ax.set_yticklabels([])
axes[0].set_ylabel('True')
save(fig, 'Figure_S1')

# ---------- Supplementary Fig. S2: validation convergence (mean over seeds) ----------
h = pd.read_csv(R / 'v5_final/history.csv')
h = h.rename(columns={'evaluation': 'run_type'})  # per-round metrics are on the VALIDATION split (engine: evaluate(model, va))
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
for ax, (k, ttl) in zip(axes, scen):
    for m, col, nm in [('fedavg', C_AVG, 'FedAvg'), ('fedprox', C_PROX, 'FedProx'), ('adaptive', C_ADA, 'Adaptive')]:
        d = h[(h.stage == k) & (h.method == m)].groupby('round')['macro_f1'].agg(['mean', 'std'])
        ax.plot(d.index, d['mean'], color=col, lw=1.6, label=nm)
        ax.fill_between(d.index, d['mean'] - d['std'], d['mean'] + d['std'], color=col, alpha=0.12, lw=0)
    c = h[h.stage == 'centralized'].groupby('round')['macro_f1'].mean()
    ax.plot(c.index, c.values, color=INK2, lw=1.0, ls='--', label='Centralized')
    ax.set_title(ttl, loc='left'); ax.set_xlabel('Round')
axes[0].set_ylabel('Validation macro-F1 (mean ± SD)'); axes[2].legend(loc='lower right', fontsize=6.5)
save(fig, 'Figure_S2')
