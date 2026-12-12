"""Figure 3 of the manuscript (post hoc presentation of a2/a3): per-type chip - NCM new-class accuracy at the default point
and at the chip's own base accuracy (a), and new->base mass per base type, chip vs NCM (b). Reads only a2/a3 JSON.
Outputs docs/paper/figures/v7_types.{pdf,png} and v7_types.json (plotted values)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); ADD = os.path.dirname(HERE)
FIGDIR = os.path.abspath(os.path.join(ADD, '../../../figures')); FIG = f'{FIGDIR}/v7_types'
FONT, PT = 'Liberation Sans', 8
if FONT not in {f.name for f in fm.fontManager.ttflist}: raise RuntimeError(f'font {FONT} not installed')
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'sans-serif', 'font.sans-serif': [FONT],
                     'font.size': PT, 'axes.labelsize': PT, 'legend.fontsize': PT, 'xtick.labelsize': PT, 'ytick.labelsize': PT,
                     'axes.linewidth': 0.6})

a2 = json.load(open(f'{ADD}/a2_per_type_errors.json')); a3 = json.load(open(f'{ADD}/a3_fold_diagnostics.json'))
rows = a2['per_type']; Mt = np.array(a3['matched_base']['per_type_matrix'])
idx = {}
for r in rows: idx.setdefault(r['fold'], []).append(r)
default = np.array([r['diff_chip_minus_ncm'] for r in rows])
matched = np.array([Mt[r['fold'], idx[r['fold']].index(r)] for r in rows])
assert abs(matched.mean() - a3['matched_base']['corrected_ci']['mean']) < 1e-9 and (matched < 0).sum() == 40
order = np.argsort(default); x = np.arange(1, 41)
ab = a2['absorbers']['rows']; mc = np.array([r['chip_mass_per_new_type'] for r in ab]); mh = np.array([r['ncm_mass_per_new_type'] for r in ab])
rho = spearmanr(mc, mh).correlation
assert abs(rho - a2['absorbers']['spearman_chip_vs_ncm']) < 1e-12

fig, (ax, bx) = plt.subplots(1, 2, figsize=(17.0 / 2.54, 6.4 / 2.54), gridspec_kw=dict(width_ratios=[1.9, 1]))
ax.axhline(0, color='0.3', lw=0.6, zorder=1)
ax.bar(x, default[order], width=0.75, color='#B0B0B0', label='default point', zorder=2)
ax.plot(x, matched[order], ls='none', marker='D', ms=3.2, mfc='#D55E00', mec='#D55E00', label="at the chip's base accuracy", zorder=3)
ax.set_xlim(0, 41); ax.set_xticks([1, 10, 20, 30, 40])
ax.set_xlabel('New type, sorted by the default-point difference')
ax.set_ylabel('Chip − NCM, new-class accuracy (points)')
ax.legend(frameon=False, loc='lower right', handlelength=1.5)
ax.text(0.01, 0.98, '(a)', transform=ax.transAxes, ha='left', va='top', fontweight='bold')
ax.grid(axis='y', alpha=0.2, lw=0.4)
lim = np.ceil(max(mc.max(), mh.max()) + 0.5)
bx.plot([0, lim], [0, lim], color='0.6', lw=0.6, ls='--', zorder=1)
bx.plot(mh, mc, ls='none', marker='o', ms=3.2, mfc='white', mec='#0072B2', mew=0.9, zorder=2)
bx.set_xlim(0, lim); bx.set_ylim(0, lim); bx.set_aspect('equal')
bx.set_xlabel('NCM: share absorbed (%)'); bx.set_ylabel('Chip: share absorbed (%)')
bx.text(0.04, 0.98, '(b)', transform=bx.transAxes, ha='left', va='top', fontweight='bold')
bx.text(0.96, 0.04, f'Spearman {rho:.2f}\n40 base types', transform=bx.transAxes, ha='right', va='bottom')
bx.grid(alpha=0.2, lw=0.4)
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(f'{FIG}.pdf'); fig.savefig(f'{FIG}.png', dpi=300); plt.close(fig)
json.dump(dict(source='a2_per_type_errors.json, a3_fold_diagnostics.json', default_sorted=default[order].tolist(),
               matched_sorted=matched[order].tolist(), types_sorted=[rows[i]['type'] for i in order],
               absorbed_chip=mc.tolist(), absorbed_ncm=mh.tolist(), spearman=rho,
               n_default_negative=int((default < 0).sum()), n_matched_negative=int((matched < 0).sum()),
               matched_range=[float(matched.min()), float(matched.max())]),
          open(f'{FIG}.json', 'w'), indent=1)
print(FIG, 'default<0:', int((default < 0).sum()), 'matched range', matched.min(), matched.max(), 'rho', rho)
