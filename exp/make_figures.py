"""F7 — Makale sekilleri. YALNIZ docs/paper/evidence/** okur; gri ton guvenli (isaretci + cizgi turu), 8.5 cm tek sutun.
Cikti: docs/paper/figures/*.pdf + .png ve figures/figure_data.json (her serinin sayilari; sekil denetcisi icin).
Rev1 (3 Oct 2026, _results_rev1_fixes.md FB2, FB3, FM1, FM2, FM6, FM9, FM10): cikti adlari makale numarasiyla
  fig1_clite_forest (Sekil 1), fig2_base_new_plane (Sekil 2), fig3_gap_decomposition (Sekil 3), fig4_mstar_sessions (Sekil 4);
  eski fig3_/fig4_/fig5_/fig6_ dosyalari ve figure_data.v1.json silinmedi. host_w30 ozeti evidence/v6/host_w30_summary.json'dan.
Ortam: /home/umut/DEV/neuromorphic/venv, matplotlib 3.11.1, CUDA_VISIBLE_DEVICES=-1 (yalniz CPU).
P4d (5 Oct 2026; yedek exp/make_figures.preP4d.py): Sekil 1 artik islem hatti semasi (exp/make_schematic.py, fig1_pipeline);
  veri sekilleri bir kaydirildi: fig2_clite_forest (Sekil 2), fig3_base_new_plane (Sekil 3), fig4_gap_decomposition (Sekil 4),
  fig5_mstar_sessions (Sekil 5); eski dosyalar figures/superseded/. Cizim ve sayilar degismedi. figure_data.json anahtarlari
  BILEREK eski (rev1) adlarla kaldi: fig1 = Sekil 2, fig2 = Sekil 3, fig3 = Sekil 4, fig4 = Sekil 5 (dosya bayt bayt ayni kalsin)."""
import json, os, glob
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
EV = 'docs/paper/evidence'; OUT = 'docs/paper/figures'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'savefig.dpi': 300,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7})   # Type 3 yok (denetim BLOCK)
W1, W2 = 8.5 / 2.54, 15.0 / 2.54; DATA = {}   # tek / cift sutun; bbox_inches kullanilmaz (genislik sabit)
def save(fig, name): [fig.savefig(f'{OUT}/{name}.{e}') for e in ('pdf', 'png')]; plt.close(fig)

# --- Sekil 2 (fig2_clite_forest; DATA anahtari fig1): C-lite kapali-kume kazanci, bolme bolme (orman)
rows = []
for s in (5, 6, 7, 8, 9):
    d = json.load(open(f'{EV}/clite/s{s}.json')); a = d['arms']; c = str(d['chosen_ceil']); b = str(d['baseline_ceil'])
    rows.append(('SAMPLE', f's{s}', 100 * (a[c]['test_tie_random_mean'] - a[b]['test_tie_random_mean'])))
S = json.load(open(f'{EV}/atrnet_clite/summary.json'))
for fam in ('EOC', 'SOC'):                               # FM2: iki omurgada ayni sira (EOC once)
    for r in S[fam]['rows']: rows.append((f'ATRNet-{fam} (B0)', f"s{r['sp']}", 100 * (r['new'] - r['old'])))
for fam in ('EOC', 'SOC'):
    V = json.load(open(f'{EV}/v6/summary_{fam}.json'))['primary']['components']['H6.1']['closed']['diffs']
    rows += [(f'ATRNet-{fam} (B1-ft, V6)', f'f{i}', x) for i, x in enumerate(V)]
from scipy import stats as _st
LAB = {'SAMPLE': 'SAMPLE (B0) vs 3.75', 'ATRNet-SOC (B0)': 'ATRNet-SOC (B0) vs 3.75', 'ATRNet-EOC (B0)': 'ATRNet-EOC (B0) vs 3.75',
       'ATRNet-EOC (B1-ft, V6)': 'ATRNet-EOC (B1-ft) vs 1.0', 'ATRNet-SOC (B1-ft, V6)': 'ATRNet-SOC (B1-ft) vs 1.0'}
fig, ax = plt.subplots(figsize=(W1, 2.9), layout='constrained'); groups = list(dict.fromkeys(r[0] for r in rows)); y = 0; yt, yl = [], []
for gi, g in enumerate(groups):
    v = np.array([r[2] for r in rows if r[0] == g]); jit = np.linspace(-0.22, 0.22, len(v))   # FM2: bolme/katman sirasinda esit aralik; satir ici dikey konum anlamsiz
    ax.scatter(v, y + jit, marker='os^Dv'[gi], facecolors='none' if gi % 2 else 'k', edgecolors='k', s=12, zorder=3, lw=0.7)
    m = v.mean(); h = _st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    ax.errorbar(m, y - 0.38, xerr=h, fmt='|', color='k', ms=7, capsize=2, lw=0.9)
    yt.append(y); yl.append(LAB[g]); y -= 1.1
ax.axvline(0, color='0.5', lw=0.6, ls='--'); ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_xlabel('closed-set gain (points)')
ax.set_ylim(y + 0.5, 0.5); save(fig, 'fig2_clite_forest'); DATA['fig1'] = rows

# --- Sekil 3 (fig3_base_new_plane; DATA anahtari fig2): taban-yeni duzlemi (V6, K5 step), iso-Acc(all) cizgileri (test dengeli: 2000/2000 => Acc(all)=ortalama)
# FB2: lejant eksen disinda (alt orta), SOC B0R noktasi gizlenmez; FB3: K10 eklendi; FM1: yalin kodlar
fig, axs = plt.subplots(1, 2, figsize=(W2, 3.4), sharey=True, layout='constrained'); DATA['fig2'] = {}
arms = [('C10', 'o', False, 'C10'), ('K10', '^', True, 'K10'), ('CR', 's', False, 'CR'), ('V', 'v', True, 'V'), ('F', 'D', False, 'F'),
        ('B0R', 'x', None, 'B0R'), ('host:ncm', '+', None, 'host NCM'), ('host_aug:ncm', '*', True, 'host NCM, augmented'),
        ('host_aug:teen', 'h', True, 'host TEEN, augmented')]
for ax, fam in zip(axs, ('EOC', 'SOC')):
    T = json.load(open(f'{EV}/v6/summary_{fam}.json'))['table_means']
    for a, mk, filled, lab in arms:
        p = T[a]['K5_step']; sz = 14 if a == 'K10' else 22   # K10 CR'nin yaninda: kucuk dolu ucgen acik karenin icinde gorunur
        if filled is None: ax.scatter(p['novel'], p['base'], marker=mk, c='k', s=sz, label=lab, zorder=4, lw=0.8)
        else: ax.scatter(p['novel'], p['base'], marker=mk, facecolors='k' if filled else 'none', edgecolors='k', s=sz, label=lab, zorder=4 if filled else 3, lw=0.7)
        DATA['fig2'].setdefault(fam, {})[a] = p
    for acc in (25, 30, 35, 40, 45):
        xs = np.linspace(0, 40, 2); ax.plot(xs, 2 * acc - xs, color='0.75', lw=0.5, ls=':')
        xl = 2 * acc - 73                                    # etiket y=73 noktasinda, eksen icinde ise
        if 0 <= xl <= 39: ax.text(xl + 0.3, 72.5, f'Acc(all) {acc}' if acc == 45 else f'{acc}', fontsize=6, color='0.4', clip_on=True)
        yl_ = 2 * acc - 1                                   # sol kenar etiketi (25/30/35)
        if 31 <= yl_ <= 74 and acc < 40: ax.text(0.4, yl_ - 1.6, f'{acc}', fontsize=6, color='0.4')
    ax.set_xlim(0, 40); ax.set_ylim(30, 75); ax.set_xlabel('new-class accuracy (%)'); ax.set_title(f'ATRNet-STAR {fam}, 5s', fontsize=8)
axs[0].set_ylabel('base-class accuracy (%)')
fig.legend(*axs[0].get_legend_handles_labels(), loc='outside lower center', ncol=5, frameon=False); save(fig, 'fig3_base_new_plane')

# --- Sekil 5 (fig5_mstar_sessions; DATA anahtari fig4): MSTAR-FSCIL oturum dogruluklari. FM1: yalin kodlar; FM6: her serinin ayri cizgi turu, yildiz ms 5
M = json.load(open(f'{EV}/v6/mstar.json'))['table']; fig, ax = plt.subplots(figsize=(W1, 3.6), layout='constrained'); DATA['fig4'] = {}
for a, mk, ls, lab in [('CR', 's', '-', 'CR'), ('C10', 'o', (0, (1, 1)), 'C10'), ('V', 'v', '--', 'V'), ('F', 'D', (0, (6, 1.5, 1, 1.5)), 'F'),
                       ('host_aug:ncm', '*', (0, (3, 1, 1, 1, 1, 1)), 'host NCM, augmented'), ('B0R', 'x', (0, (7, 3)), 'B0R'), ('Ft-CNN', '^', (0, (1, 3)), 'Ft-CNN')]:
    At = M[a]['A_t']; ax.plot(range(1, len(At) + 1), At, marker=mk, ls=ls, color='k', ms=5 if mk == '*' else 3.5,
                              mfc={'s': 'white', 'o': '0.6', 'D': 'white'}.get(mk, 'k'), label=f"{lab} ({M[a]['avg_acc']:.1f})")
    DATA['fig4'][a] = At
ax.set_xlabel('session'); ax.set_ylabel('accuracy on seen classes (%)'); fig.legend(frameon=False, ncol=2, loc='outside lower center', handlelength=4); save(fig, 'fig5_mstar_sessions')

# --- Sekil 4 (fig4_gap_decomposition; DATA anahtari fig3): cip-NCM acigi ayristirmasi (K5 Acc(all)) — nokta grafigi (cubuk degil: eksen 0'dan baslamiyor)
# FM10: W = 30 ikili prototip ozeti evidence/v6/host_w30_summary.json'dan (runs_v6 host_w30.json summary kopyasi)
fig, ax = plt.subplots(figsize=(W1, 2.9), layout='constrained'); DATA['fig3'] = {}; yt, yl, y = [], [], 0
HW = json.load(open(f'{EV}/v6/host_w30_summary.json'))['folds']
for fam in ('EOC', 'SOC'):
    T = json.load(open(f'{EV}/v6/summary_{fam}.json'))['table_means']
    for aug, chip in (('', 'C10'), ('_aug', 'F')):
        bp = (100 * np.mean([HW[f'{fam}_f{i}']['binproto']['K5_step']['all'] for i in range(8)])
              if not aug else T['host_aug:binproto']['K5_step']['all'])   # ikili prototip, cip koluyla AYNI W (C10: 30, F: satici)
        vals = [T[f'host{aug}:ncm']['K5_step']['all'], bp, T[chip]['K5_step']['all']]
        ax.plot(vals, [y] * 3, color='0.6', lw=0.8, zorder=1)
        for v, mk, fc in zip(vals, ('o', 's', 'D'), ('white', '0.6', 'k')): ax.scatter(v, y, marker=mk, facecolors=fc, edgecolors='k', s=22, zorder=3)
        DATA['fig3'][f'{fam}{aug}'] = vals; yt.append(y); yl.append(f'{fam}, ' + ('augmented shots (F)' if aug else 'plain shots (C10)')); y -= 1
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(y + 0.4, 0.6); ax.set_xlabel('Acc(all), 5s (%)')
fig.legend(handles=[plt.Line2D([], [], marker=m, ls='', mfc=f, mec='k') for m, f in (('o', 'white'), ('s', '0.6'), ('D', 'k'))],
           labels=['host NCM', 'binary prototype, same W', 'on-chip learning'], frameon=False, ncol=2, loc='outside lower center')
save(fig, 'fig4_gap_decomposition')
json.dump(DATA, open(f'{OUT}/figure_data.json', 'w'), indent=1); print('sekiller:', sorted(os.listdir(OUT)))

import runpy; runpy.run_path('exp/make_schematic.py')   # P4d: Sekil 1 (sema, veri yok) ayni calistirmada
