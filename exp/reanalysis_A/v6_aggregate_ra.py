"""[reanalysis A copy of exp/v6_aggregate.py: chip JSONs read from runs_v6 (saved, unchanged); HOST JSONs read from the
re-computed files under runs_reanalysis_A/host/<fold>/ (env RA_HOST, default). Output dir via --out-dir. Logic unchanged.]
F6.1 — FROZEN_PROTOCOL_V6 (md5 61a0221f) analizi. Birim = katman (tekrar ortalamasi). Bag-rastgele skor.
H6.1, H6.2, H6.4: tek yonlu t(7), Holm (aile sabit), sonra >=7/8; IUT p = bilesen p'lerinin buyugu.
E6.5: TOST delta=2 (F vs host NCM+aug, K5 Acc(all)). H6.3: CR vs C10 K1 (a) yeni p<.05 & >=7/8, (b) Acc(all) tek yonlu %95 ust < +2.
Ek: isaret, Wilcoxon, sinif-grubu permutasyonu (isaret cevirme, kesin 2^8). MSTAR: oturum tablosu + basik kurali.
Cikti: docs/paper/evidence/v6/summary_<aile>.json ve mstar.json"""
import os, sys, json, glob, itertools, argparse
import numpy as np
HOSTROOT = os.environ.get('RA_HOST', 'runs_reanalysis_A/host')
HP = lambda d, fn: f"{HOSTROOT}/{d.split('/')[-2]}/{fn}"
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--family', default='EOC'); ap.add_argument('--out-dir', default='docs/paper/evidence/v6')
A = ap.parse_args(); os.makedirs(A.out_dir, exist_ok=True)
DELTA, ALPHA = 2.0, 0.05


def chip(path, case, field):
    d = json.load(open(path)); K, mode = int(case[1:].split('_')[0]), case.split('_')[1]
    rs = [r for r in d['runs'] if r['K'] == K and r['mode'] == mode]
    if field == 'closed':
        return 100 * np.mean([r['chip']['before']['base']['tie_random'] for r in rs])
    return 100 * np.mean([r['chip']['final'][field]['tie_random'] if field != 'HA' else r['chip']['final']['HA'] for r in rs])


def host(path, meth, case, field):
    return 100 * json.load(open(path))['summary'][meth][case][field]


def onesided(d):          # H1: ortalama > 0
    d = np.asarray(d, float); n = len(d)
    if n < 2 or d.std(ddof=1) == 0: return float('nan')
    return float(stats.t.sf(d.mean() / (d.std(ddof=1) / np.sqrt(n)), n - 1))


def ci(d, lvl=0.95):
    d = np.asarray(d, float); n = len(d); h = stats.t.ppf(0.5 + lvl / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return [float(d.mean() - h), float(d.mean() + h)]


def perm_p(d):            # isaret cevirme kesin permutasyon (katman = sinif grubu)
    d = np.asarray(d, float); obs = d.mean(); n = len(d)
    vals = [np.mean(d * np.array(s)) for s in itertools.product([1, -1], repeat=n)]
    return float(np.mean([v >= obs - 1e-12 for v in vals]))


def describe(d):
    d = np.asarray(d, float)
    w = stats.wilcoxon(d, alternative='greater').pvalue if len(d) >= 2 and np.any(d != 0) else float('nan')
    return dict(diffs=d.round(3).tolist(), mean=float(d.mean()), ci95_unadj=ci(d), p_one_sided=onesided(d), n_pos=int((d > 0).sum()),
                n=int(len(d)), sign_p=float(stats.binomtest(int((d > 0).sum()), len(d), 0.5, alternative='greater').pvalue),
                wilcoxon_p=float(w), perm_p=perm_p(d))


folds = sorted(glob.glob(f'runs_v6/atr/{A.family}_f*/v6/DONE'))
dirs = [os.path.dirname(f) for f in folds]
if not dirs: sys.exit('tamamlanmis katman yok')
get = lambda arm, case, field: [chip(f'{d}/{arm}.json', case, field) for d in dirs]
out = {'protocol': 'FROZEN_PROTOCOL_V6 md5 61a0221f', 'family': A.family, 'folds': [d.split('/')[-2] for d in dirs],
       'clite_choice': [json.load(open(f'{d}/clite_choice.json')) for d in dirs]}

# --- hipotez bilesenleri
H = {}
H['H6.1'] = {'closed': describe(np.subtract(get('C10', 'K5_step', 'closed'), get('K10', 'K5_step', 'closed')))}
H['H6.2'] = {m: describe(np.subtract(get('F', 'K5_step', m), get('C10', 'K5_step', m))) for m in ('all', 'novel')}
H['H6.4'] = {m: describe(np.subtract(get('CR', 'K5_step', m), get('B0R', 'K5_step', m))) for m in ('all', 'novel')}
fam = {k: max(v[m]['p_one_sided'] for m in v) for k, v in H.items()}          # IUT p
order = sorted(fam, key=lambda k: fam[k]); m = len(fam); holm, stop = {}, False
for i, k in enumerate(order):
    rej = (not stop) and fam[k] <= ALPHA / (m - i); stop = stop or not rej; holm[k] = bool(rej)
need = 7 if len(dirs) == 8 else int(np.ceil(0.875 * len(dirs)))
verdict = {k: bool(holm[k] and all(H[k][x]['n_pos'] >= need for x in H[k])) for k in H}
out['primary'] = dict(components=H, iut_p=fam, holm_reject=holm, min_folds_same_direction=need, verdict=verdict)

# --- E6.5 TOST (F vs NCM+aug, K5 Acc(all))
dF = np.subtract(get('F', 'K5_step', 'all'), [host(HP(d, 'host_aug.json'), 'ncm', 'K5_step', 'all') for d in dirs])
lo_p = float(stats.t.sf((dF.mean() + DELTA) / (dF.std(ddof=1) / np.sqrt(len(dF))), len(dF) - 1))
hi_p = float(stats.t.cdf((dF.mean() - DELTA) / (dF.std(ddof=1) / np.sqrt(len(dF))), len(dF) - 1))
out['E6.5'] = dict(diff=describe(dF), tost_p=max(lo_p, hi_p), ci90=ci(dF, 0.90), equivalent=bool(max(lo_p, hi_p) < ALPHA))

# --- H6.3 yeniden uretim
dn = np.subtract(get('CR', 'K1_step', 'novel'), get('C10', 'K1_step', 'novel'))
da = np.subtract(get('CR', 'K1_step', 'all'), get('C10', 'K1_step', 'all'))
ub = float(da.mean() + stats.t.ppf(0.95, len(da) - 1) * da.std(ddof=1) / np.sqrt(len(da)))
out['H6.3'] = dict(novel=describe(dn), all=describe(da), all_upper95=ub,
                   pass_a=bool(onesided(dn) < ALPHA and (dn > 0).sum() >= need), pass_b=bool(ub < DELTA))

# --- betimsel tablo: tum kollar, tum K
cases = ('K1_step', 'K5_step', 'K10_step', 'K5_seq')
tab = {}
for arm in ('C10', 'CR', 'F', 'V', 'K10', 'B0R'):
    for c in cases:
        tab.setdefault(arm, {})[c] = {f: float(np.mean(get(arm, c, f))) for f in ('closed', 'all', 'base', 'novel', 'HA')}
for hf in ('host', 'host_aug'):
    for meth in ('ncm', 'cl2n', 'teen', 'binproto'):
        for c in cases:
            tab.setdefault(f'{hf}:{meth}', {})[c] = {f: float(np.mean([host(HP(d, f'{hf}.json'), meth, c, f) for d in dirs])) for f in ('all', 'base', 'novel', 'HA')}
out['table_means'] = tab
json.dump(out, open(f'{A.out_dir}/summary_{A.family}.json', 'w'), indent=1)

print(f"{A.family}: {len(dirs)} katman")
for k, v in H.items():
    print(f"  {k}: " + ' | '.join(f"{x} {v[x]['mean']:+.2f} [{v[x]['ci95_unadj'][0]:+.2f},{v[x]['ci95_unadj'][1]:+.2f}] p1={v[x]['p_one_sided']:.4f} {v[x]['n_pos']}/{v[x]['n']}" for x in v)
          + f"  -> IUT p {fam[k]:.4f} Holm {holm[k]} HUKUM {verdict[k]}")
e = out['E6.5']; print(f"  E6.5 F-NCMaug {e['diff']['mean']:+.2f} 90%GA {np.round(e['ci90'],2)} TOST p {e['tost_p']:.4f} esdeger {e['equivalent']}")
h = out['H6.3']; print(f"  H6.3 yeni {h['novel']['mean']:+.2f} all {h['all']['mean']:+.2f} ust95 {ub:+.2f} a {h['pass_a']} b {h['pass_b']}")
for arm in tab:
    print(f"  {arm:16s} " + ' '.join(f"{c}: all {tab[arm][c]['all']:.1f}/yeni {tab[arm][c]['novel']:.1f}" for c in ('K1_step', 'K5_step', 'K10_step')))
