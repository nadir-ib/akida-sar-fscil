"""FROZEN_PROTOCOL_V6 §8 — MSTAR-FSCIL oturum tablosu (hipotezsiz) + sabit basik kurali (CR kolu Avg.Acc).
A_1 = taban oturumu (cip: chip.before; host: before), A_2..A_7 = sabit sirali 1-way 5-shot oturumlari, gorulen tum siniflar.
Avg.Acc = ortalama(A_1..A_7); PD = A_1 - A_7. Deneme (T=10) birimi; ortalama +- std. Bag-rastgele skor."""
import json, os, numpy as np
E = 'runs_v6/mstar/MSTAR_fscil/v6'; EH = 'runs_reanalysis_A/host/MSTAR_fscil'; OUT = 'runs_reanalysis_A/agg/mstar.json'  # reanalysis A: host JSONs re-computed


def rows_chip(arm):
    d = json.load(open(f'{E}/{arm}.json')); R = []
    for r in d['runs']:
        if r['mode'] != 'seq': continue
        A = [r['chip']['before']['base']['tie_random']] + [s['all']['tie_random'] for s in r['chip']['sessions']]
        f = r['chip']['final']; R.append(dict(A=A, base=f['base']['tie_random'], novel=f['novel']['tie_random'], HA=f['HA']))
    return R


def rows_host(fn, meth):
    d = json.load(open(f'{EH}/{fn}.json')); R = []
    for r in d['runs']:
        if r['mode'] != 'seq': continue
        x = r[meth]; A = [x['before']] + [s['all'] for s in x['sessions']]
        R.append(dict(A=A, base=x['final']['base'], novel=x['final']['novel'], HA=x['final']['HA']))
    return R


def summarise(R):
    A = 100 * np.array([r['A'] for r in R])
    return dict(n=len(R), A_t=A.mean(0).round(2).tolist(), A_t_std=A.std(0, ddof=1).round(2).tolist(),
                avg_acc=float(A.mean(1).mean()), avg_acc_std=float(A.mean(1).std(ddof=1)), pd=float((A[:, 0] - A[:, -1]).mean()),
                base=float(100 * np.mean([r['base'] for r in R])), novel=float(100 * np.mean([r['novel'] for r in R])),
                HA=float(100 * np.mean([r['HA'] for r in R])))


T = {arm: summarise(rows_chip(arm)) for arm in ('C10', 'CR', 'F', 'V', 'K10', 'B0R')}
for fn in ('host', 'host_aug'):
    for m in ('ncm', 'cl2n', 'teen', 'binproto'):
        T[f'{fn}:{m}'] = summarise(rows_host(fn, m))
fl = 'docs/paper/evidence/v6/mstar_float.json'
if os.path.exists(fl):
    d = json.load(open(fl))
    A = 100 * np.array([[s['all'] for s in r['sessions']] for r in d['ft']])
    T['Ft-CNN'] = dict(n=len(A), A_t=A.mean(0).round(2).tolist(), avg_acc=float(A.mean(1).mean()), pd=float((A[:, 0] - A[:, -1]).mean()))
    if d['oracle']:
        T['Oracle(A_7)'] = dict(n=len(d['oracle']), A_7=float(100 * np.mean([r['all'] for r in d['oracle']])))
cr = T['CR']['avg_acc']
rule = ('>=75.26: FCPC NCM taban cizgisi duzeyinde' if cr >= 75.26 else
        '>=65.54: MSTAR FSCIL yontemlerinin araliginda' if cr >= 65.54 else '<65.54: manset mekanizmalarda kalir')
out = dict(protocol='FROZEN_PROTOCOL_V6 md5 61a0221f §8', table=T, headline_rule=dict(arm='CR', avg_acc=cr, verdict=rule),
           references=dict(FCPC_NCM_base=75.26, FACT_lowest=65.54, FCPC=83.03, DTAC=82.12, DILHyFS=91.14),
           clite_choice=json.load(open(f'{E}/clite_choice.json')))
os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(out, open(OUT, 'w'), indent=1)
for k, v in T.items():
    print(f"{k:18s} " + (f"Avg {v['avg_acc']:.2f} PD {v['pd']:.2f} A_t {v['A_t']}" if 'avg_acc' in v else f"A_7 {v['A_7']:.2f}"))
print('BASLIK KURALI (CR):', round(cr, 2), '->', rule)
