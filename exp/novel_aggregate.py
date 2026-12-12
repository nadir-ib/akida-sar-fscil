"""P6 birlestirme — FROZEN_PROTOCOL_V3_P6. Tekrarlar bolme icinde ortalanir; GA yalniz bolme duzeyinde (n=5, t(4)).
Denetim B1 notu: bolmeler bagimsiz degil (test goruntuleri paylasiliyor) — GA'lar iyimser."""
import json, glob, statistics as st, math, collections, sys
T4 = 2.776
def ci(v):
    n = len(v); m = st.mean(v); sd = st.stdev(v) if n > 1 else 0.0; h = T4 * sd / math.sqrt(n)
    return m, m - h, m + h
chip = collections.defaultdict(list)
for f in sorted(glob.glob('docs/paper/evidence/novel/parts/s*_r*.json')):
    j = json.load(open(f)); s = j['run'].split('_s')[-1]
    for r in j['runs']: chip[s].append(r)
flo = {}
for f in sorted(glob.glob('docs/paper/evidence/novel_float/s*.json')):
    j = json.load(open(f)); flo[j['run'].split('_s')[-1]] = j
S = sorted(set(chip) & set(flo))
print(f"bolmeler: {S}  cip tekrar/bolme: {[len(chip[s])//4 for s in S]}")
ham = sum(r['chip']['hamming_base'] for s in S for r in chip[s]); thr = sum(r['chip']['thr_delta_base'] for s in S for r in chip[s])
nrun = sum(len(chip[s]) for s in S)
print(f"I3a: taban Hamming toplami {ham}, threshold farki {thr}, kosu {nrun}  -> {'SAGLANDI' if ham==0 and thr==0 else 'DUSTU'}\n")
out = {'n_splits': len(S), 'I3a': {'hamming': ham, 'thr': thr, 'n_runs': nrun}, 'cells': {}}
def per_split(method, K, mode, key):
    v = []
    for s in S:
        if method in ('chip', 'ncm'):
            rs = [r for r in chip[s] if r['K'] == K and r['mode'] == mode]
            v.append(st.mean(r[method]['final'][key]['tie_random'] if key != 'HA' else r[method]['final']['HA'] for r in rs))
        else:
            rs = [r for r in flo[s][method] if r['K'] == K]
            if not rs: return None
            v.append(st.mean(r[key] for r in rs))
    return v
for K, mode in [(1, 'step'), (5, 'step'), (10, 'step'), (5, 'seq')]:
    print(f"=== K={K} {mode} ===")
    print(f"{'yontem':8s} | {'taban':22s} | {'yeni':22s} | {'HA':22s}")
    cell = {}
    for meth in ('chip', 'ncm', 'ft', 'oracle'):
        if meth in ('ft', 'oracle') and mode == 'seq': continue
        row = {}
        for key in ('base', 'novel', 'HA'):
            v = per_split(meth, K, mode, key)
            if v is None: row = None; break
            row[key] = v
        if row is None: continue
        cell[meth] = row
        fmt = lambda v: "%.3f [%.3f,%.3f]" % ci(v)
        print(f"{meth:8s} | {fmt(row['base'])} | {fmt(row['novel'])} | {fmt(row['HA'])}")
    if 'chip' in cell and 'ncm' in cell:
        for key in ('base', 'novel', 'HA'):
            d = [a - b for a, b in zip(cell['chip'][key], cell['ncm'][key])]
            m, lo, hi = ci(d)
            print(f"  cip-NCM {key:6s}: {m*100:+6.2f} puan [{lo*100:+6.2f},{hi*100:+6.2f}]  {sum(x>0 for x in d)}/{len(d)} cip lehine")
    out['cells'][f'K{K}_{mode}'] = cell
    print()
json.dump(out, open('docs/paper/evidence/novel/summary.json', 'w'), indent=1)
print("yazildi: docs/paper/evidence/novel/summary.json")
