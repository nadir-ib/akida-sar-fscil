"""V4 toplama — FROZEN_PROTOCOL_V4_ATRNET (md5 acc20267). Bolme duzeyi, t(4) GA."""
import json, glob, statistics as st, math, os
T4 = 2.776
def ci(v):
    m = st.mean(v); h = T4 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0; return m, m - h, m + h
out = {}
for S in ('EOC', 'SOC'):
    rows = []
    for sp in range(1, 6):
        f = f'docs/paper/evidence/atrnet_clite/{S}_s{sp}.json'
        if not os.path.exists(f): continue
        j = json.load(open(f)); a = j['arms'][str(j['chosen_ceil'])]; b = j['arms'][str(j['baseline_ceil'])]
        sel = {x['ceil']: x for x in j['selection']}
        m = json.load(open(f'runs_atrnet/ATR_{S}_s{sp}/manifest.json'))['closed_set']
        n = None; fn = f'docs/paper/evidence/atrnet_clite/{S}_s{sp}_ncm.json'
        if os.path.exists(fn): n = json.load(open(fn))['arms']['clite']['cells'].get('cosine_all', {}).get('tie_random_mean')
        rows.append(dict(sp=sp, ceil=j['chosen_ceil'], occ_old=sel[3.75]['occupancy'], occ_new=sel[j['chosen_ceil']]['occupancy'],
                         old=b['test_tie_random_mean'], new=a['test_tie_random_mean'], float_test=m['float_test'],
                         quant_test=m['quant_test'], ncm=n))
    if not rows: continue
    d = [r['new'] - r['old'] for r in rows]; mm, lo, hi = ci(d); pos = sum(x > 0 for x in d)
    print(f"=== {S} ({len(rows)} bolme) ===")
    print("bolme tavan  doluluk 3.75->yeni   cip@3.75  cip@C-lite  fark    | float  4-bit  NCM@C-lite")
    for r in rows:
        print(f"  s{r['sp']}  {r['ceil']:4.2f}   {r['occ_old']*100:5.1f}% -> {r['occ_new']*100:5.1f}%   {r['old']:.4f}    {r['new']:.4f}   "
              f"{(r['new']-r['old'])*100:+6.2f}  | {r['float_test']:.3f}  {r['quant_test']:.3f}  {r['ncm'] if r['ncm'] is None else round(r['ncm'],4)}")
    print(f"  C-lite kazanci: {mm*100:+.2f} puan  GA [{lo*100:+.2f},{hi*100:+.2f}]  {pos}/{len(rows)} bolmede artis")
    if S == 'EOC': print(f"  H1 (>=4/5 artis): {'GECTI' if pos >= 4 and len(rows) == 5 else ('KALDI' if len(rows) == 5 else 'eksik')}")
    ncm = [r['ncm'] for r in rows if r['ncm'] is not None]
    if len(ncm) == len(rows):
        dn = [r['new'] - r['ncm'] for r in rows]; a2, l2, h2 = ci(dn)
        print(f"  cip(C-lite) - NCM: {a2*100:+.2f} [{l2*100:+.2f},{h2*100:+.2f}]  {sum(x>0 for x in dn)}/{len(rows)} cip lehine")
    out[S] = dict(rows=rows, gain_mean=mm, gain_ci=[lo, hi], n_pos=pos, n=len(rows))
    print()
if 'EOC' in out and 'SOC' in out and out['EOC']['n'] == 5 and out['SOC']['n'] == 5:
    print(f"H2 (SOC kazanci < EOC kazanci): SOC {out['SOC']['gain_mean']*100:+.2f} vs EOC {out['EOC']['gain_mean']*100:+.2f}"
          f" -> {'GECTI' if out['SOC']['gain_mean'] < out['EOC']['gain_mean'] else 'KALDI'}")
json.dump(out, open('docs/paper/evidence/atrnet_clite/summary.json', 'w'), indent=1)
