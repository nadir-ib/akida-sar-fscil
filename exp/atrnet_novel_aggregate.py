"""V5 EK — ATRNet yeni-sinif NPC kurali. Bagimsiz onay. Bolme duzeyi t(4)."""
import json, glob, statistics as st, math, collections, os
T4 = 2.776
def ci(v):
    m = st.mean(v); h = T4 * st.stdev(v) / math.sqrt(len(v)); return m, m - h, m + h
O = 'docs/paper/evidence/atrnet_novel'
out = {}
for S in ('EOC', 'SOC'):
    print(f"=== {S} ===")
    for K, npc in ((1, 1), (5, 2), (10, 5)):
        rows = []
        for sp in range(1, 6):
            b = [r for f in glob.glob(f'{O}/{S}_s{sp}_npc10_r*.json') for r in json.load(open(f))['runs'] if r['K'] == K]
            q = [r for f in glob.glob(f'{O}/{S}_s{sp}_K{K}_npc{npc}_r*.json') for r in json.load(open(f))['runs']]
            if not b or not q: continue
            g = lambda R, m, k: st.mean((r[m]['final'][k]['tie_random'] if k != 'HA' else r[m]['final']['HA']) for r in R)
            rows.append(dict(sp=sp, n10=g(b, 'chip', 'novel'), nr=g(q, 'chip', 'novel'), ncm=g(q, 'ncm', 'novel'),
                             b10=g(b, 'chip', 'base'), br=g(q, 'chip', 'base'), h10=g(b, 'chip', 'HA'), hr=g(q, 'chip', 'HA'),
                             ham=sum(r['chip']['hamming_base'] for r in b + q)))
        if len(rows) < 2: print(f"  K={K}: eksik ({len(rows)} bolme)"); continue
        d = [r['nr'] - r['n10'] for r in rows]; m, lo, hi = ci(d); pos = sum(x > 0 for x in d)
        dh = [r['hr'] - r['h10'] for r in rows]; mh, lh, hh = ci(dh)
        db = [r['br'] - r['b10'] for r in rows]; mb, lb, hb = ci(db)
        dn = [r['nr'] - r['ncm'] for r in rows]; mn, ln, hn = ci(dn)
        verdict = ('GECTI' if pos >= 4 else 'KALDI') if K in (1, 5) and len(rows) == 5 else ''
        print(f"  K={K:2d} NPC={npc}: yeni {st.mean(r['n10'] for r in rows):.3f} -> {st.mean(r['nr'] for r in rows):.3f}  "
              f"fark {m*100:+6.2f} [{lo*100:+.2f},{hi*100:+.2f}] {pos}/{len(rows)} {('H-NPC '+verdict) if verdict else ''}")
        print(f"          HA {mh*100:+6.2f} [{lh*100:+.2f},{hh*100:+.2f}] {sum(x>0 for x in dh)}/{len(rows)}  taban bedeli {mb*100:+6.2f} "
              f"[{lb*100:+.2f},{hb*100:+.2f}]  cip(kural)-NCM yeni {mn*100:+6.2f} [{ln*100:+.2f},{hn*100:+.2f}]  Hamming {sum(r['ham'] for r in rows)}")
        out[f'{S}_K{K}'] = dict(rows=rows, novel_gain=[m, lo, hi], n_pos=pos, HA_gain=[mh, lh, hh], base_cost=[mb, lb, hb], vs_ncm=[mn, ln, hn])
json.dump(out, open(f'{O}/summary.json', 'w'), indent=1)
