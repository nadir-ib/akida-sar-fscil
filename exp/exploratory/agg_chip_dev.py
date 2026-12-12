import json,glob,sys,numpy as np
for bb in ('b0','b1ft'):
    for f in sorted(set(x.split('/')[-1][3:] for x in glob.glob(f'docs/paper/evidence/exploratory_v6/chip_{bb}/s*.json'))):
        rows={}
        for p in glob.glob(f'docs/paper/evidence/exploratory_v6/chip_{bb}/s?_{f}'):
            d=json.load(open(p))
            for r in d['runs']:
                for who in ('chip','ncm'):
                    x=r[who]['final']; rows.setdefault((r['K'],who),[]).append([x['all']['tie_random'],x['base']['tie_random'],x['novel']['tie_random'],x['HA']])
        for (K,who),v in sorted(rows.items()):
            m=100*np.mean(v,0); print(f"{bb:5s} {f[:-5]:16s} K{K:<2d} {who:4s} all {m[0]:5.1f} taban {m[1]:5.1f} yeni {m[2]:5.1f} HA {m[3]:5.1f}  n={len(v)}")
