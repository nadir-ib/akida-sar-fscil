"""Names-only analysis of the V7 manifests (no image, no chip). M2b pool overlap, M2c band/guard geometry."""
import json, re, sys
R = '/home/umut/DEV/Radar-Classification/runs_v7/manifests'
RE = re.compile(r'^([A-Z]+)_([A-Z]{2})_(\d+)_(\d+)_(\d+)\.tif$')
az = lambda n: int(RE.match(n).group(4))
def circ(a, b):
    d = abs(a - b) % 360; return min(d, 360 - d)
F = [json.load(open(f'{R}/EOC_f{f}.json')) for f in range(8)]
T = {}
for m in F:
    for c, e in m['classes'].items():
        t = T.setdefault(c, {})
        for r in ('train', 'val', 'pool', 'band_az', 'guard_az', 'n_distinct_az'):
            if r in e:
                if r in t: assert t[r] == e[r], (c, r)
                t[r] = e[r]
ov_tr, ov_va, uni15, mind, mind_band, guard_n, band_k, pool_in_band, minvaltr_edge = [], [], set(), [], [], [], [], [], []
for c, t in sorted(T.items()):
    tr, va, po = set(t['train']), set(t['val']), set(t['pool'])
    ov_tr.append(len(po & tr)); ov_va.append(len(po & va))
    uni15 |= {(c, n) for n in tr | va | po}
    d = min(circ(az(a), az(b)) for a in tr for b in va); mind.append(d)
    mind_band.append(min(circ(az(a), b) for a in tr for b in t['band_az']))
    guard_n.append(len(t['guard_az'])); band_k.append((len(t['band_az']), t['n_distinct_az']))
    pool_in_band.append(sum(az(n) in set(t['band_az']) for n in po))
    vaz = {az(n) for n in va}; edge = vaz & {b for b in t['band_az'] if any(circ(b, g) == 5 for g in t['guard_az'])}
    minvaltr_edge.append(len(edge))
import numpy as np
s = lambda x: dict(min=int(np.min(x)), median=float(np.median(x)), mean=round(float(np.mean(x)), 2), max=int(np.max(x)), sum=int(np.sum(x)))
out = dict(n_types=len(T), unique_15deg_files_train_val_pool=len(uni15),
           slots=sum(len(t['train']) + len(t['val']) + len(t['pool']) for t in T.values()),
           pool_overlap_own_train=s(ov_tr), pool_overlap_own_val=s(ov_va),
           pool_overlap_own_train_or_val=s([a + b for a, b in zip(ov_tr, ov_va)]),
           pool_files_in_own_band=s(pool_in_band),
           min_az_train_vs_val_deg=s(mind), min_az_train_vs_band_deg=s(mind_band),
           n_guard_az=s(guard_n), band_n_az=s([k for k, _ in band_k]), n_distinct_az=s([m for _, m in band_k]),
           types_with_val_at_band_edge=int(sum(1 for x in minvaltr_edge if x)))
print(json.dumps(out, indent=1))
# band contiguity in degrees: largest step between consecutive band azimuths (circular order inside the band)
gaps = []
for c, t in sorted(T.items()):
    b = t['band_az']; bs = sorted(b)
    # recover circular order: rotate at the largest gap among the band's own azimuths
    d = [(bs[(i + 1) % len(bs)] - bs[i]) % 360 for i in range(len(bs))]
    gaps.append(sorted(d)[-2] if len(d) > 1 else 0)    # largest internal step (the largest d is the outside arc)
print(json.dumps(dict(band_max_internal_step_deg=s(gaps), types_with_band_gap_gt5=int(sum(g > 5 for g in gaps)),
                      band_span_deg=s([5 * (len(t['band_az']) - 1) for t in T.values()])), indent=1))
