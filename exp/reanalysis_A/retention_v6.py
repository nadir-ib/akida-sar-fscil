"""Reanalysis A: V6 EOC new-class retention values quoted in FROZEN_PROTOCOL_V7 §18 (forking-path disclosure).
theta = mean_f(N^F_f - c) / mean_f(N^NCM(aug)_f - c), V7 §8 construction applied to V6 (8 EOC folds, 5 repeats, step mode).
N^F = chip arm F new-class accuracy (tie-random), from the SAVED V6 chip JSONs runs_v6/atr/EOC_f*/v6/F.json (chip side).
N^NCM = host cosine NCM with augmented shots, new-class accuracy, from host_aug.json: computed twice, from the saved V6
file and from the re-computed file under runs_reanalysis_A/host/ (host side). Endpoint averages: average over K first."""
import json, numpy as np
R6, RH = 'runs_v6/atr', 'runs_reanalysis_A/host'
def fold_means(K, host_root):
    ch, ho = [], []
    for f in range(8):
        c = json.load(open(f'{R6}/EOC_f{f}/v6/F.json'))
        h = json.load(open(f'{R6}/EOC_f{f}/v6/host_aug.json' if host_root is None else f'{host_root}/EOC_f{f}/host_aug.json'))
        ch.append(np.mean([100 * r['chip']['final']['novel']['tie_random'] for r in c['runs'] if r['K'] == K and r['mode'] == 'step']))
        ho.append(np.mean([100 * r['ncm']['final']['novel'] for r in h['runs'] if r['K'] == K and r['mode'] == 'step']))
    return np.array(ch), np.array(ho)
def theta(Ks, c, host_root):
    ch = np.mean([fold_means(K, host_root)[0] for K in Ks], 0); ho = np.mean([fold_means(K, host_root)[1] for K in Ks], 0)
    return float(np.mean(ch - c) / np.mean(ho - c)), float(ch.mean()), float(ho.mean())
out = {}
for src, root in (('saved_host', None), ('recomputed_host', RH)):
    d = {}
    for c in (10.0, 2.5, 0.0):
        th, a, b = theta([5], c, root); d[f'K5_c{c:g}'] = dict(theta=th, chip_new_mean=a, host_ncm_aug_new_mean=b)
    for name, Ks in (('K10', [10]), ('meanK5_10', [5, 10]), ('meanK1_5_10', [1, 5, 10])):
        th, a, b = theta(Ks, 10.0, root); d[f'{name}_c10'] = dict(theta=th, chip_new_mean=a, host_ncm_aug_new_mean=b)
    out[src] = d
print(json.dumps(out, indent=1))
json.dump(out, open('runs_reanalysis_A/agg/retention_v6.json', 'w'), indent=1)
