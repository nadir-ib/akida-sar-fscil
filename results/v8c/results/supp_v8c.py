"""Descriptive supplement tables for V8-C (no new statistic): per-seed means of H6/H1/H3 and F_sep selections.
Reads analysis_v8c.json (per_backbone) and runs_v8c/EOC_*/fsep/select.json. Output: supp_v8c.json."""
import json, glob, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f'{H}/../../../../..')
r = json.load(open(f'{H}/analysis_v8c.json')); pb = r['per_backbone']
out = {'label': 'V8-C descriptive supplement tables (2 Dec 2026, after the analysis; no new test)', 'per_seed': {}, 'fsep': []}
for k in (0, 1):
    out['per_seed'][f'seed{k}'] = {h: {'mean_over_folds': float(np.mean([pb[f'EOC_f{f}_s{k}'][h]['mean'] for f in range(8)])),
                                       'n_neg': int(sum(pb[f'EOC_f{f}_s{k}'][h]['mean'] < 0 for f in range(8)))}
                                   for h in ('H6', 'H1', 'H3', 'H7_ausuc')}
for p in sorted(glob.glob(f'{ROOT}/runs_v8c/EOC_f*_s*/fsep/select.json')):
    s = json.load(open(p))
    out['fsep'].append(dict(backbone=s['backbone'], chosen=s['chosen'], W=s['chosen_W'], W_vendor=s['W_vendor'],
                            edges_remaining=s['edges_remaining'], hard_edges=s['hard_edges'], n_configs=s['n_configs']))
ch = [x['chosen'] for x in out['fsep']]
out['fsep_ranges'] = {k: sorted({c[k] for c in ch}) for k in ch[0]}
out['n_with_edge'] = sum(bool(x['edges_remaining']) for x in out['fsep'])
json.dump(out, open(f'{H}/supp_v8c.json', 'w'), indent=1)
print(json.dumps(out['per_seed'], indent=0)); print(out['fsep_ranges'], out['n_with_edge'])
for x in out['fsep']: print(x['backbone'], x['chosen'], x['W'], x['edges_remaining'], x['hard_edges'])
