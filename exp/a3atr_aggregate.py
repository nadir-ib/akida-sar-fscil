"""V6 §4 A3-ATR (betimsel): kisitsiz ImageNet ResNet50/DenseNet121 (a3_confirm.py degistirilmeden) vs cip kapali-kume,
ATRNet EOC 8 katman. Katman basina mimari ortalamasi; esli fark cip(K10: tavan 1.0 ve C10: C-lite) - kisitsiz."""
import json, numpy as np, collections
from scipy import stats
R = collections.defaultdict(list)
for l in open('docs/paper/evidence/v6/a3_atr/results.jsonl'):
    x = json.loads(l); R[(x['run'], x['arch'])].append(100 * x['test'])
folds = [f'EOC_f{i}' for i in range(8)]
def chip(f, arm):
    d = json.load(open(f'runs_v6/atr/{f}/v6/{arm}.json'))
    return 100 * np.mean([r['chip']['before']['base']['tie_random'] for r in d['runs'] if r['K'] == 5 and r['mode'] == 'step'])
out = {'per_fold': {}}
for f in folds:
    out['per_fold'][f] = {a: float(np.mean(R[(f, a)])) for a in ('resnet50', 'densenet121')}
    out['per_fold'][f].update(C10=chip(f, 'C10'), K10=chip(f, 'K10'))
def cmp(a, b):
    d = np.array([out['per_fold'][f][a] - out['per_fold'][f][b] for f in folds]); h = stats.t.ppf(.975, 7) * d.std(ddof=1) / np.sqrt(8)
    return dict(mean=float(d.mean()), ci95=[float(d.mean() - h), float(d.mean() + h)], n_pos=int((d > 0).sum()))
out['means'] = {k: float(np.mean([out['per_fold'][f][k] for f in folds])) for k in ('resnet50', 'densenet121', 'C10', 'K10')}
out['diffs'] = {f'{c}-{u}': cmp(c, u) for c in ('C10', 'K10') for u in ('resnet50', 'densenet121')}
json.dump(out, open('docs/paper/evidence/v6/a3_atr/summary.json', 'w'), indent=1); print(json.dumps({'means': out['means'], 'diffs': out['diffs']}, indent=1))
