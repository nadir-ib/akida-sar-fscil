"""Shared helpers for the review_pubscope2 additions (host only, read only on runs_v7/ and evidence/v7*/).
Statistics follow exp/v7_aggregate.py: unit = fold (mean over repeats), n = 8, Nadeau-Bengio corrected SE
sd * sqrt(1/n + rho0/(1 - rho0)), rho0 = 0.125, t_{0.975, n-1}. v7_common is imported unchanged (frozen helpers)."""
import os, sys, json, math, hashlib
import numpy as np
from scipy import stats

REPO = '/home/umut/DEV/Radar-Classification'
RUNS = f'{REPO}/runs_v7'
OUT = f'{REPO}/docs/paper/evidence/review_pubscope2/additions'
SUMMARY = f'{REPO}/docs/paper/evidence/v7/summary_EOC.json'
sys.path.insert(0, f'{REPO}/exp')
import v7_common as vc  # noqa: E402

RHO0, LEVEL, CHANCE, NB, NN, FOLDS = 0.125, 0.95, 2.5, 35, 5, list(range(8))


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def ci(d, rho0=RHO0):
    """Corrected 95% CI of the mean of fold values d (same formula as v7_aggregate.corrected_ci)."""
    d = np.asarray(d, float); n = len(d); m = float(d.mean())
    se = float(d.std(ddof=1) * math.sqrt(1 / n + rho0 / (1 - rho0)))
    h = float(stats.t.ppf(0.5 + LEVEL / 2, n - 1) * se)
    return dict(mean=m, lo=m - h, hi=m + h, se=se, n=n, n_neg=int((d < 0).sum()), n_pos=int((d > 0).sum()),
                per_fold=[float(x) for x in d])


def load_json(p, cache={}):
    if p not in cache:
        cache[p] = json.load(open(p))
    return cache[p]


def runs(f, rel, K, mode, shot='acq'):
    d = load_json(f'{RUNS}/EOC_f{f}/{rel}')
    return {r['rep']: r for r in d['runs'] if r['K'] == K and r['mode'] == mode and r['shot_mode'] == shot}


def manifest(f):
    return load_json(f'{RUNS}/manifests/EOC_f{f}.json')


def clean(o):
    """Strict JSON: NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        o = float(o); return o if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = f'{OUT}/{name}'
    tmp = p + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(clean(obj), fh, indent=1, allow_nan=False)
    os.replace(tmp, p)
    return p
