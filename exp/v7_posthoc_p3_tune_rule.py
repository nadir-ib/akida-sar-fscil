"""ADDENDUM V7-P3, P3-1 step 1: select the AkidaUnsupervised configuration per fold by SEPARATION on the D-TUNE
pseudo-incremental base split (base data only; software backend).

Split: rule_core.pseudo_split (= host_baselines_v7.tune: 30 pseudo-base + 5 pseudo-new of the 35 base types, K = 5
plain acquisition-distinct training shots, 5 pseudo-repeats, queries Fva), read through host_baselines_v7.KeyGuard, so
no test array, no real new-class shot and no new-pool image can be read. Scores per pseudo-repeat as
pseudo_frontier_diag.pseudo_scores (same streams as rule_core.pseudo_eval).
Per configuration (mean over the 5 pseudo-repeats): pseudo-AUSUC (percent of the unit square, exact frontier with
nb = 30), pseudo within-new 5-way accuracy, pseudo-HA, pseudo base and new (points, exact tie credit).
Criteria: 'sep' = max pseudo-AUSUC (ties: higher within-new, then closest to the registered configuration);
          'wn'  = max pseudo within-new (ties: higher pseudo-AUSUC, then closest to the registered configuration).
Stages (fixed in ADDENDUM_V7_P3.md, P3-1):
  S1: LC {0, .05, .1, .2, .4, .7, .85, 1.0} x NPC {1, 5, 10, 20} x W-factor {0.5, 1.0, 1.5}, vendor plasticity (96).
  S2: per criterion, at the fold's S1 best: initial {1.0, 0.5, 0.25} x min {0, .001, .01, .1, .3} (min <= initial) x
      decay {.05, .1, .25, .5} (56, includes the vendor plasticity).
  S3: per criterion, one-at-a-time outward steps from the S2 choice for every parameter on an extendable edge:
      NPC 20->40; W-factor 1.5->2.0, 0.5->0.25; decay .5->.75, .05->.01; initial .25->.1; min .3->.5
      (only if min <= initial). Final choice = criterion best over S2 + S3. No further iteration; remaining edges reported.
      Hard edges (not extendable): LC 0 and LC 1.0 (akida rejects LC outside [0, 1]: 'The learning competition must be
      between 0 and 1.'), NPC 1, min 0, initial 1.0.
Ties: secondary metric, then rule_sweep_tune.dist_to_registered, then the lexicographically smallest ckey (m-4).
Checks: the registered configuration's pseudo-HA must equal rule_sweep_grid.json for all 8 folds (|diff| <= 1e-12),
or the script aborts (m-10). Errored configurations are counted and printed per fold (M-4).
Output: docs/paper/evidence/v7_posthoc_p3/select_rule.json   (--dry: dry/select_rule_dry.json, fold 0, 3 configurations)
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_p3_tune_rule.py [--dry]"""
import os, sys, json, time, itertools, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_posthoc_p3_common as pc
import rule_sweep_tune as rt
import pseudo_frontier_diag as pfd

rc, vc, vp = pc.rc, pc.vc, pc.vp
LCS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 0.85, 1.0]
NPCS = [1, 5, 10, 20]
WFS = [0.5, 1.0, 1.5]
IPS = [1.0, 0.5, 0.25]
MPS = [0.0, 0.001, 0.01, 0.1, 0.3]
PDS = [0.05, 0.1, 0.25, 0.5]
EDGE = {'npc': {20: 40}, 'wf': {1.5: 2.0, 0.5: 0.25}, 'pd': {0.5: 0.75, 0.05: 0.01},
        'ip': {0.25: 0.1}, 'mp': {0.3: 0.5}}
HARD_EDGES = {'lc': (0.0, 1.0), 'npc': (1,), 'mp': (0.0,), 'ip': (1.0,)}
THREADS = 2
CRIT = {'sep': ('ausuc', 'wn'), 'wn': ('wn', 'ausuc')}
WORKERS = 16


def ckey(c):
    return rt.ckey(c)


def pseudo_metrics(f, cfg):
    """Mean over the 5 pseudo-repeats; per-repeat values kept."""
    Ss, yq = pfd.pseudo_scores(f, cfg)
    d = rc.pseudo_split(f); PB, PN = d['PB'], d['PN']; nb = len(PB)
    reps = []
    for S in Ss:
        _, B, N, _ = vp.exact_frontier(S, yq, nb)
        ev = vc.evaluate(S, yq, PB + PN, PB, PN, per_class=False)
        reps.append(dict(ausuc=100 * vp.ausuc(B, N), wn=100 * ev['within_new_exp'], HA=100 * ev['HA']['exp'],
                         base=100 * ev['base']['exp'], new=100 * ev['new']['exp']))
    out = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
    out['reps'] = reps; out['W'] = rc.W_of(cfg, d['Wv']); out['keys_read'] = d['keys_read']
    return out


def init_worker():
    pc.limit_threads(THREADS)


def job(args):
    f, c = args; t0 = time.perf_counter()
    try:
        r = pseudo_metrics(f, c); r['error'] = None
    except Exception as e:                                   # recorded, never dropped silently
        r = dict(ausuc=float('nan'), wn=float('nan'), HA=float('nan'), error=repr(e))
    r['wall_s'] = time.perf_counter() - t0
    return f, c, r


def choose(rows, crit):
    k1, k2 = CRIT[crit]
    ok = [r for r in rows if r['error'] is None and np.isfinite(r[k1])]
    best = max((r[k1], r[k2]) for r in ok)
    tied = [r for r in ok if (r[k1], r[k2]) == best]
    return min(tied, key=lambda r: (rt.dist_to_registered(r['cfg']), r['key'])), len(tied)


def rank_of(rows, cfg, crit):
    k1 = CRIT[crit][0]; ok = [r for r in rows if r['error'] is None]
    v = next(r[k1] for r in ok if r['key'] == ckey(cfg))
    return dict(rank=1 + sum(r[k1] > v for r in ok), n_configs=len(ok), registered=v, best=max(r[k1] for r in ok))


def edges_of(cfg):
    return {p: cfg[p] for p in EDGE if cfg[p] in EDGE[p]}


def hard_edges_of(cfg):
    return {p: cfg[p] for p, v in HARD_EDGES.items() if cfg[p] in v}


def rule_sweep_evaluated(f):
    """Configurations whose TEST readouts are already known from RULE_SWEEP (pseudo-HA choices, primary and extension)."""
    out = []
    for fn in ('rule_sweep_grid.json', 'rule_sweep_grid_ext.json'):
        G = json.load(open(f'{rc.REPO}/docs/paper/evidence/review_pubscope/{fn}'))
        out.append(ckey(G['folds'][str(f)]['chosen']))
    return out + [ckey(rc.REGISTERED)]


def s3_configs(cfg):
    out = []
    for p, ext in EDGE.items():
        if cfg[p] in ext:
            c = dict(cfg); c[p] = ext[cfg[p]]
            if c['mp'] <= c['ip']:
                out.append(c)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true',
                                                    help='fold 0, registered + 2 configurations; checks code and the reproduction of rule_sweep_grid.json')
    A = ap.parse_args(argv); t_all = time.perf_counter()
    cache = {}

    def run(jobs, pool):
        todo = [(f, c) for f, c in jobs if (f, ckey(c)) not in cache]
        todo.sort(key=lambda fc: -fc[1]['npc'] * fc[1]['wf'])
        for f, c, r in pool.imap_unordered(job, todo, chunksize=1):
            cache[(f, ckey(c))] = dict(fold=f, cfg=c, key=ckey(c), **r)
        return [cache[(f, ckey(c))] for f, c in jobs]

    if A.dry:
        cfgs = [dict(rc.REGISTERED), dict(lc=0.7, npc=1, wf=1.0, ip=1.0, mp=0.1, pd=0.25),
                dict(lc=0.1, npc=40, wf=2.0, ip=0.25, mp=0.0, pd=0.75)]
        with Pool(3, initializer=init_worker) as pool:
            rows = run([(0, c) for c in cfgs], pool)
        G = json.load(open(f'{rc.REPO}/docs/paper/evidence/review_pubscope/rule_sweep_grid.json'))
        reg_old = G['folds']['0']['registered']['HA']
        reg_new = rows[0]['HA'] / 100
        out = dict(label=pc.LABEL + ' | DRY RUN: code check only, not a result', fold=0,
                   rows=[{k: v for k, v in r.items() if k != 'reps'} for r in rows],
                   check_registered_pseudoHA_vs_rule_sweep_grid=dict(recomputed=reg_new, published=reg_old,
                                                                    abs_diff=abs(reg_new - reg_old)),
                   s3_from_registered=s3_configs(dict(rc.REGISTERED)), env=pc.env_meta(), wall_s=time.perf_counter() - t_all)
        pc.write_json(f'{pc.DRY_OUT}/select_rule_dry.json', out)
        print('dry: registered pseudo-HA reproduction |diff| =', abs(reg_new - reg_old), '| errors:',
              [r['error'] for r in rows], '| wall', round(time.perf_counter() - t_all, 1), 's')
        return 0

    s1 = [dict(lc=lc, npc=n, wf=w, ip=1.0, mp=0.1, pd=0.25) for lc, n, w in itertools.product(LCS, NPCS, WFS)]
    assert any(ckey(c) == ckey(rc.REGISTERED) for c in s1)
    folds = {}
    t = {}
    with Pool(WORKERS, initializer=init_worker) as pool:
        t0 = time.perf_counter(); R1 = run([(f, c) for f in pc.FOLDS for c in s1], pool); t['S1'] = time.perf_counter() - t0
        s2 = {}
        for crit in CRIT:
            for f in pc.FOLDS:
                b, _ = choose([r for r in R1 if r['fold'] == f], crit)
                s2[(crit, f)] = [dict(lc=b['cfg']['lc'], npc=b['cfg']['npc'], wf=b['cfg']['wf'], ip=ip, mp=mp, pd=pd)
                                 for ip, mp, pd in itertools.product(IPS, MPS, PDS) if mp <= ip]
        t0 = time.perf_counter(); run([(f, c) for (crit, f), cs in s2.items() for c in cs], pool); t['S2'] = time.perf_counter() - t0
        s3 = {}
        for (crit, f), cs in s2.items():
            b2, _ = choose([cache[(f, ckey(c))] for c in cs], crit); s3[(crit, f)] = s3_configs(b2['cfg'])
        t0 = time.perf_counter(); run([(f, c) for (crit, f), cs in s3.items() for c in cs], pool); t['S3'] = time.perf_counter() - t0
    G0 = json.load(open(f'{rc.REPO}/docs/paper/evidence/review_pubscope/rule_sweep_grid.json'))
    repro = {}
    for f in pc.FOLDS:                                       # m-10: registered pseudo-HA reproduced in every fold
        d = abs(cache[(f, ckey(rc.REGISTERED))]['HA'] / 100 - G0['folds'][str(f)]['registered']['HA'])
        if d > 1e-12:
            raise RuntimeError(f'fold {f}: registered pseudo-HA differs from rule_sweep_grid.json by {d}')
        repro[str(f)] = d
    for f in pc.FOLDS:
        rows1 = [r for r in R1 if r['fold'] == f]
        fd = dict(registered={k: cache[(f, ckey(rc.REGISTERED))][k] for k in ('ausuc', 'wn', 'HA', 'base', 'new')})
        for crit in CRIT:
            b1, n1 = choose(rows1, crit)
            rows2 = [cache[(f, ckey(c))] for c in s2[(crit, f)]]; b2, n2 = choose(rows2, crit)
            rows3 = [cache[(f, ckey(c))] for c in s3[(crit, f)]]; b3, n3 = choose(rows2 + rows3, crit)
            allrows = [r for (ff, _), r in cache.items() if ff == f]
            fd[crit] = dict(s1_best=b1['cfg'], s2_best=b2['cfg'], chosen=b3['cfg'], chosen_W=b3['W'],
                            chosen_metrics={k: b3[k] for k in ('ausuc', 'wn', 'HA', 'base', 'new')},
                            n_tied=n3, s3_tried=s3[(crit, f)], s3_changed_choice=ckey(b3['cfg']) != ckey(b2['cfg']),
                            edges_remaining=edges_of(b3['cfg']), hard_edges=hard_edges_of(b3['cfg']),
                            chosen_is_registered=ckey(b3['cfg']) == ckey(rc.REGISTERED),
                            chosen_test_known_from_RULE_SWEEP=ckey(b3['cfg']) in rule_sweep_evaluated(f),
                            registered_rank_s1=rank_of(rows1, rc.REGISTERED, crit),
                            registered_rank_all=rank_of(allrows, rc.REGISTERED, crit),
                            errors=[(r['key'], r['error']) for r in allrows if r['error']])
        fd['n_errored_configs'] = len({k for c in CRIT for k, _ in fd[c]['errors']})
        print(f'fold {f}: {fd["n_errored_configs"]} errored configurations', flush=True)
        folds[str(f)] = fd
    out = dict(label=pc.LABEL + ' | P3-1 step 1: rule selection on the pseudo-incremental base split (base data only)',
               grid=dict(S1=dict(lc=LCS, npc=NPCS, w_factor=WFS), S2=dict(initial=IPS, min=MPS, decay=PDS, constraint='min <= initial'),
                         S3=dict(edges={p: {str(k): v for k, v in e.items()} for p, e in EDGE.items()})),
               criteria={k: f'max {v[0]}, ties -> max {v[1]}, then fewest/smallest differences from the registered config' for k, v in CRIT.items()},
               registered=rc.REGISTERED, keys_read=cache[(0, ckey(rc.REGISTERED))]['keys_read'],
               runtime_s=dict(**t, total=time.perf_counter() - t_all, workers=WORKERS, n_jobs=len(cache)),
               registered_pseudoHA_repro_abs_diff=repro, env=pc.env_meta(),
               folds=folds, results=[{k: v for k, v in r.items()} for r in cache.values()])
    pc.write_json(f'{pc.OUT}/select_rule.json', out)
    for f in pc.FOLDS:
        print(f, 'sep', folds[str(f)]['sep']['chosen'], '| wn', folds[str(f)]['wn']['chosen'])
    print('runtime', out['runtime_s'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
