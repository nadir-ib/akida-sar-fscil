"""POST HOC (review_pubscope): tune the AkidaUnsupervised rule on the host heads' pseudo-incremental base split.
Base data only (Ftr, ytr, tr_az, Fva, yva through host_baselines_v7.KeyGuard). Software backend only.
Stage 1: LC x NPC x W-factor at vendor plasticity. Stage 2: plasticity grid at each fold's stage-1 best.
Selection per fold: max mean pseudo-HA; exact ties -> the configuration closest to the registered one.
Output: docs/paper/evidence/review_pubscope/rule_sweep_grid.json
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python rule_sweep_tune.py"""
import os, sys, json, time, itertools, math
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rule_core as rc

OUT = f'{rc.REPO}/docs/paper/evidence/review_pubscope/rule_sweep_grid.json'
FOLDS = list(range(8))
LCS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.7]
NPCS = [1, 5, 10, 20]
WFS = [0.5, 1.0, 1.5]
IPS = [1.0, 0.5]
MPS = [0.01, 0.1, 0.3]
PDS = [0.1, 0.25, 0.5]
KEYS = ('lc', 'npc', 'wf', 'ip', 'mp', 'pd')
WORKERS = 16


def ckey(c):
    return 'lc{lc}_npc{npc}_wf{wf}_ip{ip}_mp{mp}_pd{pd}'.format(**c)


def dist_to_registered(c):
    """Tie-break distance: (number of parameters that differ from the registered configuration, then the summed
    relative difference)."""
    R = rc.REGISTERED
    nd = sum(c[k] != R[k] for k in KEYS)
    rel = sum(abs(c[k] - R[k]) / abs(R[k]) for k in KEYS)
    return (nd, rel)


def job(args):
    f, c = args
    t0 = time.perf_counter()
    try:
        r = rc.pseudo_eval(f, c)
        r['error'] = None
    except Exception as e:                     # recorded, never silently dropped
        r = dict(HA=float('nan'), base=float('nan'), new=float('nan'), error=repr(e))
    r['wall_s'] = time.perf_counter() - t0
    return f, c, r


def choose(rows):
    ok = [r for r in rows if r['error'] is None and np.isfinite(r['HA'])]
    best = max(r['HA'] for r in ok)
    tied = [r for r in ok if r['HA'] == best]
    return min(tied, key=lambda r: dist_to_registered(r['cfg'])), len(tied)


def rank_of(rows, cfg):
    k = ckey(cfg); ok = sorted([r for r in rows if r['error'] is None], key=lambda r: -r['HA'])
    v = next(r['HA'] for r in ok if ckey(r['cfg']) == k)
    return dict(rank=1 + sum(r['HA'] > v for r in ok), n_tied_incl=sum(r['HA'] == v for r in ok), n_configs=len(ok),
                registered_HA=v, best_HA=ok[0]['HA'])


def run(jobs, pool):
    out = []
    for f, c, r in pool.imap_unordered(job, jobs, chunksize=1):
        out.append(dict(fold=f, cfg=c, key=ckey(c), **{k: v for k, v in r.items() if k not in ('stored',)},
                        stored=r.get('stored')))
    return out


def main():
    t_all = time.perf_counter()
    s1 = [dict(lc=lc, npc=n, wf=w, ip=1.0, mp=0.1, pd=0.25) for lc, n, w in itertools.product(LCS, NPCS, WFS)]
    assert any(ckey(c) == ckey(rc.REGISTERED) for c in s1)
    # big jobs first for load balance
    jobs = sorted([(f, c) for f in FOLDS for c in s1], key=lambda fc: -fc[1]['npc'] * fc[1]['wf'])
    with Pool(WORKERS) as pool:
        t0 = time.perf_counter(); R1 = run(jobs, pool); t1 = time.perf_counter() - t0
        best1 = {}
        for f in FOLDS:
            b, nt = choose([r for r in R1 if r['fold'] == f]); best1[f] = (b, nt)
        s2 = {f: [dict(lc=best1[f][0]['cfg']['lc'], npc=best1[f][0]['cfg']['npc'], wf=best1[f][0]['cfg']['wf'],
                       ip=ip, mp=mp, pd=pd) for ip, mp, pd in itertools.product(IPS, MPS, PDS)] for f in FOLDS}
        done1 = {(r['fold'], r['key']) for r in R1}
        jobs2 = [(f, c) for f in FOLDS for c in s2[f] if (f, ckey(c)) not in done1]
        t0 = time.perf_counter(); R2 = run(jobs2, pool); t2 = time.perf_counter() - t0
    for r in R1: r['stage'] = 1
    for r in R2: r['stage'] = 2
    folds = {}
    for f in FOLDS:
        rows1 = [r for r in R1 if r['fold'] == f]; rows = rows1 + [r for r in R2 if r['fold'] == f]
        # stage-2 choice is over the stage-2 set (incl. the stage-1 best, which is its default-plasticity member)
        st2 = [r for r in rows if r['key'] in {ckey(c) for c in s2[f]}]
        b2, nt2 = choose(st2)
        folds[f] = dict(stage1_best=best1[f][0]['cfg'], stage1_best_HA=best1[f][0]['HA'], stage1_n_tied=best1[f][1],
                        chosen=b2['cfg'], chosen_HA=b2['HA'], chosen_base=b2['base'], chosen_new=b2['new'],
                        chosen_W=b2['W'], stage2_n_tied=nt2,
                        registered_rank_stage1=rank_of(rows1, rc.REGISTERED),
                        registered_rank_all=rank_of(rows, rc.REGISTERED),
                        registered=dict(HA=next(r['HA'] for r in rows1 if r['key'] == ckey(rc.REGISTERED)),
                                        base=next(r['base'] for r in rows1 if r['key'] == ckey(rc.REGISTERED)),
                                        new=next(r['new'] for r in rows1 if r['key'] == ckey(rc.REGISTERED))),
                        errors=[r['key'] for r in rows if r['error']])
    d = rc.pseudo_split(0)
    out = dict(label='POST HOC (review_pubscope): rule tuning on the host D-TUNE pseudo-incremental base split; software backend',
               grid=dict(stage1=dict(lc=LCS, npc=NPCS, w_factor=WFS, plasticity='vendor default (1.0, 0.1, 0.25)'),
                         stage2=dict(initial_plasticity=IPS, min_plasticity=MPS, plasticity_decay=PDS,
                                     at='each fold\'s stage-1 best (lc, npc, wf)')),
               selection='max mean pseudo-HA over 5 pseudo-repeats (exact tie credit); exact ties -> fewest parameters '
                         'differing from the registered config, then smallest summed relative difference',
               registered=rc.REGISTERED, keys_read_fold0=d['keys_read'],
               runtime_s=dict(stage1=t1, stage2=t2, total=time.perf_counter() - t_all, workers=WORKERS,
                              n_jobs_stage1=len(jobs), n_jobs_stage2=len(jobs2)),
               folds={str(f): v for f, v in folds.items()},
               results=R1 + R2)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + '.tmp'
    json.dump(out, open(tmp, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(tmp, OUT)
    for f in FOLDS:
        v = folds[f]
        print(f, v['chosen'], round(v['chosen_HA'], 4), 'reg', round(v['registered']['HA'], 4),
              'rank', v['registered_rank_all']['rank'], '/', v['registered_rank_all']['n_configs'])
    print('runtime', out['runtime_s'])


if __name__ == '__main__':
    main()
