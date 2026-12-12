"""POST HOC (review_pubscope): boundary extension of the rule sweep. Reason: on the brief's grid every fold chose
LC = 0.7 (grid maximum) and min_plasticity = 0.01 (grid minimum), so the optimum may lie outside the grid.
Stage 1x: LC in {0.85, 1.0} x NPC {1,5,10,20} x W-factor {0.5,1,1.5}, vendor plasticity.
Stage 2x: at each fold's best (LC, NPC, W) over stage 1 + 1x: initial_plasticity {1.0, 0.5, 0.25} x
min_plasticity {0.0, 0.001, 0.01, 0.1, 0.3} (only min <= initial) x decay {0.05, 0.1, 0.25, 0.5}.
Same split, criterion and tie rule as rule_sweep_tune.py. Base data only.
Output: rule_sweep_grid_ext.json"""
import os, sys, json, time, itertools
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rule_core as rc
import rule_sweep_tune as rt

OUT = f'{rc.REPO}/docs/paper/evidence/review_pubscope/rule_sweep_grid_ext.json'
LCX = [0.85, 1.0]
IPX = [1.0, 0.5, 0.25]
MPX = [0.0, 0.001, 0.01, 0.1, 0.3]
PDX = [0.05, 0.1, 0.25, 0.5]


def main():
    t_all = time.perf_counter()
    G = json.load(open(f'{rc.REPO}/docs/paper/evidence/review_pubscope/rule_sweep_grid.json'))
    R0 = G['results']
    s1x = [dict(lc=lc, npc=n, wf=w, ip=1.0, mp=0.1, pd=0.25) for lc, n, w in itertools.product(LCX, rt.NPCS, rt.WFS)]
    jobs = sorted([(f, c) for f in rt.FOLDS for c in s1x], key=lambda fc: -fc[1]['npc'] * fc[1]['wf'])
    with Pool(rt.WORKERS) as pool:
        t0 = time.perf_counter(); R1x = rt.run(jobs, pool); t1 = time.perf_counter() - t0
        best = {}
        for f in rt.FOLDS:
            s1rows = [r for r in R0 if r['fold'] == f and r['stage'] == 1] + [r for r in R1x if r['fold'] == f]
            best[f] = rt.choose(s1rows)
        s2x = {f: [dict(lc=best[f][0]['cfg']['lc'], npc=best[f][0]['cfg']['npc'], wf=best[f][0]['cfg']['wf'], ip=ip, mp=mp, pd=pd)
                   for ip, mp, pd in itertools.product(IPX, MPX, PDX) if mp <= ip] for f in rt.FOLDS}
        have = {(r['fold'], r['key']) for r in R0 + R1x}
        jobs2 = [(f, c) for f in rt.FOLDS for c in s2x[f] if (f, rt.ckey(c)) not in have]
        t0 = time.perf_counter(); R2x = rt.run(jobs2, pool); t2 = time.perf_counter() - t0
    for r in R1x: r['stage'] = '1x'
    for r in R2x: r['stage'] = '2x'
    allr = R0 + R1x + R2x
    folds = {}
    for f in rt.FOLDS:
        rows = [r for r in allr if r['fold'] == f]
        keys2 = {rt.ckey(c) for c in s2x[f]}
        b, nt = rt.choose([r for r in rows if r['key'] in keys2])
        bo, _ = rt.choose(rows)                     # best over everything evaluated (all stages), for reference
        folds[str(f)] = dict(stage1x_best=best[f][0]['cfg'], stage1x_best_HA=best[f][0]['HA'],
                             chosen=b['cfg'], chosen_HA=b['HA'], chosen_base=b['base'], chosen_new=b['new'], chosen_W=b['W'],
                             n_tied=nt, best_any_stage=bo['cfg'], best_any_stage_HA=bo['HA'],
                             registered_rank_all=rt.rank_of(rows, rc.REGISTERED),
                             errors=[(r['key'], r['error']) for r in rows if r['error']],
                             chosen_on_edge=dict(lc=b['cfg']['lc'] == max(LCX), ip=b['cfg']['ip'] in (min(IPX),),
                                                 mp=b['cfg']['mp'] == min(MPX), pd=b['cfg']['pd'] in (min(PDX), max(PDX))))
    out = dict(label='POST HOC (review_pubscope): boundary extension of the rule sweep (base data only)',
               reason='brief grid: every fold chose LC 0.7 (max) and min_plasticity 0.01 (min)',
               grid=dict(stage1x=dict(lc=LCX, npc=rt.NPCS, w_factor=rt.WFS),
                         stage2x=dict(initial_plasticity=IPX, min_plasticity=MPX, plasticity_decay=PDX, constraint='min <= initial')),
               runtime_s=dict(stage1x=t1, stage2x=t2, total=time.perf_counter() - t_all, n_jobs_1x=len(jobs), n_jobs_2x=len(jobs2)),
               folds=folds, results=R1x + R2x)
    json.dump(out, open(OUT, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    for f in rt.FOLDS:
        v = folds[str(f)]
        print(f, v['chosen'], round(v['chosen_HA'], 4), 'base', round(v['chosen_base'], 3), 'new', round(v['chosen_new'], 3),
              'rank', v['registered_rank_all']['rank'], '/', v['registered_rank_all']['n_configs'], 'edge', v['chosen_on_edge'], 'err', len(v['errors']))
    print('runtime', out['runtime_s'])


if __name__ == '__main__':
    main()
