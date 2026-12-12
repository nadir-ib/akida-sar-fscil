"""POST HOC (review_pubscope): test evaluation of the per-fold rule configuration chosen on the pseudo split
("F_sw_tuned"), exactly as arm F_sw at K = 5 'step' (acquisition shots, augmented presentation, R = 30, same streams).
Also re-runs the REGISTERED configuration for every fold and repeat and compares it with runs_v7/EOC_f*/arms/F_sw_scores.npz
(K5 acq keys) as the reproduction check. Software backend only. Reads the chosen configs from rule_sweep_grid.json.
Output: scores/{TAG}_f{f}.npz (keys r{rep}_K5_acq, float16), test_runs_{TAG}.json
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python rule_sweep_test.py"""
import os, sys, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rule_core as rc

D = f'{rc.REPO}/docs/paper/evidence/review_pubscope'
R = 30
WORKERS = 16


def job(args):
    f, rep, which, cfg = args
    t0 = time.perf_counter()
    S, info = rc.test_rep(f, cfg, rep)
    out = dict(fold=f, rep=rep, which=which, wall_s=time.perf_counter() - t0, **{k: v for k, v in info.items() if k != 'shots'},
               shots_sha=rc.vc.sha_array(np.array(sum(info['shots'].values(), []))))
    if which == 'registered':
        ref = np.load(f'{rc.vc.RUNS}/EOC_f{f}/arms/F_sw_scores.npz')[f'r{rep}_K5_acq']
        out['equal_saved'] = bool(np.array_equal(S, ref))
        out['max_abs_diff_saved'] = float(np.abs(S.astype(np.float32) - ref.astype(np.float32)).max())
        S = None
    return out, S


def main():
    # argv: TAG GRID_JSON [--no-registered]; TAG 'F_sw_tuned' (brief grid) or 'F_sw_tuned_ext' (boundary extension)
    tag, grid = sys.argv[1], sys.argv[2]; do_reg = '--no-registered' not in sys.argv
    G = json.load(open(f'{D}/{grid}'))
    chosen = {int(f): v['chosen'] for f, v in G['folds'].items()}
    jobs = [(f, rep, 'tuned', chosen[f]) for f in range(8) for rep in range(R)]
    if do_reg:
        jobs += [(f, rep, 'registered', rc.REGISTERED) for f in range(8) for rep in range(R)]
    jobs.sort(key=lambda j: -j[3]['npc'] * j[3]['wf'])
    t0 = time.perf_counter(); rows = []; S = {f: {} for f in range(8)}
    with Pool(WORKERS) as pool:
        for out, s in pool.imap_unordered(job, jobs, chunksize=1):
            rows.append(out)
            if s is not None:
                S[out['fold']][f'r{out["rep"]}_K5_acq'] = s
    os.makedirs(f'{D}/scores', exist_ok=True)
    for f in range(8):
        assert len(S[f]) == R
        np.savez_compressed(f'{D}/scores/{tag}_f{f}.npz', **S[f])
    reg = [r for r in rows if r['which'] == 'registered']
    summary = dict(label='POST HOC (review_pubscope): F_sw_tuned test run + registered reproduction',
                   chosen={str(f): c for f, c in chosen.items()}, R=R, wall_s=time.perf_counter() - t0, workers=WORKERS,
                   tag=tag, grid=grid,
                   reproduction=dict(n=len(reg), n_equal=sum(r['equal_saved'] for r in reg),
                                     max_abs_diff=max(r['max_abs_diff_saved'] for r in reg)) if reg else None,
                   rows=sorted(rows, key=lambda r: (r['which'], r['fold'], r['rep'])))
    json.dump(summary, open(f'{D}/test_runs_{tag}.json', 'w'), indent=1)
    print('reproduction', summary['reproduction'], 'wall', round(summary['wall_s'], 1))


if __name__ == '__main__':
    main()
