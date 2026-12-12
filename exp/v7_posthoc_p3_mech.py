"""ADDENDUM V7-P3, P3-2(a, b): mechanism of the rule's loss, from saved weights and a per-sample replay in the akida
software backend. Test-free: reads Ftr, ytr, Fnp, Fnp_aug, ynp, pool_az (training side) and the saved weights
runs_v7/EOC_f*/arms/{F_sw,F}_weights.npz; no test image and no test score.

(b) Black-box probe. arm F_sw (registered configuration, K = 5 'step', acq, aug) is replayed with the new session presented
one item per fit() call; after every call the weights, threshold_learning, threshold and thswap are read back and every
changed unit is logged (v7_posthoc_p3_common.fit_logged). The replay must end bit-identical to the saved F_sw weights and
threshold_learning of the same repeat (session 1), and the base session to session 0, or the script aborts. For rep 0 of
every fold the base session is also replayed one sample per call (base probe).
(a) Per new-class unit (5 classes x 10 units, every fold and repeat): overlap of its W connections with the shot-based
top-W bits (the binary prototype of the class's 5 shots + 20 copies, host_baselines_v7.BinProto rule), the same overlap
for its seeded initial connections (chance reference), trained (threshold_learning > 0), threshold_learning, the number
of items it won (events in which its weights or its threshold_learning changed; an event that changes only threshold or
thswap is not counted) and the number of distinct shots among them. Aborts unless shots and initial weights also equal
F.json (the chip overlap relies on them). The same overlap and trained
flag for the chip arm F (same shots and initial weights; checked from F.json).
Output: docs/paper/evidence/v7_posthoc_p3/mech/f{fold}.npz + f{fold}.json  (--dry: fold 0, rep 0, dry/mech/)
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_p3_mech.py [--dry]"""
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_posthoc_p3_common as pc

rc, vc, vf = pc.rc, pc.vc, pc.vf
EV_FIELDS = ('t', 'label', 'unit', 'unit_class', 'k', 'shot', 'n_add', 'n_rem', 'add_in_x', 'rem_out_x', 'n_x', 'avail',
             'ones_before', 'ones_after', 'P_before', 'P_after', 'P_max_label', 'P_max_all', 'is_label_argmax',
             'rank_in_label', 'n_eligible_label', 'is_eligible_argmax', 'is_margin_argmax', 'TL_before', 'TL_after', 'TH_before', 'TH_after', 'SW_before', 'SW_after')


def topw(m, W):
    B = np.zeros(len(m), np.uint8)
    if m.any():
        B[np.argsort(-m, kind='stable')[:W]] = 1
    return B


def ev_arrays(ev, rep):
    a = {k: np.array([e[k] if e[k] is not None else -1 for e in ev], np.int64) for k in EV_FIELDS}
    a['rep'] = np.full(len(ev), rep, np.int64)
    return a


def fold_job(args):
    f, reps, out_dir = args; t0 = time.perf_counter()
    pc.limit_threads(3)                                          # 8 folds x 3 BLAS threads
    Z = pc.load_fold(f, dry=True)                                 # training side only, always
    zsw = np.load(f'{pc.RUNS}/EOC_f{f}/arms/F_sw_weights.npz'); zch = np.load(f'{pc.RUNS}/EOC_f{f}/arms/F_weights.npz')
    Fjs = {(r['rep'], r['K'], r['mode']): r for r in json.load(open(f'{pc.RUNS}/EOC_f{f}/arms/F.json'))['runs']}
    SWjs = {(r['rep'], r['K'], r['mode']): r for r in json.load(open(f'{pc.RUNS}/EOC_f{f}/arms/F_sw.json'))['runs']}
    units, evs, checks, base_ev = [], [], [], None
    for rep in reps:
        r = pc.rule_run(f, rc.REGISTERED, rep, Z, per_sample=True, log_base=(rep == 0), score=False)
        DIM, U, NPC, W = r['Wt'].shape[0], r['U'], r['NPC'], r['W']
        k1, k0 = vf.weight_key(rep, pc.K, pc.MODE, 1), vf.weight_key(rep, pc.K, pc.MODE, 0)
        sw1 = vc.unpack_weights(zsw[k1], (DIM, U)); sw0 = vc.unpack_weights(zsw[k0], (DIM, U))
        ok = dict(rep=rep, final_weights=bool(np.array_equal(r['Wt'], sw1)), final_TL=bool(np.array_equal(r['TL'], zsw[k1 + '_TL'])),
                  base_weights=bool(np.array_equal(r['W_base'], sw0)), base_TL=bool(np.array_equal(r['TL_base'], zsw[k0 + '_TL'])),
                  shots_equal_F_sw_json=r['shots'] == SWjs[(rep, pc.K, pc.MODE)]['shots'],
                  shots_equal_F_json=r['shots'] == Fjs[(rep, pc.K, pc.MODE)]['shots'],
                  init_sha_equal_F_json=vc.sha_array(r['w0'].reshape(1, 1, DIM, U)) == Fjs[(rep, pc.K, pc.MODE)]['init_sha'],
                  ones_conserved_all_events=all(e['ones_before'] == e['ones_after'] for e in r['events']),
                  one_unit_per_item=bool(np.all(np.bincount([e['t'] for e in r['events']], minlength=len(r['items'])) <= 1)))
        if not all(ok[k] for k in ('final_weights', 'final_TL', 'base_weights', 'base_TL', 'shots_equal_F_sw_json',
                                    'shots_equal_F_json', 'init_sha_equal_F_json')):           # m-7: chip overlap relies on the last two
            raise RuntimeError(f'fold {f} rep {rep}: per-sample replay does not reproduce the saved F_sw state: {ok}')
        checks.append(ok)
        ch1 = vc.unpack_weights(zch[k1], (DIM, U)); chTL = zch[k1 + '_TL']
        ev = r['events']; evs.append(ev_arrays(ev, rep))
        if rep == 0:
            base_ev = ev_arrays(r['base_events'], rep)
        for c in range(pc.NB, pc.NC):
            P = topw(r['samples'][str(c)].mean(0) if str(c) in r['samples'] else r['samples'][c].mean(0), W)
            for j in range(NPC):
                u = c * NPC + j
                won = [e for e in ev if e['unit'] == u and (e['n_add'] or e['TL_after'] != e['TL_before'])]
                units.append(dict(rep=rep, cls=c, j=j, ov_final_sw=int((r['Wt'][:, u] & P).sum()), ov_init=int((r['w0'][:, u] & P).sum()),
                                  trained_sw=int(r['TL'][u] > 0), TL_sw=int(r['TL'][u]), won=len(won),
                                  n_shots_won=len({e['shot'] for e in won}),
                                  ov_final_chip=int((ch1[:, u] & P).sum()), trained_chip=int(chTL[u] > 0), TL_chip=int(chTL[u]), W=W))
    ua = {k: np.array([u[k] for u in units], np.int64) for k in units[0]}
    ea = {k: np.concatenate([e[k] for e in evs]) for k in evs[0]}
    os.makedirs(out_dir, exist_ok=True)
    vc.atomic_npz(f'{out_dir}/f{f}.npz', **{f'u_{k}': v for k, v in ua.items()}, **{f'e_{k}': v for k, v in ea.items()},
                  **{f'b_{k}': v for k, v in base_ev.items()})
    pc.write_json(f'{out_dir}/f{f}.json', dict(label=pc.LABEL + ' | P3-2(a,b) mechanism (test-free)', fold=f, reps=list(reps),
                                               checks=checks, n_units=len(units), n_events=int(len(ea['t'])),
                                               n_items_new_per_rep=int(len(r['items'])), n_items_base_rep0=int(len(Z['Ftr'])),
                                               n_base_events_rep0=int(len(base_ev['t'])), env=pc.env_meta(), wall_s=time.perf_counter() - t0))
    return f, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); A = ap.parse_args(argv)
    t0 = time.perf_counter()
    if A.dry:
        f, w = fold_job((0, [0], f'{pc.DRY_OUT}/mech'))
        print('dry ok fold 0 rep 0', round(w, 1), 's'); return 0
    with Pool(8) as p:
        for f, w in p.imap_unordered(fold_job, [(f, list(range(pc.R)), f'{pc.OUT}/mech') for f in pc.FOLDS]):
            print(f'fold {f} done ({w:.0f} s)', flush=True)
    print('total', round(time.perf_counter() - t0), 's')
    return 0


if __name__ == '__main__':
    sys.exit(main())
