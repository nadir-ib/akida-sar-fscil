"""ADDENDUM V7-P3: end-to-end check of exp/v7_posthoc_p3_analyze.py on SYNTHETIC inputs (no real readout exists yet).

Builds a fake output tree under docs/paper/evidence/v7_posthoc_p3/dry/synth/ with random per-repeat readouts for every task
of v7_posthoc_p3_test.task_list(), random selection files, random mechanism tables and a random proto.json; replaces the
two functions that would read saved V7 test matrices (common.saved_scores, common.feat_path) by synthetic stand-ins;
then runs the analysis and writes dry/synth/p3.json. Numbers in that file are meaningless by construction.
Run: /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_p3_synthcheck.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_posthoc_p3_common as pc
import v7_posthoc_p3_test as pt
import v7_posthoc_p3_mech as pm

SY = f'{pc.DRY_OUT}/synth'
g = np.random.default_rng(0)
MK = ('base0', 'new0', 'ha0', 'maxHA', 'ausuc', 'wn', 'n2b', 'new_common', 'new_at30', 'new_at36')


def rec(rep):
    return dict(rep=rep, **{k: float(g.normal(20, 3)) for k in MK})


def main():
    pc.OUT = SY
    os.makedirs(SY, exist_ok=True)
    cfg = dict(pc.rc.REGISTERED)
    pc.write_json(f'{SY}/select_rule.json', dict(folds={str(f): dict(registered=dict(ausuc=26.0), **{c: dict(
        chosen=cfg, chosen_metrics=dict(ausuc=26.0), edges_remaining={}, registered_rank_all=dict(rank=1), s3_changed_choice=False, chosen_is_registered=(f < 2))
        for c in ('sep', 'wn')}) for f in pc.FOLDS}))
    heads = {h: dict(p31_au_choice=1.0, v7_chosen=1.0, p34b_ha_choice=2.0, p34b_au_choice=1.0, p34b_ha_choice_on_edge=False,
                     p34b_au_choice_on_edge=True) for h in ('teen', 'slda', 'fecam', 'ridge', 'logreg', 'fecam_cont')}
    pc.write_json(f'{SY}/select_host.json', dict(folds={str(f): dict(heads=heads) for f in pc.FOLDS}))
    pc.write_json(f'{SY}/proto.json', dict(note='synthetic'))
    sel = {p: pc.vc.sha256_file(f'{SY}/{p}') for p in ('select_rule.json', 'select_host.json')}
    for t in pt.task_list():
        for f in pc.FOLDS:
            if t.startswith('ap_'):
                reps = [dict(rep=r, target=30.0, **{n: rec(r) for n in ('ncm_cont', 'ncm', 'binproto', 'F_sw')}) for r in range(pc.R)]
                extra = dict(ceil=0.5, W=445, bit_agreement={'Ftr': 0.96})
            else:
                reps = [rec(r) for r in range(pc.R)]; extra = dict(source='recomputed', W=445)
            pc.write_json(f'{SY}/runs/{t}/f{f}.json', dict(task=t, fold=f, chain_target=[30.0] * pc.R, extra=extra, reps=reps, selection_sha256=sel))
    os.makedirs(f'{SY}/mech', exist_ok=True)
    for f in pc.FOLDS:
        n = pc.R * pc.NN * 10
        u = dict(rep=np.repeat(np.arange(pc.R), pc.NN * 10), cls=np.tile(np.repeat(np.arange(pc.NB, pc.NC), 10), pc.R),
                 j=np.tile(np.arange(10), pc.R * pc.NN), ov_final_sw=g.integers(80, 400, n), ov_init=g.integers(80, 110, n),
                 trained_sw=g.integers(0, 2, n), TL_sw=g.integers(0, 300, n), won=g.integers(0, 6, n), n_shots_won=g.integers(0, 5, n),
                 ov_final_chip=g.integers(80, 400, n), trained_chip=g.integers(0, 2, n), TL_chip=g.integers(0, 300, n), W=np.full(n, 445))
        m = 500
        e = {k: g.integers(0, 400, m) for k in pm.EV_FIELDS}; e['k'] = g.integers(1, 6, m); e['rep'] = g.integers(0, pc.R, m)
        np.savez(f'{SY}/mech/f{f}.npz', **{f'u_{k}': v for k, v in u.items()}, **{f'e_{k}': v for k, v in e.items()},
                 **{f'b_{k}': v for k, v in e.items()})
        pc.write_json(f'{SY}/mech/f{f}.json', dict(checks=[dict(final_weights=True, final_TL=True, base_weights=True)], n_items_new_per_rep=125, n_items_base_rep0=5600))
    y = np.repeat(np.arange(pc.NC), 10); np.savez(f'{SY}/y.npz', yte=y)
    pc.feat_path = lambda f: f'{SY}/y.npz'
    pc.saved_scores = lambda f, kind, name, rep: g.integers(0, 50, (len(y), pc.NC)).astype(np.float32)
    import v7_posthoc_p3_analyze as pa
    pa.main(synthetic=True)
    d = json.load(open(f'{SY}/p3.json'))
    print('synthetic analysis ok; sections:', [k for k in d if k.startswith('P3')],
          '| P3-1 wording:', d['P3_1']['primary']['wording'])


if __name__ == '__main__':
    main()
