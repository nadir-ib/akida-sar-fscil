"""ADDENDUM V7-P2, analysis P2-7, calibration half: the new-class offset b set on BASE DATA ONLY.

POST HOC (docs/paper/evidence/v7_posthoc_gap/ADDENDUM_V7_P2.md, frozen in FREEZE_P2.sha256 before this script existed).
Reads only the D-TUNE pseudo-incremental split (base-class rows Ftr/ytr/tr_az, band-validation rows Fva/yva, and the
continuous Ctr/Cva) through host_baselines_v7.KeyGuard, exactly as review_pubscope/scripts/rule_core.pseudo_split does;
never reads a test row. The rule runs in the akida SOFTWARE backend only (rule_core.build_sw asserts no device).

Learners and pseudo-split scores (30 pseudo-base + 5 pseudo-new of the 35 base types, K = 5 plain acquisition-distinct
shots from training rows, queries = Fva, 5 pseudo-repeats):
  rule      pseudo_frontier_diag.pseudo_scores(f, rule_core.REGISTERED) (registered configuration, software backend);
            its offset is applied to both the chip (arm F) and F_sw test scores.
  ncm       host_baselines_v7.NCM on the binary features (L2-normalised class means of pseudo-base training rows and
            pseudo-new shots, cosine scores).
  ncm_cont  the same on the continuous features (c_cont.npz Ctr/Cva).
Offset rule (fixed in the addendum): b maximises the mean over the 5 pseudo-repeats of HA(pseudo-base, pseudo-new) with
exact tie credit (v7_posthoc.brute); candidates = union over pseudo-repeats of the v7_posthoc.exact_frontier beta values;
ties -> smallest |b|, then smaller b.
Output: docs/paper/evidence/v7_posthoc_gap/calib.json
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_gap_calib.py
(the akida package is installed only in that venv)."""
import os, sys, json, time
from multiprocessing import Pool
import numpy as np
REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp')
sys.path.insert(0, f'{REPO}/docs/paper/evidence/review_pubscope/scripts')
import rule_core as rc
import pseudo_frontier_diag as pfd
import v7_posthoc as vp
import host_baselines_v7 as hb

OUT = f'{REPO}/docs/paper/evidence/v7_posthoc_gap/calib.json'
NBP = 30          # pseudo-base classes
LEARNERS = ('rule', 'ncm', 'ncm_cont')


def ncm_pseudo(f, cont):
    """NCM scores on the pseudo split (list over pseudo-repeats), built with host_baselines_v7's own Ctx/Sess/NCM."""
    d = rc.pseudo_split(f); NB, lab, ytr = d['NB'], d['lab'], d['ytr']
    if cont:
        Zc = hb.KeyGuard(f'{rc.vc.RUNS}/EOC_f{f}/feat/c_cont.npz', hb.TUNE_KEYS_CONT)
        Xtr, Xva = Zc['Ctr'].astype(np.float64), Zc['Cva'].astype(np.float64)
        assert len(Xtr) == len(d['Ftr']) and len(Xva) == len(d['Fva']) and Zc.read <= hb.TUNE_KEYS_CONT
    else:
        Xtr, Xva = d['Ftr'], d['Fva']
    ctx = hb.Ctx(Xtr[d['rb']], lab[ytr[d['rb']]], d['PB'], NB, {'val': Xva}, binary=not cont, seed=d['seed'])
    head = hb.NCM(ctx); out = []
    for p, sh in enumerate(d['shots']):
        new = {c: np.asarray(Xtr[v], np.float64) for c, v in sh.items()}
        sess = hb.Sess(d['PB'] + d['PN'], new, {c: ('pseudo', p, c) for c in d['PN']})
        S = head.scores(sess)['val']
        assert S.shape == (len(Xva), NB) and np.all(np.isfinite(S))
        out.append(S)
    return out


def choose_offset(Ss, y):
    """The addendum's rule. Returns chosen b, its mean pseudo-HA, per-rep (base, new, HA) and bookkeeping."""
    cands = np.unique(np.concatenate([vp.exact_frontier(S, y, NBP)[0] for S in Ss]))
    mean_ha = np.empty(len(cands))
    for i, b in enumerate(cands):
        h = []
        for S in Ss:
            bb, nn = vp.brute(S, y, b, NBP); h.append(float(vp.ha(bb, nn)))
        mean_ha[i] = np.mean(h)
    best = mean_ha.max(); tied = cands[mean_ha == best]
    b = float(sorted(tied, key=lambda v: (abs(v), v))[0])
    per = [vp.brute(S, y, b, NBP) for S in Ss]; per0 = [vp.brute(S, y, 0.0, NBP) for S in Ss]
    # direct check: brute at b = 0 equals the default tie-credit readout
    for S, (b0, n0) in zip(Ss, per0):
        db, dn = vp.default_point(S, y, NBP); assert abs(db - b0) < 1e-12 and abs(dn - n0) < 1e-12
    # max mean pseudo-HA on the interval containing b (also the max over candidates): flat region bounds
    return dict(b=b, mean_pseudo_HA=float(best), n_candidates=int(len(cands)), n_tied_at_max=int(len(tied)),
                tied_range=[float(tied.min()), float(tied.max())],
                pseudo_base=[float(x[0]) for x in per], pseudo_new=[float(x[1]) for x in per],
                pseudo_HA=[float(vp.ha(*x)) for x in per],
                pseudo_base_b0=[float(x[0]) for x in per0], pseudo_new_b0=[float(x[1]) for x in per0],
                pseudo_HA_b0=[float(vp.ha(*x)) for x in per0],
                mean_pseudo_HA_b0=float(np.mean([vp.ha(*x) for x in per0])))


def work(f):
    t0 = time.time()
    Sr, y = pfd.pseudo_scores(f, rc.REGISTERED)
    d = rc.pseudo_split(f)
    assert set(d['keys_read']) <= hb.TUNE_KEYS and np.array_equal(y, d['yq'])
    S = dict(rule=Sr, ncm=ncm_pseudo(f, False), ncm_cont=ncm_pseudo(f, True))
    res = {k: choose_offset(v, y) for k, v in S.items()}
    res['_meta'] = dict(pseudo_new_base_idx=d['pn'], n_queries=int(len(y)), n_pseudo_base_rows=int(len(d['rb'])),
                        keys_read=d['keys_read'], shots=[{str(c): v for c, v in s.items()} for s in d['shots']],
                        rule_score_dtype=str(Sr[0].dtype), runtime_s=time.time() - t0)
    return f, res


def main():
    t0 = time.time()
    with Pool(8) as p:
        R = dict(p.map(work, range(8)))
    G = json.load(open(f'{REPO}/docs/paper/evidence/review_pubscope/rule_sweep_grid.json'))
    checks = []
    for f in range(8):   # reproduction: registered rule pseudo-HA at b = 0 vs the saved rule sweep (fraction)
        reg = G['folds'][str(f)]['registered']
        reg = reg if isinstance(reg, dict) else eval(reg)
        got = R[f]['rule']['mean_pseudo_HA_b0'] / 100
        checks.append(dict(check=f'fold {f}: rule pseudo-HA at b=0 vs rule_sweep_grid registered HA', recomputed=got,
                           reference=reg['HA'], abs_diff=abs(got - reg['HA']),
                           result='MATCH' if abs(got - reg['HA']) < 1e-12 else 'MISMATCH'))
    out = dict(label='ADDENDUM V7-P2, P2-7 calibration: POST HOC; offset set on base data only (D-TUNE pseudo split)',
               rule=('b maximises mean over 5 pseudo-repeats of HA(pseudo-base, pseudo-new) [points, exact tie credit, '
                     'v7_posthoc.brute, nb = 30]; candidates = union of v7_posthoc.exact_frontier beta values over the '
                     'pseudo-repeats; ties -> smallest |b|, then smaller b'),
               learners=dict(rule='registered AkidaUnsupervised configuration in the akida software backend '
                                  '(pseudo_frontier_diag.pseudo_scores); b applied to chip F and F_sw test scores',
                             ncm='binary NCM (host_baselines_v7.NCM), cosine', ncm_cont='continuous NCM (c_cont.npz Ctr/Cva)'),
               folds={str(f): R[f] for f in range(8)}, checks=checks,
               n_mismatch=sum(c['result'] != 'MATCH' for c in checks), runtime_s=time.time() - t0)
    json.dump(out, open(OUT, 'w'), indent=1)
    for f in range(8):
        print(f, {k: (round(R[f][k]['b'], 5), round(R[f][k]['mean_pseudo_HA'], 3), round(R[f][k]['mean_pseudo_HA_b0'], 3))
                  for k in LEARNERS})
    print('checks mismatches:', out['n_mismatch'])


if __name__ == '__main__':
    main()
