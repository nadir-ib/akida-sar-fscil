"""Reviewer item S2b (POST HOC, host only, exploratory): addendum V7-J host comparison F_sw vs binary NCM(aug) with the
new-class pool restricted to kept pool files whose (type, azimuth) does not occur in JOINT train of that type.

Nothing is extracted: the restricted slice is a row subset (Fnp, ynp, pool_az, Fnp_aug) of the saved chip-extracted
addendum slice runs_v7_addendum/joint/EOC_f{f}/feat/f_clite.npz; every other key (Ftr, Fte, ...) and the meta (seed,
W_vendor, n_base, ...) are copied unchanged. The arms are the addendum's own code, imported and called unchanged:
exp/fscil_chip_v7.main(--arm F_sw: software backend, NPC 10, W = slice W_vendor, learning_competition 0.1, plasticity
defaults, aug, acq shots) and exp/addendum_joint/ncm_aug.main. K = 5, R = 10, 5s step case. The shot rule is vc.shots
acq (seeded by fold seed/rep/K) applied to the restricted pool. Statistics: exp/addendum_joint/analyze.per_rep and
exp/v7_aggregate (tie credit, bias curve, new_at_base, corrected_ci = t, 7 df, SE*sqrt(1/8+1/7)).

Phases: feas | build | run --folds ... | analyze
Outputs: docs/paper/evidence/review_google/C_joint_s2b*.json, bulky work files in review_google/s2b_work/.
"""
import os, sys, json, math, time, argparse
import numpy as np

REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp'); sys.path.insert(0, f'{REPO}/exp/addendum_joint')
import v7_common as vc
import v7_data as vd

C = vc.C; NB, NN = C['N_BASE'], C['N_NEW']
SRC = f'{REPO}/runs_v7_addendum/joint'
EV = f'{REPO}/docs/paper/evidence/review_google'
WORK = f'{EV}/s2b_work'
LABEL = 'POST HOC reviewer analysis S2b; host only; oracle features, not FSCIL, exploratory'
R = 10; K = 5


def restricted_rows(f, strict_val=False):
    """Row indices into the saved addendum slice pool whose (type, az) has no JOINT-train (or train+val) file."""
    mj = vd.load_manifest(f'{vc.RUNS}/manifests/JOINT.json'); mf = vd.load_manifest(f'{vc.RUNS}/manifests/EOC_f{f}.json')
    prow = vd.role_paths(mf, vc.DATA_ROOT, 'pool')
    kept = []
    for p, lab, n in prow:
        c = p.split('/')[-2]; e = mj['classes'][c]
        if n in set(e['train']) | set(e['val']):
            continue
        az = vc.parse_name(n)[3]
        ref = e['train'] + (e['val'] if strict_val else [])
        kept.append((c, n, lab, az, any(vc.parse_name(m)[3] == az for m in ref)))
    Z = np.load(f'{SRC}/EOC_f{f}/feat/f_clite.npz')
    assert Z['ynp'].tolist() == [k[2] for k in kept] and Z['pool_az'].tolist() == [k[3] for k in kept], f
    keep = np.array([i for i, k in enumerate(kept) if not k[4]])
    return keep, kept, mf['new_types']


def feas():
    out = {}
    for strict in (False, True):
        rows, fails = [], []
        for f in range(8):
            keep, kept, new = restricted_rows(f, strict)
            seed = vc.fold_seed(f)
            ynp = np.array([kept[i][2] for i in keep]); paz = np.array([kept[i][3] for i in keep])
            for c in range(NN):
                azs = sorted(set(paz[ynp == c].tolist()))
                rows.append(dict(fold=f, type=new[c], n_files=int((ynp == c).sum()), n_distinct_az=len(azs),
                                 greedy_floor=int(math.ceil(len(azs) / 3)), feasible_guaranteed=bool(math.ceil(len(azs) / 3) >= K)))
            for rep in range(30):
                try:
                    sh = vc.shots(ynp, paz, seed, rep, K, 'acq')
                    for c, v in sh.items():
                        a = [int(paz[i]) for i in v]
                        assert len(set(a)) == K and all(vc.circ(x, y) >= 10 for x in a for y in a if x != y)
                except RuntimeError as e:
                    fails.append(dict(fold=f, rep=rep, err=str(e)))
        out['train_plus_val' if strict else 'train_only'] = dict(
            n_restricted=int(sum(r['n_files'] for r in rows)), per_type=rows,
            n_types_guaranteed=int(sum(r['feasible_guaranteed'] for r in rows)),
            min_distinct_az=min(r['n_distinct_az'] for r in rows), min_files=min(r['n_files'] for r in rows),
            sampler_failures_reps0_29=fails)
    json.dump(dict(label=LABEL, K=K, rule='vc.shots acq: K distinct azimuths pairwise >= 10 deg (greedy over seeded permutation)',
                   **out), open(f'{EV}/C_joint_s2b_feasibility.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, v['n_restricted'], 'guaranteed', v['n_types_guaranteed'], '/40 min az', v['min_distinct_az'],
              'min files', v['min_files'], 'failures', len(v['sampler_failures_reps0_29']))


def build():
    for f in range(8):
        keep, kept, new = restricted_rows(f)
        src = f'{SRC}/EOC_f{f}/feat/f_clite.npz'
        Z = dict(np.load(src)); meta = json.load(open(src[:-4] + '.json'))
        for k in ('Fnp', 'ynp', 'pool_az', 'Fnp_aug'):
            Z[k] = np.ascontiguousarray(Z[k][keep])
        meta = dict(meta); meta['sha'] = {k: vc.sha_array(v) for k, v in Z.items()}
        meta['label'] = LABEL; meta['posthoc_restriction'] = dict(
            source=os.path.relpath(src, REPO), source_sha256=vc.sha256_file(src),
            rule='keep pool rows whose (type, azimuth) has no JOINT-train file of that type', n_rows=int(len(keep)),
            per_class={new[c]: int((Z['ynp'] == c).sum()) for c in range(NN)}, rows_sha=vc.sha_array(keep))
        d = f'{WORK}/EOC_f{f}/feat'; os.makedirs(d, exist_ok=True)
        np.savez_compressed(f'{d}/f_clite.npz', **Z); json.dump(meta, open(f'{d}/f_clite.json', 'w'), indent=1)
        print(f, len(keep), meta['posthoc_restriction']['per_class'])


def rep_ids(Z, meta):
    """The first R repeat indices for which the frozen acq rule succeeds on the restricted pool (0..9 where it never
    fails). POST HOC deviation: the frozen rule has no fallback; here a failing repeat index is skipped."""
    out, r = [], 0
    while len(out) < R:
        try:
            vc.shots(Z['ynp'], Z['pool_az'], meta['seed'], r, K, 'acq'); out.append(r)
        except RuntimeError:
            pass
        r += 1
        assert r < 1000
    return out


def run(folds):
    """Same computations as fscil_chip_v7.main(--arm F_sw --cases 5s) and ncm_aug.main, through their imported
    run_rep functions, over rep_ids() instead of range(R)."""
    import fscil_chip_v7 as fc
    import ncm_aug
    hb = ncm_aug.hb
    hb.limit_threads(8)
    tm = {}
    for f in folds:
        F = f'{WORK}/EOC_f{f}/feat/f_clite.npz'
        Z = dict(np.load(F)); meta = json.load(open(F[:-4] + '.json'))
        reps = rep_ids(Z, meta); cfg = fc.ARMS['F_sw']; cases = fc.parse_cases('5s')
        chk = vc.chip_check_idx(meta['seed'], len(Z['Fte']))
        t0 = time.time(); S_sw, rows_sw = {}, []
        for r in reps:
            rows, _, scores, _ = fc.run_rep(Z, meta, 'F_sw', cfg, r, cases, None, chk, (5, 10))
            S_sw.update(scores); rows_sw += rows
        t1 = time.time()
        NC = NB + NN; BASE, NEW = list(range(NB)), list(range(NB, NC))
        queries = {'test30': Z['Fte'], 'test45': Z['Fte45']}; ys = {'test30': Z['yte'], 'test45': Z['yte45']}
        ctxb = hb.Ctx(Z['Ftr'], Z['ytr'], BASE, NC, queries, binary=True, seed=meta['seed'])
        heads = ncm_aug.NCMOnly(ncm=hb.NCM(ctxb))
        ev0, _ = hb.eval_all(heads, hb.Sess(BASE, {}, {}, None, None), None, ys, NB, NEW, {})
        sess0_ev = {'test30': {n: e['test30'] for n, e in ev0.items()}, 'test45': {n: e['test45'] for n, e in ev0.items()}}
        S_n, rows_n = {}, []
        for r in reps:
            rows, scores, _ = hb.run_rep(Z, None, meta, heads, r, cases, True, 'acq', sess0_ev, (5, 10))
            S_n.update(scores); rows_n += rows
        tm[f] = dict(F_sw_s=t1 - t0, NCM_s=time.time() - t1, reps=reps)
        for d, nm, S, rows in ((f'{WORK}/EOC_f{f}/arms', 'F_sw', S_sw, rows_sw), (f'{WORK}/EOC_f{f}/host', 'host_aug_ncm', S_n, rows_n)):
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(f'{d}/{nm}_scores.npz', **S)
            json.dump(dict(label=LABEL, reps=reps, features_sha256=vc.sha256_file(F), runs=rows), open(f'{d}/{nm}.json', 'w'))
        # shots identical between arms, restricted-pool only, K distinct az >= 10 deg apart
        for a, b in zip(rows_sw, rows_n):
            assert a['rep'] == b['rep'] and a['shots'] == b['shots']
            for c, v in a['shots'].items():
                az = [int(Z['pool_az'][i]) for i in v]
                assert len(v) == K and len(set(az)) == K and all(vc.circ(x, y) >= 10 for x in az for y in az if x != y)
        print('fold', f, tm[f], flush=True)
    p = f'{EV}/C_joint_s2b_timing.json'
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update({str(k): v for k, v in tm.items()}); json.dump(old, open(p, 'w'), indent=1)


def analyze():
    import analyze as an
    import v7_aggregate as ag
    out = {}
    for tag, root in (('restricted', WORK), ('unrestricted_reference_reps0_9', SRC)):
        q = {k: [] for k in ('Fsw_base', 'Fsw_new', 'NCM_base', 'NCM_new', 'Fsw_within', 'NCM_within',
                             'Fsw_minus_NCM_new_default', 'Fsw_new_minus_NCM_new_at_Fsw_base', 'Fsw_new_at_NCM_base_minus_NCM_new',
                             'within_new_Fsw_minus_NCM')}
        nan_reps = []
        for f in range(8):
            y = np.load(f'{root}/EOC_f{f}/feat/f_clite.npz')['yte']
            Zs = np.load(f'{root}/EOC_f{f}/arms/F_sw_scores.npz'); Zn = np.load(f'{root}/EOC_f{f}/host/host_aug_ncm_scores.npz')
            acc = {k: [] for k in q}
            reps = json.load(open(f'{root}/EOC_f{f}/arms/F_sw.json')).get('reps', list(range(R)))[:R] if root == WORK else list(range(R))
            for r in reps:
                Ss = Zs[an.key('F_sw', r)].astype(np.float32); Sn = Zn[an.key('NCM', r)].astype(np.float32)
                bs, ns, _, ws = an.per_rep(Ss, y); bn, nn_, _, wn = an.per_rep(Sn, y)
                curves = {}
                for nm, S in (('s', Ss), ('n', Sn)):
                    fin = S[np.isfinite(S)]; span = float(fin.max() - fin.min()) if fin.size else 1.0
                    curves[nm] = ag.bias_curve(S, y, NB, np.linspace(-span, span, 81))
                bs0 = curves['s'][0][40]; ns0 = curves['s'][1][40]; bn0 = curves['n'][0][40]; nn0 = curves['n'][1][40]
                v_h = ag.new_at_base(*curves['n'], bs0); v_s = ag.new_at_base(*curves['s'], bn0)
                if not (np.isfinite(v_h) and np.isfinite(v_s)):
                    nan_reps.append(dict(fold=f, rep=r, at_Fsw_base=bool(np.isfinite(v_h)), at_NCM_base=bool(np.isfinite(v_s))))
                for k, v in (('Fsw_base', bs), ('Fsw_new', ns), ('NCM_base', bn), ('NCM_new', nn_), ('Fsw_within', ws),
                             ('NCM_within', wn), ('Fsw_minus_NCM_new_default', ns - nn_),
                             ('Fsw_new_minus_NCM_new_at_Fsw_base', 100 * (ns0 - v_h)),
                             ('Fsw_new_at_NCM_base_minus_NCM_new', 100 * (v_s - nn0)), ('within_new_Fsw_minus_NCM', ws - wn)):
                    acc[k].append(v)
            for k in q:
                a = np.asarray(acc[k], float)
                q[k].append(float(np.nanmean(a)) if np.any(np.isfinite(a)) else math.nan)
        ci = lambda v: ag.corrected_ci(np.asarray(v, float)[np.isfinite(v)])
        out[tag] = dict(per_fold=q, mean={k: float(np.nanmean(v)) for k, v in q.items()},
                        ci={k: ci(v) for k, v in q.items() if 'minus' in k}, reps_outside_curve_range=nan_reps)
        if root == WORK:
            out[tag]['rep_indices'] = {f: json.load(open(f'{WORK}/EOC_f{f}/arms/F_sw.json'))['reps'] for f in range(8)}
            out[tag]['sensitivity_excluding_folds_0_1'] = dict(
                note='folds 0,1 need skipped repeat indices (acq rule failures); 6 slices, corrected_ci with 5 df',
                ci={k: ag.corrected_ci(np.asarray(v[2:], float)) for k, v in q.items() if 'minus' in k})
    res = dict(label=LABEL, K=K, R=R, cases='5s step, final session, test_30, seen readout, exact tie credit',
               ci_rule='v7_aggregate.corrected_ci: t with 7 df, SE * sqrt(1/8 + 1/7), over 8 slices',
               restricted_pool='kept pool rows whose (type, az) has no JOINT-train file of that type (1,513 rows)',
               paper_reference_chip_F_vs_NCM=dict(at_F_base=-8.21, within_new=-3.20, F_minus_Fsw=-0.04), **out)
    ag.write_strict(f'{EV}/C_joint_s2b_result.json', ag.strict_json(res))
    print(json.dumps({t: dict(mean=out[t]['mean'], ci={k: (round(v['mean'], 2), round(v['lo'], 2), round(v['hi'], 2))
                                                       for k, v in out[t]['ci'].items()}) for t in out}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('phase'); ap.add_argument('--folds', default='0')
    A = ap.parse_args()
    {'feas': feas, 'build': build, 'analyze': analyze}.get(A.phase, lambda: run([int(x) for x in A.folds.split()]))()
