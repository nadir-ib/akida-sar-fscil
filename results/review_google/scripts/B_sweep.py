"""Review-google B (sweep facts). POST HOC, descriptive, host-only (no chip). Read-only on runs_v7/ and evidence/.
Imports exp/v7_posthoc.py helpers unchanged (exact_frontier, levels, new_at_exact, default_point, within_new, grid81) and
exp/v7_aggregate.py (corrected_ci: t with 7 df, SE inflated by sqrt(1/8 + 1/7), rho0 = 0.125; new_at_base).

R2  : which chain member sets the common base per repeat (K5, 240 repeats); F - binary NCM(aug) gap at several base levels.
R3a : chip F frontier ceiling (offset -> -inf = 35-way base readout) vs binary NCM(aug) default base; equivalence with
      the undefined repeats of the exact sweep and of the registered 81-grid.
S1b : K = 1 score matrices are NOT saved (A16 saves K5/K10 only). They are reconstructed here: F, F1, F_sw, F1_sw from the
      saved final-session weights (host X@W group max = fscil_chip_v7.score_session 'seen' readout); binary NCM(aug) from
      base class means of Ftr and the recorded K1 shots + augmented copies (host_baselines_v7.NCM). Every reconstructed
      default point is checked against the per-repeat JSON (base/new exp).
S5  : F -> F masked per fold from the per-repeat JSON (new, base, HA).
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python -I <this script>"""
import os, sys, json, math, warnings
from multiprocessing import Pool
import numpy as np
REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp')
import v7_common as vc
import v7_aggregate as va
import v7_posthoc as ph

C = vc.C; ROOT = f'{REPO}/runs_v7'; NB = C['N_BASE']; NC = NB + C['N_NEW']; R = C['R_PRIMARY']; FOLDS = list(range(8))
OUT = f'{REPO}/docs/paper/evidence/review_google'
LEVELS = [30.0, 32.0, 34.0, 36.0, 38.0, 39.0, 40.0, 41.0, 42.0]


def nz(M):
    M = np.asarray(M, np.float64); return M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-12)


def jrow(path, rep, K, mode='step'):
    j = json.load(open(path))
    return next(r for r in j['runs'] if r['rep'] == rep and r['K'] == K and r['mode'] == mode)


def worker(f):
    warnings.filterwarnings('ignore')
    fz = np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz'); y = fz['yte']; Fte = fz['Fte']
    out = dict(K5=[], K1=[], masked=[])
    # ---------------- K5: R2 / R3a
    files = {p: np.load(f'{ROOT}/EOC_f{f}/{p}') for p in {m[1] for m in ph.CHAIN}}
    for rep in range(R):
        d0, lev, ceil = {}, {}, {}
        for nm, fp, head in ph.CHAIN:
            S = files[fp][vf_key(rep, 5, head)]
            _, Bc, Nc, _ = ph.exact_frontier(S, y)
            d0[nm] = ph.default_point(S, y); lev[nm] = ph.levels(Bc, Nc); ceil[nm] = float(Bc.max())
            if nm in ('F chip', 'binary NCM(aug)'):
                S64 = np.asarray(S, np.float64); isb = y < NB
                ceil[nm + '_35way'] = float(100 * va.tie_credit(S64[isb][:, :NB], y[isb]).mean())
        bases = {nm: d0[nm][0] for nm in ph.NAMES}
        tgt = min(bases.values()); setters = [nm for nm in ph.NAMES if bases[nm] == tgt]
        F, H = 'F chip', 'binary NCM(aug)'
        gap_chip = d0[F][1] - float(ph.new_at_exact(lev[H], d0[F][0])[0])
        gap_common = float(ph.new_at_exact(lev[F], tgt)[0] - ph.new_at_exact(lev[H], tgt)[0])
        gap_lv = (ph.new_at_exact(lev[F], LEVELS) - ph.new_at_exact(lev[H], LEVELS)).tolist()
        fwd_exact = float(ph.new_at_exact(lev[F], d0[H][0])[0])
        Sc = files['arms/F_scores.npz'][vf_key(rep, 5, None)].astype(np.float32)
        Sh = files['host/host_aug_scores.npz'][vf_key(rep, 5, 'ncm')].astype(np.float32)
        cc, ch = ph.grid81(Sc, y), ph.grid81(Sh, y)
        fwd_g81 = va.new_at_base(*cc, ch[0][40])
        s0 = jrow(f'{ROOT}/EOC_f{f}/arms/F.json', rep, 5)['sessions'][0]['test30']['seen']['base']['exp'] * 100
        out['K5'].append(dict(rep=rep, bases=bases, target=tgt, setters=setters, gap_chip_base=gap_chip,
                              gap_common=gap_common, gap_levels=gap_lv, chip_ceiling=ceil[F], chip_ceiling_35way=ceil[F + '_35way'],
                              ncm_ceiling=ceil[H], ncm_default_base=d0[H][0], chip_default_base=d0[F][0],
                              fwd_exact_nan=bool(np.isnan(fwd_exact)), fwd_g81_nan=bool(np.isnan(fwd_g81)),
                              g81_chip_max_base=float(100 * cc[0].max()), chip_session0_base=s0))
    # ---------------- K1 reconstruction
    Ftr, ytr, Fnp, Fnp_aug = fz['Ftr'], fz['ytr'], fz['Fnp'], fz['Fnp_aug']; D = Fte.shape[1]
    mu_b = np.stack([Ftr[ytr == c].astype(np.float64).mean(0) for c in range(NB)])
    Qn = nz(Fte)
    hj = json.load(open(f'{ROOT}/EOC_f{f}/host/host_aug.json'))
    aj = {a: json.load(open(f'{ROOT}/EOC_f{f}/arms/{a}.json')) for a in ('F', 'F1', 'F_sw', 'F1_sw')}
    aw = {a: np.load(f'{ROOT}/EOC_f{f}/arms/{a}_weights.npz') for a in aj}
    for rep in range(R):
        hr = next(r for r in hj['runs'] if r['rep'] == rep and r['K'] == 1 and r['mode'] == 'step')
        mus = [Fnp[hr['shots'][str(c)]].astype(np.float64) for c in range(NB, NC)]
        mus = [np.concatenate([Fnp[hr['shots'][str(c)]].astype(np.float64),
                               Fnp_aug[hr['shots'][str(c)]].reshape(-1, D).astype(np.float64)]).mean(0) for c in range(NB, NC)]
        P = nz(np.vstack([mu_b, np.stack(mus)]))
        S = {'binary NCM(aug)': (Qn @ P.T).astype(np.float32)}
        ref = {'binary NCM(aug)': hr['sessions'][-1]['test30']['ncm']}
        for a in aj:
            r_ = next(r for r in aj[a]['runs'] if r['rep'] == rep and r['K'] == 1 and r['mode'] == 'step')
            NPC = r_['NPC']; U = NC * NPC; k = f'r{rep}_K1_step_s1'
            W = vc.unpack_weights(aw[a][k], (D, U))
            S[a] = vc.group_scores(vc.potentials(Fte, W), NC, NPC, range(NC))
            ref[a] = r_['sessions'][-1]['test30']['seen']
        row = dict(rep=rep)
        lev, d0 = {}, {}
        for nm, Sm in S.items():
            _, Bc, Nc, _ = ph.exact_frontier(Sm, y); lev[nm] = ph.levels(Bc, Nc); d0[nm] = ph.default_point(Sm, y)
            row[f'dev_{nm}'] = max(abs(d0[nm][0] - 100 * ref[nm]['base']['exp']), abs(d0[nm][1] - 100 * ref[nm]['new']['exp']))
            row[f'base_{nm}'] = d0[nm][0]; row[f'new_{nm}'] = d0[nm][1]; row[f'wn_{nm}'] = ph.within_new(Sm, y)
            row[f'wnjson_{nm}'] = 100 * ref[nm]['within_new_exp'] if 'within_new_exp' in ref[nm] else None
        H = 'binary NCM(aug)'
        for a in ('F', 'F1'):
            row[f'sym_{a}'] = d0[a][1] - float(ph.new_at_exact(lev[H], d0[a][0])[0])      # a minus NCM at a's base
            row[f'fwd_{a}'] = float(ph.new_at_exact(lev[a], d0[H][0])[0]) - d0[H][1]       # a at NCM's base minus NCM
            row[f'wndiff_{a}'] = row[f'wn_{a}'] - row[f'wn_{H}']
        out['K1'].append(row)
    # ---------------- F masked vs seen (K5 step, final, test30) from JSON
    for rep in range(R):
        s = jrow(f'{ROOT}/EOC_f{f}/arms/F.json', rep, 5)['sessions'][-1]['test30']
        out['masked'].append({fld: (s['masked'][fld]['exp'] - s['seen'][fld]['exp']) * 100 if fld != 'HA' else
                              (s['masked']['HA']['exp'] - s['seen']['HA']['exp']) * 100 for fld in ('new', 'base', 'HA')})
    return f, out


def vf_key(rep, K, head):
    k = f'r{rep}_K{K}_acq'
    return f'{head}__{k}' if head else k


def ci(v):
    c = va.corrected_ci(np.asarray(v, float)); return dict(mean=c['mean'], lo=c['lo'], hi=c['hi'], per_fold=[float(x) for x in v],
                                                         n_neg=int((np.asarray(v) < 0).sum()))


def main():
    with Pool(8) as p:
        got = dict(p.map(worker, FOLDS))
    res = dict(label='POST HOC (review_google B); descriptive; oracle offset swept on test scores; does not alter region NL')
    # R2
    allk5 = [r for f in FOLDS for r in got[f]['K5']]
    from collections import Counter
    cnt = Counter(tuple(r['setters']) for r in allk5)
    cnt1 = Counter(s for r in allk5 for s in r['setters'])
    fold_tgt = [np.mean([r['target'] for r in got[f]['K5']]) for f in FOLDS]
    fm = lambda key: [float(np.nanmean([r[key] for r in got[f]['K5']])) for f in FOLDS]
    gl = np.array([[r['gap_levels'] for r in got[f]['K5']] for f in FOLDS])     # (8, 30, L)
    lv_rows = []
    for i, L in enumerate(LEVELS):
        nn = np.isnan(gl[:, :, i]).sum(1); fv = np.nanmean(gl[:, :, i], 1)
        lv_rows.append(dict(base=L, undefined_repeats=int(nn.sum()), fold_mean_of_defined=float(np.mean(fv[np.isfinite(fv)])) if np.isfinite(fv).any() else None,
                            ci=ci(fv) if np.isfinite(fv).all() else None))
    FR = json.load(open(f'{REPO}/docs/paper/evidence/v7_posthoc/frontier.json')); g = FR['base_grid_points']
    vert = {}
    for L in LEVELS:
        i = g.index(L); a, b = FR['series']['F chip']['new_at_base_fold_mean'][i], FR['series']['binary NCM(aug)']['new_at_base_fold_mean'][i]
        vert[str(L)] = dict(F=a, NCM=b, diff=None if a is None or b is None else a - b,
                            undefined_F=FR['series']['F chip']['n_repeats_undefined'][i], undefined_NCM=FR['series']['binary NCM(aug)']['n_repeats_undefined'][i])
    res['R2'] = dict(setter_counts_exact_sets={' & '.join(k): v for k, v in cnt.most_common()},
                     setter_counts_any={k: v for k, v in cnt1.most_common()}, n_repeats=len(allk5),
                     common_base_fold_means=fold_tgt, common_base_mean=float(np.mean(fold_tgt)),
                     common_base_repeat_min=float(min(r['target'] for r in allk5)), common_base_repeat_max=float(max(r['target'] for r in allk5)),
                     chip_default_base_mean=float(np.mean(fm('chip_default_base'))),
                     gap_at_chip_base=ci(fm('gap_chip_base')), gap_at_common_base=ci(fm('gap_common')),
                     gap_at_fixed_base_levels_per_repeat=lv_rows, frontier_json_vertical_average=vert)
    # R3a
    below = [r['chip_ceiling'] < r['ncm_default_base'] - 1e-9 for r in allk5]
    res['R3a'] = dict(n_ceiling_below_ncm_base=int(sum(below)), n_exact_undefined=int(sum(r['fwd_exact_nan'] for r in allk5)),
                      n_grid81_undefined=int(sum(r['fwd_g81_nan'] for r in allk5)),
                      equivalence_exact=bool(all(b == r['fwd_exact_nan'] for b, r in zip(below, allk5))),
                      equivalence_grid81=bool(all(b == r['fwd_g81_nan'] for b, r in zip(below, allk5))),
                      n_g81_max_below_ncm_base=int(sum(r['g81_chip_max_base'] < r['ncm_default_base'] - 1e-9 for r in allk5)),
                      ceiling_equals_35way_readout_maxdev=float(max(abs(r['chip_ceiling'] - r['chip_ceiling_35way']) for r in allk5)),
                      chip_ceiling_mean=float(np.mean([r['chip_ceiling'] for r in allk5])),
                      ncm_ceiling_mean=float(np.mean([r['ncm_ceiling'] for r in allk5])),
                      ncm_default_base_mean=float(np.mean([r['ncm_default_base'] for r in allk5])),
                      chip_session0_base_mean=float(np.mean([r['chip_session0_base'] for r in allk5])),
                      ceiling_minus_session0_maxabs=float(max(abs(r['chip_ceiling'] - r['chip_session0_base']) for r in allk5)),
                      undefined_per_fold=[int(sum(r['fwd_exact_nan'] for r in got[f]['K5'])) for f in FOLDS])
    # S1b K1
    k1 = {f: got[f]['K1'] for f in FOLDS}
    devs = {k: max(r[k] for f in FOLDS for r in k1[f]) for k in k1[0][0] if k.startswith('dev_')}
    wnd = {k: max(abs(r[f'wn_{k[7:]}'] - r[k]) for f in FOLDS for r in k1[f] if r[k] is not None) for k in k1[0][0] if k.startswith('wnjson_') and k1[0][0][k] is not None}
    def k1fold(key):
        vals = [[r[key] for r in k1[f]] for f in FOLDS]
        return [float(np.nanmean(v)) for v in vals], [int(np.isnan(v).sum()) for v in vals]
    S1b = dict(reconstruction_max_abs_dev_vs_json_points=devs, within_new_max_abs_dev_vs_json_points=wnd,
               default_points={nm: dict(base=float(np.mean([r[f'base_{nm}'] for f in FOLDS for r in k1[f]])),
                                        new=float(np.mean([r[f'new_{nm}'] for f in FOLDS for r in k1[f]])),
                                        within_new=float(np.mean([r[f'wn_{nm}'] for f in FOLDS for r in k1[f]])))
                               for nm in ('F', 'F1', 'F_sw', 'F1_sw', 'binary NCM(aug)')})
    for a in ('F', 'F1'):
        for key, desc in ((f'sym_{a}', f'{a} new minus binary NCM(aug) new at {a} default base'),
                          (f'fwd_{a}', f'{a} new at binary NCM(aug) default base minus NCM new'),
                          (f'wndiff_{a}', f'within-new {a} minus binary NCM(aug)')):
            v, n = k1fold(key)
            S1b[key] = dict(desc=desc, **ci(v), undefined_repeats=int(sum(n)), undefined_per_fold=n)
    res['S1b_K1'] = S1b
    # S5 masked
    mk = {fld: [float(np.mean([r[fld] for r in got[f]['masked']])) for f in FOLDS] for fld in ('new', 'base', 'HA')}
    res['S5_masked'] = dict(per_fold=mk, all_repeat_diffs_exactly_zero=bool(all(r[fld] == 0.0 for f in FOLDS for r in got[f]['masked'] for fld in ('new', 'base', 'HA'))))
    json.dump(res, open(f'{OUT}/B_sweep.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:20000])


if __name__ == '__main__':
    main()
