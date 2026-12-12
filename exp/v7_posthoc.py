"""V7 post hoc analyses for the Major-Revision review (EDITORIAL_DECISION.md R3, R5, R12, R13, S10, S11).

POST HOC: written after the V7 result and the internal review; descriptive only; does not alter region NL.
Host-only: reads the saved score matrices runs_v7/EOC_f*/{arms,host}/*_scores.npz, runs_v7/EOC_f*/feat/f_clite.npz (yte,
yva), the per-repeat JSON of runs_v7/EOC_f*/{arms,host}/*.json and docs/paper/evidence/v7/summary_EOC.json. Imports the
frozen helpers of exp/v7_aggregate.py (tie_credit, bias_curve, new_at_base, fset, corrected_ci, write_strict) and
exp/v7_common.py unchanged; never touches the chip (no akida device), never writes under runs_v7/ or evidence/v7/.

Common settings: K = 5 (S10: K = 10), single incremental session ('step'), final session, test_30, acquisition shots,
seen-class readout with exact tie credit mean(ismax[y] / sum ismax), unit = fold (value = mean over the 30 repeats),
n = 8, corrected 95% CI with rho0 = 0.125 (Nadeau-Bengio, as in v7_aggregate). Points throughout.

Exact threshold sweep (S11): an additive offset beta is added to the 5 new-class columns. For each test row the argmax set
changes only at beta = t = max(base scores) - max(new scores). The curve is evaluated at every distinct t (exact
cross-group ties, tie credit 1/(k_base + k_new)) and inside every open interval between them, so it is the complete
piecewise-constant frontier (no grid). The default operating point beta = 0 lies on it and is checked against the direct
tie-credit readout.

Outputs: docs/paper/evidence/v7_posthoc/posthoc.json, frontier.json; docs/paper/figures/v7_frontier.{pdf,png}.
Council audit 18 Nov 2026 (EDITOR4_CHANGES.md): legend "1 unit/class" -> "1 neuron/class" (F-13) and in-plot chance label
"(grey lines: base, new)" -> "(40-way; grey lines)" (G-03); figure redrawn from the saved frontier.json by
docs/paper/evidence/audit_full_20261118/scripts/fix4_redraw_fig2.py with plotted data asserted identical; backup v7_posthoc.pre_council.py.
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc.py"""
import os, sys, json, math, time, warnings
from multiprocessing import Pool
import numpy as np
from scipy import optimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc
import v7_aggregate as va
import v7_validate_fold as vf

C = vc.C
REPO = vc.REPO
ROOT = f'{REPO}/runs_v7'
SUMMARY = f'{REPO}/docs/paper/evidence/v7/summary_EOC.json'
DECISION = f'{REPO}/docs/paper/evidence/v7/decision.json'
OUT = f'{REPO}/docs/paper/evidence/v7_posthoc'
FIG = f'{REPO}/docs/paper/figures/v7_frontier'
NB, NN, R, FOLDS, c = C['N_BASE'], C['N_NEW'], C['R_PRIMARY'], list(range(C['N_FOLDS'])), C['CHANCE']
LABEL = 'post hoc (written after the V7 result and the internal review); descriptive only; does not alter region NL'
ORACLE = 'oracle operating point: the offset is swept on the test scores themselves (test-tuned); descriptive only'

# chain of protocol §11.2 (registered order); member -> (score file, host head or None)
CHAIN = [('continuous NCM(aug)', 'host/host_aug_scores.npz', 'ncm_cont'),
         ('binary NCM(aug)', 'host/host_aug_scores.npz', 'ncm'),
         ('binary prototype(aug)', 'host/host_aug_scores.npz', 'binproto'),
         ('multiproto10(aug)', 'host/host_aug_scores.npz', 'multiproto10'),
         ('F1_sw', 'arms/F1_sw_scores.npz', None),
         ('F_sw', 'arms/F_sw_scores.npz', None),
         ('F chip', 'arms/F_scores.npz', None)]
NOT_SWEPT = {'F chip masked': 'no saved score matrix: A16 saves only the seen-readout final step-session scores '
                              '(arms/F_scores.npz); the masked readout cannot be swept. Registered default-unit step '
                              'F chip -> F chip masked is exactly 0.00 points (new) in summary_EOC.json decomposition.'}
NAMES = [m[0] for m in CHAIN]
PAIRS = ([(NAMES[i], NAMES[i + 1], 'adjacent step') for i in range(len(NAMES) - 1)] +
         [('binary NCM(aug)', n, 'member vs binary NCM(aug)') for n in NAMES if n != 'binary NCM(aug)'] +
         [('continuous NCM(aug)', 'F chip', 'total'), ('binary prototype(aug)', 'F_sw', 'rule step (direct)')])
FIG_GRID = np.round(np.arange(0.0, 100.0001, 0.5), 1)          # base-accuracy grid (points) for the frontier figure
FIG_MEMBERS = ['continuous NCM(aug)', 'binary NCM(aug)', 'binary prototype(aug)', 'F1_sw', 'F_sw', 'F chip']
EXTRA_HEADS = [('TEEN(aug, tuned)', 'teen'), ('FeCAM-cont(aug, tuned)', 'fecam_cont'), ('CL2N(aug)', 'cl2n')]   # AUSUC only
Q_GRID = np.round(np.arange(0.0, 1.00001, 0.001), 3)   # fraction of test rows assigned to the new group (threshold averaging)


# ------------------------------------------------------------------ exact frontier
def exact_frontier(S, y, nb=NB):
    """Complete base/new frontier (points) of the offset beta on the new-class columns, in increasing beta.
    Returns beta values (thresholds, interval midpoints, beyond the extremes +-1), base, new (points), and q = expected
    fraction of all test rows whose argmax set lies in the new group (tie share k_new / (k_base + k_new))."""
    S = np.asarray(S, np.float64); n = len(y); idx = np.arange(n); isb = y < nb
    Sb, Sn = S[:, :nb], S[:, nb:]; mb, mn = Sb.max(1), Sn.max(1)
    kb = (Sb == mb[:, None]).sum(1); kn = (Sn == mn[:, None]).sum(1); sy = S[idx, y]
    okb = isb & (sy == mb); okn = (~isb) & (sy == mn)
    cb_open = np.where(okb, 1.0 / kb, 0.0); cb_tie = np.where(okb, 1.0 / (kb + kn), 0.0)
    cn_open = np.where(okn, 1.0 / kn, 0.0); cn_tie = np.where(okn, 1.0 / (kb + kn), 0.0)
    t = mb - mn                                          # exact in float64 for float16/float32 inputs
    T, inv = np.unique(t, return_inverse=True); m = len(T)
    gbo = np.bincount(inv, cb_open, m); gbt = np.bincount(inv, cb_tie, m)
    gno = np.bincount(inv, cn_open, m); gnt = np.bincount(inv, cn_tie, m)
    tot_b = gbo.sum()
    gq_tie = np.bincount(inv, kn / (kb + kn), m); gcnt = np.bincount(inv, minlength=m).astype(float)
    ccnt = np.concatenate([[0.0], np.cumsum(gcnt)])
    cbo = np.concatenate([[0.0], np.cumsum(gbo)])        # cbo[j] = sum of groups < j
    cno = np.concatenate([[0.0], np.cumsum(gno)])
    # base: rows with t > beta keep open credit; new: rows with t < beta get open credit
    b_at = (tot_b - cbo[1:]) + gbt                       # at beta = T_j
    n_at = cno[:-1] + gnt
    b_after = tot_b - cbo[1:]                            # beta in (T_j, T_{j+1})
    n_after = cno[1:]
    beta = np.empty(2 * m + 1); B = np.empty(2 * m + 1); N = np.empty(2 * m + 1)
    beta[0] = T[0] - 1; B[0] = tot_b; N[0] = 0.0
    beta[1::2] = T; B[1::2] = b_at; N[1::2] = n_at
    mids = np.concatenate([(T[:-1] + T[1:]) / 2, [T[-1] + 1]])
    beta[2::2] = mids; B[2::2] = b_after; N[2::2] = n_after
    Q = np.empty(2 * m + 1); Q[0] = 0.0; Q[1::2] = (ccnt[:-1] + gq_tie) / n; Q[2::2] = ccnt[1:] / n
    return beta, 100 * B / isb.sum(), 100 * N / (~isb).sum(), Q


def ausuc(B, N):
    """AUSUC (Chao et al. 2016): area under the exact seen-unseen curve, base accuracy on x and new accuracy on y, both as
    FRACTIONS in [0, 1] (so AUSUC is in [0, 1]); trapezoid over all frontier vertices (vertical segments add nothing)."""
    x = np.asarray(B, float)[::-1] / 100                 # path order reversed: base non-decreasing
    yv = np.asarray(N, float)[::-1] / 100
    return float(np.sum((x[1:] - x[:-1]) * (yv[1:] + yv[:-1]) / 2))


def masked_check(f, rep, y, Fte, zw, zs):
    """K5 F final session: trained units per class, and whether any untrained unit (threshold_learning == 0) attains a
    class maximum. Recomputes host potentials X@W from the saved weights and checks them against the saved F scores."""
    k = vf.weight_key(rep, 5, 'step', 1); U = C['N_TYPES'] * C['NPC_F']
    W = vc.unpack_weights(zw[k], (Fte.shape[1], U)); TL = np.asarray(zw[k + '_TL']); tr = TL > 0
    P = vc.potentials(Fte, W).astype(np.float32).reshape(len(Fte), C['N_TYPES'], C['NPC_F'])
    Su = P.max(2); trm = tr.reshape(C['N_TYPES'], C['NPC_F'])
    Sm = np.where(trm[None], P, -np.inf).max(2)
    Ssaved = zs[vf.score_key(rep, 5, 'acq')].astype(np.float32)
    Pu = np.where(~trm[None], P, -np.inf).max(2)          # best untrained unit per class
    has_tr = trm.any(1); has_un = (~trm).any(1)
    exceeds = (Pu > Sm) & has_un[None] & has_tr[None]     # untrained unit strictly above every trained unit of its class
    ties = (Pu == Sm) & has_un[None] & has_tr[None]
    am = lambda S: S == S.max(1, keepdims=True)
    return dict(scores_equal_saved=bool(np.array_equal(Su, Ssaved)), trained_per_class=trm.sum(1).tolist(),
                classes_without_trained=int((~has_tr).sum()), cells_untrained_strictly_above=int(exceeds.sum()),
                cells_untrained_tie=int(ties.sum()), argmax_sets_differ_rows=int((am(Su) != am(Sm)).any(1).sum()),
                masked_equals_unmasked=bool(np.array_equal(Su, Sm)),
                max_untrained_minus_trained=float(np.max(np.where(has_un[None] & has_tr[None], Pu - Sm, -np.inf))))


def default_point(S, y, nb=NB):
    cr = va.tie_credit(np.asarray(S, np.float64), y); isb = y < nb
    return 100 * cr[isb].mean(), 100 * cr[~isb].mean()


def levels(B, N):
    """Distinct base levels (increasing) with min and max new at each level (the path is monotone in beta)."""
    L, inv = np.unique(np.round(B, 10), return_inverse=True)
    nmin = np.full(len(L), np.inf); nmax = np.full(len(L), -np.inf)
    np.minimum.at(nmin, inv, N); np.maximum.at(nmax, inv, N)
    return L, nmin, nmax


def new_at_exact(lev, target):
    """New accuracy on the exact frontier at base accuracy = target (vectorised over target). Exact level: the largest new
    at that base (upper envelope); between levels: linear interpolation (randomised offset) between the adjacent frontier
    vertices. NaN outside [min base, max base]."""
    L, nmin, nmax = lev; tg = np.atleast_1d(np.asarray(target, float)); out = np.full(len(tg), np.nan)
    tol = 1e-9
    for i, x in enumerate(tg):
        if not (L[0] - tol <= x <= L[-1] + tol):
            continue
        j = int(np.searchsorted(L, x - tol))
        if j < len(L) and abs(L[j] - x) <= tol:
            out[i] = nmax[j]
        else:
            x0, x1 = L[j - 1], L[j]; y0, y1 = nmin[j - 1], nmax[j]
            out[i] = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return out


def ha(b, n):
    b = np.asarray(b, float); n = np.asarray(n, float); s = b + n
    return np.where(s > 0, 2 * b * n / np.where(s > 0, s, 1), 0.0)


def within_new(S, y, nb=NB):
    isn = y >= nb
    return 100 * va.tie_credit(np.asarray(S, np.float64)[isn][:, nb:], y[isn] - nb).mean()


def new_to_base_mass(S, y, nb=NB):
    """Expected (tie-credit) share of the argmax set of new-class images that lies on base classes, points."""
    S = np.asarray(S, np.float64)[y >= nb]; ism = S == S.max(1, keepdims=True)
    return 100 * (ism[:, :nb].sum(1) / ism.sum(1)).mean()


def brute(S, y, beta, nb=NB):
    S2 = np.asarray(S, np.float64).copy(); S2[:, nb:] += beta
    return default_point(S2, y, nb)


# ------------------------------------------------------------------ per-fold worker
def grid81(S, y):
    """The registered 81-point path of v7_aggregate.score_analyses, verbatim (betas from the matrix score span)."""
    fin = S[np.isfinite(S)]; span = float(fin.max() - fin.min()) if fin.size else 1.0
    return va.bias_curve(S, y, NB, np.linspace(-span, span, 81))


def fold_worker(f):
    warnings.filterwarnings('ignore', 'Mean of empty slice')   # grid points above a curve's max base: NaN, counted
    t0 = time.time()
    y = np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz')['yte']
    files = {p: np.load(f'{ROOT}/EOC_f{f}/{p}') for p in {m[1] for m in CHAIN}}
    res = {}
    Fte = np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz')['Fte']; zw = np.load(f'{ROOT}/EOC_f{f}/arms/F_weights.npz')
    res['masked'] = [masked_check(f, rep, y, Fte, zw, files['arms/F_scores.npz']) for rep in range(R)]
    del Fte
    for K in (5, 10):
        per = {nm: dict(base0=[], new0=[], ha0=[], maxHA=[], wn=[], n2b=[], common_new=[], ausuc=[], beta0_check=[], fig=[], figq_b=[], figq_n=[], q0=[]) for nm in NAMES}
        common_target = []
        extra = {nm: [] for nm, _ in EXTRA_HEADS}
        pairs = {f'{a} -> {b}': dict(fwd=[], sym=[]) for a, b, _ in PAIRS}
        g81 = dict(fwd=[], sym=[])                       # registered 81-grid: chip F vs binary NCM(aug)
        g81_curve = dict(chip=[], host=[])
        brute_dev = []
        for rep in range(R):
            lev, d0 = {}, {}
            for nm, fp, head in CHAIN:
                S = files[fp][vf.score_key(rep, K, 'acq', head)]
                if not np.all(np.isfinite(S)):
                    raise RuntimeError(f'non-finite scores EOC_f{f} {nm} r{rep} K{K}')
                beta, Bc, Nc, Qc = exact_frontier(S, y)
                b0, n0 = default_point(S, y)
                # beta = 0 on the exact frontier must equal the direct readout
                j = min(int(np.searchsorted(beta, 0.0)), len(beta) - 1)
                if beta[j] == 0.0 and j % 2 == 1:            # 0 is an exact threshold (cross-group tie point)
                    k = j
                else:                                        # 0 inside an open interval: its (even-index) interval point
                    k = j if j % 2 == 0 else j - 1
                bz, nz = Bc[k], Nc[k]
                per[nm]['beta0_check'].append(max(abs(bz - b0), abs(nz - n0)))
                lv = levels(Bc, Nc); lev[nm] = lv; d0[nm] = (b0, n0)
                per[nm]['base0'].append(b0); per[nm]['new0'].append(n0); per[nm]['ha0'].append(float(ha(b0, n0)))
                per[nm]['maxHA'].append(float(ha(Bc, Nc).max())); per[nm]['wn'].append(within_new(S, y))
                per[nm]['n2b'].append(new_to_base_mass(S, y)); per[nm]['ausuc'].append(ausuc(Bc, Nc))
                if K == 5 and nm in FIG_MEMBERS:
                    per[nm]['fig'].append(new_at_exact(lv, FIG_GRID))
                    per[nm]['figq_b'].append(np.interp(Q_GRID, Qc, Bc)); per[nm]['figq_n'].append(np.interp(Q_GRID, Qc, Nc))
                    per[nm]['q0'].append(float(Qc[k]))   # q at the default offset
                if K == 5 and f == 0 and rep == 0:           # brute-force check of the exact frontier at 40 offsets
                    sel = np.unique(np.linspace(0, len(beta) - 1, 40).astype(int))
                    for i in sel:
                        bb, nn = brute(S, y, beta[i]); brute_dev.append(max(abs(bb - Bc[i]), abs(nn - Nc[i])))
            for nm, head in EXTRA_HEADS:
                _, Be, Ne, _ = exact_frontier(files['host/host_aug_scores.npz'][vf.score_key(rep, K, 'acq', head)], y)
                extra[nm].append(ausuc(Be, Ne))
            tgt = min(d0[nm][0] for nm in NAMES)          # common base: lowest default base among the chain members
            common_target.append(tgt)
            for nm in NAMES:
                per[nm]['common_new'].append(float(new_at_exact(lev[nm], tgt)[0]))
            for a, b, _ in PAIRS:
                k = f'{a} -> {b}'
                pairs[k]['fwd'].append(float(new_at_exact(lev[b], d0[a][0])[0] - d0[a][1]))   # later at earlier's base
                pairs[k]['sym'].append(float(d0[b][1] - new_at_exact(lev[a], d0[b][0])[0]))   # later - earlier at later's base
            # registered 81-grid path (v7_aggregate.score_analyses, verbatim arithmetic)
            Sc = files['arms/F_scores.npz'][vf.score_key(rep, K, 'acq')].astype(np.float32)
            Sh = files['host/host_aug_scores.npz'][vf.score_key(rep, K, 'acq', 'ncm')].astype(np.float32)
            cc, ch = grid81(Sc, y), grid81(Sh, y); i0 = 40
            g81['fwd'].append(100 * (va.new_at_base(*cc, ch[0][i0]) - ch[1][i0]))   # fractions -> points, as registered
            g81['sym'].append(100 * (cc[1][i0] - va.new_at_base(*ch, cc[0][i0])))
        out = dict(per={nm: {k: (float(np.max(v)) if k == 'beta0_check' else [float(x) for x in v])
                             for k, v in d.items() if k not in ('fig', 'figq_b', 'figq_n', 'q0')} for nm, d in per.items()},
                   pairs=pairs, g81=g81, brute_dev=brute_dev, common_target=common_target,
                   extra_ausuc={nm: [float(x) for x in v] for nm, v in extra.items()})
        if K == 5:
            out['fig_nan_count'] = {nm: np.isnan(np.array(per[nm]['fig'])).sum(0).tolist() for nm in FIG_MEMBERS}
            out['fig'] = {nm: np.nanmean(np.array(per[nm]['fig']), 0).tolist() for nm in FIG_MEMBERS}
            out['figq'] = {nm: dict(base=np.mean(per[nm]['figq_b'], 0).tolist(), new=np.mean(per[nm]['figq_n'], 0).tolist(),
                                    q0=float(np.mean(per[nm]['q0']))) for nm in FIG_MEMBERS}
        for nm in NAMES:
            for kk in ('fig', 'figq_b', 'figq_n', 'q0'):
                out['per'][nm].pop(kk, None)
        res[K] = out
    return f, res, time.time() - t0


# ------------------------------------------------------------------ aggregation helpers
def fold_mean(v):
    """Mean over repeats with an explicit NaN count (NaN = target base accuracy outside the other member's frontier)."""
    a = np.asarray(v, float); nn = int(np.isnan(a).sum())
    return (float(np.nanmean(a)) if nn < len(a) else math.nan), nn


def summarize(fold_vals, nan_counts=None):
    d = np.asarray(fold_vals, float); ok = np.isfinite(d)
    ci = va.corrected_ci(d[ok]) if ok.sum() > 1 else None
    out = dict(per_fold=d.tolist(), mean=ci['mean'] if ci else None, ci95=[ci['lo'], ci['hi']] if ci else None,
               n_folds=int(ok.sum()), n_neg=int((d[ok] < 0).sum()), n_pos=int((d[ok] > 0).sum()), n_zero=int((d[ok] == 0).sum()))
    if nan_counts is not None:
        out['nan_repeats_per_fold'] = nan_counts; out['nan_repeats_total'] = int(sum(nan_counts))
    if ok.sum() < len(d):
        out['folds_dropped_all_nan'] = [i for i in range(len(d)) if not ok[i]]
    return out


def check(name, got, want, tol, note=''):
    ok = got is not None and want is not None and abs(got - want) <= tol
    return dict(check=name, recomputed=got, reference=want, tolerance=tol, abs_diff=None if got is None or want is None else abs(got - want),
                result='MATCH' if ok else 'MISMATCH', note=note)


def ungated_region(sn, sh):
    return vc.region(sn, sh, True)


def main():
    warnings.filterwarnings('ignore', 'Mean of empty slice')
    t0 = time.time()
    S = json.load(open(SUMMARY)); D = json.load(open(DECISION))
    with Pool(8) as p:
        got = p.map(fold_worker, FOLDS)
    got = {f: r for f, r, _ in got}
    checks = []
    P = dict(label=LABEL, settings=dict(K=5, case='step (single incremental session), final session', test='test_30',
                                       shots='acquisition-distinct, aug', readout='seen classes, exact tie credit',
                                       unit='fold (mean over 30 repeats)', n_folds=8, ci='95%, Nadeau-Bengio corrected t, rho0 = 0.125, df = 7',
                                       chance_points=c, units='percentage points'),
             inputs=dict(scores='runs_v7/EOC_f*/{host/host_aug_scores.npz, arms/F_scores.npz, arms/F_sw_scores.npz, arms/F1_sw_scores.npz}',
                         labels='runs_v7/EOC_f*/feat/f_clite.npz (yte, yva)', per_repeat_json='runs_v7/EOC_f*/{arms/F.json, host/host_aug.json, host/host_plain.json}',
                         registered=['docs/paper/evidence/v7/summary_EOC.json', 'docs/paper/evidence/v7/decision.json'],
                         sha256={p: vc.sha256_file(p) for p in (SUMMARY, DECISION)}))

    # ---------------- sanity: exact frontier
    b0dev = max(got[f][K]['per'][nm]['beta0_check'] for f in FOLDS for K in (5, 10) for nm in NAMES)
    checks.append(check('exact frontier at beta = 0 equals the direct tie-credit readout (max abs dev over all folds, repeats, members, K5/K10)',
                        b0dev, 0.0, 1e-9))
    bd = max(got[0][5]['brute_dev'])
    checks.append(check('exact frontier equals brute-force offset readout (float64) at 40 offsets per member, fold 0 rep 0 K5', bd, 0.0, 1e-9))

    # ---------------- 1. R3 decomposition
    def member_fold(K, nm, key):
        return np.array([np.mean(got[f][K]['per'][nm][key]) for f in FOLDS])
    lvl = {nm: {k: member_fold(5, nm, k).tolist() for k in ('base0', 'new0', 'ha0', 'maxHA', 'wn', 'n2b', 'common_new', 'ausuc')} for nm in NAMES}
    common_tgt = [float(np.mean(got[f][5]['common_target'])) for f in FOLDS]
    steps = []
    for a, b, kind in PAIRS:
        k = f'{a} -> {b}'
        fw = [fold_mean(got[f][5]['pairs'][k]['fwd']) for f in FOLDS]
        sy = [fold_mean(got[f][5]['pairs'][k]['sym']) for f in FOLDS]
        steps.append(dict(
            step=k, kind=kind, earlier=a, later=b,
            matched_new_later_at_earlier_base=summarize([x for x, _ in fw], [n for _, n in fw]),
            matched_new_later_minus_earlier_at_later_base=summarize([x for x, _ in sy], [n for _, n in sy]),
            matched_new_at_common_base_diff=summarize(np.array(lvl[b]['common_new']) - np.array(lvl[a]['common_new']),
                                                      [int(np.isnan(got[f][5]['per'][a]['common_new']).sum() + np.isnan(got[f][5]['per'][b]['common_new']).sum()) for f in FOLDS]),
            maxHA_diff=summarize(np.array(lvl[b]['maxHA']) - np.array(lvl[a]['maxHA'])),
            AUSUC_diff=summarize(np.array(lvl[b]['ausuc']) - np.array(lvl[a]['ausuc'])),
            within_new_diff=summarize(np.array(lvl[b]['wn']) - np.array(lvl[a]['wn'])),
            default_unit_new_diff_from_scores=summarize(np.array(lvl[b]['new0']) - np.array(lvl[a]['new0'])),
            default_unit_base_diff_from_scores=summarize(np.array(lvl[b]['base0']) - np.array(lvl[a]['base0']))))
    # registered default-unit chain from summary_EOC.json
    reg = [dict(field=s['field'], step=s['step'], mean=s['diff_ci']['mean'], ci95=[s['diff_ci']['lo'], s['diff_ci']['hi']])
           for s in S['decomposition']['steps']]
    for s in steps:
        if s['kind'] == 'adjacent step':
            r_ = next(x for x in reg if x['field'] == 'new' and x['step'] == s['step'])
            checks.append(check(f'default-unit new step from scores vs registered decomposition: {s["step"]}',
                                s['default_unit_new_diff_from_scores']['mean'], r_['mean'], 1e-6))
    P['R3_decomposition'] = dict(
        label=LABEL + '; ' + ORACLE + ' (matched-base and maxHA columns)',
        chain_registered=S['decomposition']['chain'], members_swept=NAMES, members_not_swept=NOT_SWEPT,
        definitions=dict(
            matched_new_later_at_earlier_base='per repeat: new-class accuracy of the later member on its exact offset frontier at the '
                                              "earlier member's default (beta = 0) base accuracy, minus the earlier member's default new-class "
                                              'accuracy; then mean over the 30 repeats (fold value), then over folds',
            matched_new_later_minus_earlier_at_later_base="symmetric version: later member's default new accuracy minus the earlier member's "
                                                          "new accuracy on its frontier at the later member's default base accuracy",
            matched_new_at_common_base_diff='per repeat: every chain member is read on its exact frontier at the same base accuracy, '
                                            'the lowest default base accuracy among the 7 swept members in that repeat (reachable by every '
                                            'member, so never NaN); later minus earlier; fold mean over the 30 repeats. Target levels: '
                                            'common_base_target_fold_means',
            maxHA_diff='per repeat: maximum over all offsets of the exact frontier of HA = 2 base new / (base + new) (vertices only); fold mean '
                       'over repeats; later minus earlier',
            within_new_diff='5-way accuracy of new-class test images among the 5 new classes only (tie credit), later minus earlier; '
                            'independent of the offset',
            default_unit_new_diff_from_scores='registered default-unit (beta = 0) step recomputed from the score matrices (should equal the registered chain)',
            frontier='exact threshold sweep (S11): all distinct offsets at which a row argmax set changes, plus every open interval between them; '
                     'at an exact level the largest new (upper envelope), between levels linear interpolation between adjacent vertices',
            nan='a repeat is NaN when the target base accuracy lies outside the other member\'s frontier range; counted per fold, never dropped silently',
            sign_counts='n_neg / n_pos / n_zero over the 8 fold values',
            fold_value_with_nan='fold value = mean over the defined repeats only (as v7_aggregate does with nanmean); when nan_repeats_total > 0 '
                                'the fold value is conditional on the repeats where the target base was reachable and is selection-biased; '
                                'all-NaN folds give null and are listed in folds_dropped_all_nan'),
        common_base_target_fold_means=common_tgt,
        member_levels_fold_means=dict(fields=dict(base0='default base acc', new0='default new acc', ha0='default HA (mean of per-repeat HA)',
                                                  maxHA='max HA over the exact sweep', wn='within-new 5-way acc', n2b='new->base confusion mass'),
                                      values={nm: {k: float(np.mean(v)) for k, v in d.items()} for nm, d in lvl.items()},
                                      per_fold=lvl),
        steps=steps, registered_default_unit_chain=dict(source='summary_EOC.json decomposition.steps (registered §11.2; fields new, base, HA)', steps=reg))

    # ---------------- 81-grid vs exact for chip F vs binary NCM(aug), K5 and K10 (checks)
    reg_sw = S['scores']['by_K']
    cmp_ = {}
    for K in (5, 10):
        g_fwd = [fold_mean(got[f][K]['g81']['fwd']) for f in FOLDS]; g_sym = [fold_mean(got[f][K]['g81']['sym']) for f in FOLDS]
        k = 'binary NCM(aug) -> F chip'
        e_fwd = [fold_mean(got[f][K]['pairs'][k]['fwd']) for f in FOLDS]; e_sym = [fold_mean(got[f][K]['pairs'][k]['sym']) for f in FOLDS]
        wn = np.array([np.mean(got[f][K]['per']['F chip']['wn']) for f in FOLDS]) - np.array([np.mean(got[f][K]['per']['binary NCM(aug)']['wn']) for f in FOLDS])
        rb = reg_sw[f'K{K}']['bias_sweep']
        cmp_[f'K{K}'] = dict(
            chip_new_at_host_base_minus_host_new=dict(
                grid81_recomputed=summarize([x for x, _ in g_fwd], [n for _, n in g_fwd]),
                grid81_registered=dict(mean=rb['chip_new_at_host_base_minus_host_new']['ci']['mean'],
                                       ci95=[rb['chip_new_at_host_base_minus_host_new']['ci']['lo'], rb['chip_new_at_host_base_minus_host_new']['ci']['hi']],
                                       per_fold=rb['chip_new_at_host_base_minus_host_new']['per_fold']),
                exact=summarize([x for x, _ in e_fwd], [n for _, n in e_fwd])),
            chip_new_minus_host_new_at_chip_base=dict(
                grid81_recomputed=summarize([x for x, _ in g_sym], [n for _, n in g_sym]),
                grid81_registered=dict(mean=rb['chip_new_minus_host_new_at_chip_base']['ci']['mean'],
                                       ci95=[rb['chip_new_minus_host_new_at_chip_base']['ci']['lo'], rb['chip_new_minus_host_new_at_chip_base']['ci']['hi']],
                                       per_fold=rb['chip_new_minus_host_new_at_chip_base']['per_fold']),
                exact=summarize([x for x, _ in e_sym], [n for _, n in e_sym])),
            within_new_chip_minus_host=dict(recomputed=summarize(wn), registered=reg_sw[f'K{K}']['within_new_5way']['diff_ci']))
        cc = cmp_[f'K{K}']
        for nm in ('chip_new_minus_host_new_at_chip_base', 'chip_new_at_host_base_minus_host_new'):
            g, r_ = cc[nm]['grid81_recomputed'], cc[nm]['grid81_registered']
            checks.append(check(f'K{K} 81-grid {nm} mean', g['mean'], r_['mean'], 1e-9))
            checks.append(check(f'K{K} 81-grid {nm} CI lower', g['ci95'][0], r_['ci95'][0], 1e-9))
            checks.append(check(f'K{K} 81-grid {nm} CI upper', g['ci95'][1], r_['ci95'][1], 1e-9))
        checks.append(check(f'K{K} within-new chip - NCM(aug) mean', cc['within_new_chip_minus_host']['recomputed']['mean'],
                            cc['within_new_chip_minus_host']['registered']['mean'], 1e-9))
    stated = {('K5', 'chip_new_minus_host_new_at_chip_base'): (-7.81, -9.52, -6.10), ('K5', 'chip_new_at_host_base_minus_host_new'): (-8.88, None, None),
              ('K10', 'chip_new_minus_host_new_at_chip_base'): (-8.02, None, None), ('K10', 'chip_new_at_host_base_minus_host_new'): (-10.58, None, None)}
    for (K, nm), (m_, lo, hi) in stated.items():
        g = cmp_[K][nm]['grid81_recomputed']
        checks.append(check(f'{K} {nm} vs value stated in the task/review (2 dp)', round(g['mean'], 2), m_, 0.005))
        if lo is not None:
            checks.append(check(f'{K} {nm} CI vs stated (2 dp)', round(g['ci95'][0], 2), lo, 0.005))
            checks.append(check(f'{K} {nm} CI upper vs stated (2 dp)', round(g['ci95'][1], 2), hi, 0.005))
    for K, v in (('K5', -2.84), ('K10', -3.33)):
        checks.append(check(f'{K} within-new vs stated (2 dp)', round(cmp_[K]['within_new_chip_minus_host']['recomputed']['mean'], 2), v, 0.005))
    P['S11_exact_vs_grid81'] = dict(label=LABEL + '; ' + ORACLE, pair='chip F (seen) vs binary NCM(aug)',
                                    note='grid81 = registered path (v7_aggregate.score_analyses: 81 offsets linspace(-span, span) of each matrix\'s score range, '
                                         'np.interp on the sorted base curve); exact = complete threshold sweep of this script',
                                    by_K=cmp_,
                                    finding_nan_in_registered=dict(
                                        text='The registered chip_new_at_host_base_minus_host_new (K5 -8.88, K10 -10.58) averages only the repeats in '
                                             'which chip F can reach the NCM(aug) default base accuracy: v7_aggregate.score_analyses takes '
                                             'np.nanmean over repeats, so repeats whose target lies above the chip frontier\'s maximum base '
                                             'accuracy are dropped silently. Counts below (same on the 81-grid and the exact sweep). The '
                                             'chip_new_minus_host_new_at_chip_base direction (K5 -7.81, K10 -8.02) has no undefined repeat.',
                                        K5_nan_repeats=cmp_['K5']['chip_new_at_host_base_minus_host_new']['grid81_recomputed']['nan_repeats_total'],
                                        K10_nan_repeats=cmp_['K10']['chip_new_at_host_base_minus_host_new']['grid81_recomputed']['nan_repeats_total'],
                                        of_repeats=R * len(FOLDS)))

    # default levels from scores vs registered fold vectors
    chip5 = np.array(lvl['F chip']['new0']); ncm5 = np.array(lvl['binary NCM(aug)']['new0'])
    checks.append(check('K5 chip F default new fold vector from scores vs summary primary.chip_new_fold (max abs)',
                        float(np.max(np.abs(chip5 - np.array(S['primary']['chip_new_fold'])))), 0.0, 1e-6))
    checks.append(check('K5 NCM(aug) default new fold vector from scores vs summary primary.host_new_fold (max abs)',
                        float(np.max(np.abs(ncm5 - np.array(S['primary']['host_new_fold'])))), 0.0, 1e-6))

    # ---------------- 2. R5 rho table (ungated)
    a = np.array(S['primary']['chip_new_fold']); b = np.array(S['primary']['host_new_fold'])
    ha_a = np.array(S['primary']['chip_HA_fold']); ha_b = np.array(S['primary']['host_HA_fold'])
    rows = []
    for rho in C['RHO_GRID']:
        sn, sh = va.fset(a, b, c, rho), va.fset(ha_a, ha_b, c, rho); s5 = vc.s5a(b - c, rho0=rho)
        regrow = next(g for g in S['rho']['grid'] if abs(g['rho'] - rho) < 1e-12)
        for fld, mine, theirs in (('new', sn, regrow['new']), ('HA', sh, regrow['HA'])):
            for bnd in ('LB', 'UB'):
                checks.append(check(f'R5 rho={rho} theta_{fld} {bnd} vs summary rho block', mine[bnd], theirs[bnd], 1e-9))
        checks.append(check(f'R5 rho={rho} S5(a) LB vs summary rho block', s5['LB'], regrow['s5a']['LB'], 1e-9))
        rows.append(dict(rho=rho, theta_new=sn, theta_HA=sh, S5a_LB_points=s5['LB'], S5a_holds=s5['holds'],
                         region_gated=vc.region(sn, sh, s5['holds']), region_ungated=ungated_region(sn, sh),
                         set_in_points=dict(LB=sn['LB'] * float(np.mean(b - c)), UB=sn['UB'] * float(np.mean(b - c)))))
    lbf = lambda r: va.fset(a, b, c, r)['LB'] - C['R0']
    be = float(optimize.brentq(lbf, 0.0, 0.125, xtol=1e-10)) if lbf(0.0) > 0 > lbf(0.125) else None
    fine = np.round(np.arange(0, 0.951, 0.001), 3)
    ureg = [ungated_region(va.fset(a, b, c, r), va.fset(ha_a, ha_b, c, r)) for r in fine]
    r0reg = ungated_region(va.fset(a, b, c, C['RHO0']), va.fset(ha_a, ha_b, c, C['RHO0']))
    dn = [float(g) for g, r_ in zip(fine, ureg) if g < C['RHO0'] and r_ != r0reg]
    up = [float(g) for g, r_ in zip(fine, ureg) if g > C['RHO0'] and r_ != r0reg]
    s5_root = (lambda r: vc.s5a(b - c, rho0=r)['LB'] - C['S5A_MIN'])
    checks.append(check('R5 break-even rho (LB_new = 0.80) vs editorial 0.088 (3 dp)', round(be, 3) if be is not None else None, 0.088, 0.0005))
    P['R5_rho_table'] = dict(
        label=LABEL + '; the ungated set is not a registered result under NL (S5(a) fails at every rho)',
        definitions=dict(theta_new='Fieller 95% set of mean_f(chip F new - c) / mean_f(NCM(aug) new - c) at the given rho (v7_common.fieller)',
                         region_ungated='v7_common.region evaluated as if S5(a) held (gate removed); descriptive only',
                         region_gated='registered region (NL whenever S5(a) fails)',
                         break_even_rho_LB_new_eq_r0='rho at which the ungated LB_new equals r0 = 0.80 (closed-form Fieller, brentq root)',
                         break_even_rho_ungated_region_down='largest rho < 0.125 (0.001 grid) at which the ungated region differs from the ungated region at rho0',
                         S5a_never_holds='S5(a) LB at rho = 0 is below 7.5 points, and the LB falls as rho grows, so no rho in [0, 1) opens the gate'),
        rows=rows, ungated_region_at_rho0=r0reg, break_even_rho_LB_new_eq_r0=be,
        break_even_rho_ungated_region_down=dn[-1] if dn else None, break_even_rho_ungated_region_up=up[0] if up else None,
        S5a_LB_at_rho0=vc.s5a(b - c, rho0=0.0)['LB'], S5a_holds_at_any_rho=bool(s5_root(0.0) > 0),
        registered_robust_label=D.get('robust_label'), registered_robust_label_applies_to='region NL only')

    # ---------------- 3. R12 theta by host head
    tree = va.Tree(ROOT)
    chipK = {K: va.single(tree, FOLDS, va.CHIP_F, va.NEW, K) for K in (5, 10)}
    chipHA = va.single(tree, FOLDS, va.CHIP_F, va.HA, 5)
    checks.append(check('R12 chip F K5 new fold vector from JSON vs summary (max abs)', float(np.max(np.abs(chipK[5] - a))), 0.0, 1e-9))
    heads = []
    for hf in ('host_aug', 'host_plain'):
        names = sorted(tree.runs(0, f'host/{hf}.json', 5, 'step', 'acq')[0]['sessions'][-1]['test30'])
        for hd in names:
            hv = va.single(tree, FOLDS, (f'host/{hf}.json', hd), va.NEW, 5)
            hh = va.single(tree, FOLDS, (f'host/{hf}.json', hd), va.HA, 5)
            hb = va.single(tree, FOLDS, (f'host/{hf}.json', hd), va.BASE, 5)
            sn, sh = va.fset(chipK[5], hv, c), va.fset(chipHA, hh, c); s5 = vc.s5a(hv - c)
            variant = 'default' if hd.endswith('_default') else ('tuned (D-TUNE)' if f'{hd}_default' in names else
                                                                  ('frozen variant' if hd == 'slda_frozen' else 'no tuning grid'))
            heads.append(dict(file=hf, head=hd, shots='aug' if hf == 'host_aug' else 'plain', variant=variant,
                              head_new_fold_mean=float(hv.mean()), head_base_fold_mean=float(hb.mean()), head_HA_fold_mean=float(hh.mean()),
                              head_S5a_LB_points=s5['LB'], head_S5a_holds=s5['holds'],
                              theta_new=sn, theta_HA=sh, region_if_gated_by_this_head=vc.region(sn, sh, s5['holds']),
                              chip_minus_head_new=summarize(chipK[5] - hv)))
    for h in heads:
        if h['file'] == 'host_aug' and h['head'] == 'ncm':
            checks.append(check('R12 theta_new(chip vs NCM aug) vs summary primary LB', h['theta_new']['LB'], S['primary']['theta_new']['LB'], 1e-9))
    aug = [h for h in heads if h['file'] == 'host_aug']
    best = max(aug, key=lambda h: h['head_new_fold_mean'])
    # ---------------- AUSUC block (Chao et al. 2016)
    ex = {nm: [float(np.mean(got[f][5]['extra_ausuc'][nm])) for f in FOLDS] for nm, _ in EXTRA_HEADS}
    au = {nm: lvl[nm]['ausuc'] for nm in NAMES} | ex
    comps = [('F_sw', 'F chip')] + [(h, 'F chip') for h in ['continuous NCM(aug)'] + [nm for nm, _ in EXTRA_HEADS]] + \
            [('binary NCM(aug)', nm) for nm in NAMES + [nm for nm, _ in EXTRA_HEADS] if nm != 'binary NCM(aug)']
    P['AUSUC'] = dict(
        label=LABEL + '; AUSUC integrates over all offsets (oracle-free summary of the frontier, but the frontier itself is read on test scores)',
        definition='AUSUC (Chao et al., ECCV 2016): area under the exact seen-unseen curve with base (seen) accuracy on x and new '
                   '(unseen) accuracy on y, both as FRACTIONS in [0, 1], so AUSUC is in [0, 1]; trapezoid over all vertices of the exact '
                   'frontier; per repeat, mean over 30 repeats (fold value), then over folds. Differences are reported in the same unit '
                   '(fraction), with corrected 95% CI (rho0 = 0.125) and fold sign counts. Note: classification is among all 40 classes '
                   'with the offset on the new group, as in Chao et al. (calibrated stacking)',
        K=5, levels_fold_means={nm: float(np.mean(v)) for nm, v in au.items()}, levels_per_fold=au,
        extra_heads={nm: dict(score_key_head=hd, source='host/host_aug_scores.npz') for nm, hd in EXTRA_HEADS},
        comparisons=[dict(earlier=a, later=b, diff=summarize(np.array(au[b]) - np.array(au[a]))) for a, b in comps])

    # ---------------- chip-side trained units and masked == unmasked
    M = [got[f]['masked'] for f in FOLDS]
    tpc = np.array([[r['trained_per_class'] for r in m] for m in M], float)   # (fold, rep, 40)
    new_fold = tpc[:, :, NB:].mean(1)                                       # fold means per new class slot
    checks.append(check('saved F K5 scores equal host recomputation X@W group max from saved weights (all folds, repeats)',
                        float(all(r['scores_equal_saved'] for m in M for r in m)), 1.0, 0.0))
    reg_tp = np.array(S['chip_side']['F_trained_units_per_class_K5'], float)
    checks.append(check('trained units per class (fold means, all 40) vs summary chip_side.F_trained_units_per_class_K5 (max abs)',
                        float(np.max(np.abs(tpc.mean(1) - reg_tp))), 0.0, 1e-9))
    P['chip_side_trained_units'] = dict(
        label=LABEL, case='F, K5 step, final session, test_30; weights and threshold_learning (TL) read from arms/F_weights.npz',
        definition='trained unit = TL > 0; 10 units per class; class score = max over its units (seen readout); masked readout uses trained units only',
        new_class_trained_units=dict(fold_mean_per_new_slot=new_fold.tolist(), mean=float(tpc[:, :, NB:].mean()),
                                     min_over_folds_repeats_classes=int(tpc[:, :, NB:].min()), max_over_folds_repeats_classes=int(tpc[:, :, NB:].max()),
                                     fold_means=new_fold.mean(1).tolist(),
                                     min_fold_mean=float(new_fold.mean(1).min()), max_fold_mean=float(new_fold.mean(1).max())),
        base_class_trained_units=dict(mean=float(tpc[:, :, :NB].mean()), min=int(tpc[:, :, :NB].min()), max=int(tpc[:, :, :NB].max())),
        untrained_attains_class_max=dict(
            cells_untrained_strictly_above_trained=int(sum(r['cells_untrained_strictly_above'] for m in M for r in m)),
            cells_untrained_ties_trained=int(sum(r['cells_untrained_tie'] for m in M for r in m)),
            rows_with_different_argmax_set=int(sum(r['argmax_sets_differ_rows'] for m in M for r in m)),
            repeats_masked_scores_identical=int(sum(r['masked_equals_unmasked'] for m in M for r in m)), of_repeats=R * len(FOLDS),
            classes_without_any_trained_unit=int(sum(r['classes_without_trained'] for m in M for r in m)),
            max_untrained_minus_trained_potential=float(max(r['max_untrained_minus_trained'] for m in M for r in m)),
            conclusion=('untrained units do attain (and exceed) class maxima in many (row, class) cells, so masked and unmasked class '
                        'SCORES differ, but in no row of any repeat does this change the argmax set over the 40 classes; hence masked '
                        'accuracy == unmasked accuracy exactly' if sum(r['argmax_sets_differ_rows'] for m in M for r in m) == 0 else
                        'masked and unmasked argmax sets differ in some rows'),
            definition='cell = (test row, class) of a class that has both trained and untrained units; "strictly above" = the best untrained '
                       'unit potential exceeds every trained unit potential of that class; max_untrained_minus_trained_potential = the '
                       'largest (best untrained - best trained) over all such cells (negative = untrained units never reach the class max)'))

    # ---------------- non-oracle operating point
    P['non_oracle_offset'] = dict(
        computed=False,
        reason='No saved artefact allows it. runs_v7/EOC_f*/host/host_tuning.json (D-TUNE) stores only the hyperparameter grids, '
               'the per-candidate pseudo-HA criterion values and the chosen values for the host heads; it saves no pseudo-split score '
               'matrices and no offset, and neither the chip nor the software rule was run on the pseudo split. The host/ckpt and '
               'arms/ckpt *_s.npz files are per-repeat checkpoints of the test_30 scores (same keys as *_scores.npz), i.e. test data. '
               'An offset chosen without test data would require new computation (re-running heads and the rule on the base-only '
               'pseudo split), which this script does not do.')

    P['R12_theta_by_head'] = dict(
        label=LABEL + '; comparator other than NCM(aug) is not registered; regions per head are descriptive',
        definitions=dict(theta_new='Fieller 95% set (rho0 = 0.125) of mean_f(chip F new - c) / mean_f(head new - c), K5 step test_30, same shots and repeats',
                         head_S5a_LB_points='S5(a)-style one-sided 97.5% lower bound of mean_f(head new - c), corrected SE; > 7.5 would open the gate for that comparator',
                         region_if_gated_by_this_head='v7_common.region with this head as comparator and its own S5(a); descriptive',
                         chip_minus_head_new='chip F new minus head new, paired fold differences, corrected CI, sign counts',
                         variant='tuned = D-TUNE choice; default = literature default; no tuning grid = head without hyperparameters'),
        heads=heads, best_aug_head_by_new=dict(head=best['head'], new=best['head_new_fold_mean'],
                                                chip_minus_best=best['chip_minus_head_new']['mean']),
        chip_F_new_fold_mean=float(chipK[5].mean()))

    # ---------------- 4. S10 K10
    h10 = va.single(tree, FOLDS, va.NCM_AUG, va.NEW, 10)
    cH10 = va.single(tree, FOLDS, va.CHIP_F, va.HA, 10); hH10 = va.single(tree, FOLDS, va.NCM_AUG, va.HA, 10)
    s510 = vc.s5a(h10 - c); sn10 = va.fset(chipK[10], h10, c); sh10 = va.fset(cH10, hH10, c)
    checks.append(check('S10 K10 host S5(a) LB vs editorial 11.50 (2 dp)', round(s510['LB'], 2), 11.50, 0.005))
    checks.append(check('S10 K10 theta_new estimate vs editorial 0.90 (2 dp)', round(sn10['est'], 2), 0.90, 0.005))
    chip10s = np.array([np.mean(got[f][10]['per']['F chip']['new0']) for f in FOLDS])
    checks.append(check('S10 K10 chip F default new from scores vs JSON (max abs)', float(np.max(np.abs(chip10s - chipK[10]))), 0.0, 1e-6))
    P['S10_K10'] = dict(
        label=LABEL + '; K10 is a registered descriptive case, these statistics are post hoc and do not change NL (the gate is K5)',
        host_ncm_aug_new_fold=h10.tolist(), chip_F_new_fold=chipK[10].tolist(), host_S5a=s510, theta_new=sn10, theta_HA=sh10,
        region_if_gated_at_K10=vc.region(sn10, sh10, s510['holds']),
        matched_base=cmp_['K10'], within_new=cmp_['K10']['within_new_chip_minus_host'])

    # ---------------- 5. R13 inputs
    yva = np.load(f'{ROOT}/EOC_f0/feat/f_clite.npz')['yva']
    va_classes = sorted({int(x) for f in FOLDS for x in np.unique(np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz')['yva'])})
    n2b = dict(chip_F=lvl['F chip']['n2b'], ncm_aug=lvl['binary NCM(aug)']['n2b'], ncm_cont_aug=lvl['continuous NCM(aug)']['n2b'],
               F_sw=lvl['F_sw']['n2b'])
    for who, reg_k in (('chip_F', 'chip_F'), ('ncm_aug', 'host_ncm_aug')):
        checks.append(check(f'R13 K5 new->base mass {who} from scores vs summary chip_side (max abs, points; JSON values rounded)',
                            float(np.max(np.abs(np.array(n2b[who]) - np.array(S['chip_side']['new_to_base_mass'][reg_k])))), 0.0, 0.01))
    n2b10 = {nm: [float(np.mean(got[f][10]['per'][nm]['n2b'])) for f in FOLDS] for nm in ('F chip', 'binary NCM(aug)')}
    wn = {K: {nm: [float(np.mean(got[f][K]['per'][nm]['wn'])) for f in FOLDS] for nm in NAMES} for K in (5, 10)}
    jr = S['joint_reference']
    P['R13_inputs'] = dict(
        label=LABEL,
        new_to_base_mass_K5=dict(definition='expected share (tie credit over the argmax set) of new-class test_30 images assigned to a base class, points; fold means',
                                 per_fold=n2b, means={k: float(np.mean(v)) for k, v in n2b.items()},
                                 chip_minus_ncm=summarize(np.array(n2b['chip_F']) - np.array(n2b['ncm_aug'])),
                                 registered=S['chip_side']['new_to_base_mass']),
        new_to_base_mass_K10=dict(per_fold=n2b10, means={k: float(np.mean(v)) for k, v in n2b10.items()}),
        within_new_5way=dict(definition='5-way accuracy of new-class images among the 5 new classes (tie credit), points; fold means',
                             K5={k: float(np.mean(v)) for k, v in wn[5].items()}, K10={k: float(np.mean(v)) for k, v in wn[10].items()},
                             per_fold_K5=wn[5], per_fold_K10=wn[10]),
        joint_reference=dict(source='summary_EOC.json joint_reference (registered §11.9; uses new-class images in training; reference only)',
                             head_mean=jr.get('head_mean'), ncm_binary_mean=jr.get('ncm_binary_mean'),
                             head_all40=jr.get('head_all40'), ncm_binary_all40=jr.get('ncm_binary_all40'), label=jr.get('label')),
        Fva_new_class_level=dict(computed=False, value=None,
                                 reason=f'not computable from saved files: f_clite.npz Fva/yva hold only the base-role classes '
                                        f'(yva class ids over all folds = {va_classes[0]}..{va_classes[-1]}, {len(va_classes)} classes, '
                                        f'{len(yva)} images per fold = 35 x 40); no 15-degree held-out-azimuth images of the 5 new classes '
                                        'were extracted. The new-class 15-degree images that exist (Fnp, the shot pool) are the shot source, '
                                        'not a held-out set. Per instructions it is not computed any other way (no new extraction).'),
        published_benchmark_level=dict(computed=False, reason='literature value; must come from the published PDF (memory rule), not from this script'))

    # ---------------- 6. frontier figure data
    fr = {}
    for nm in FIG_MEMBERS:
        curves = np.array([got[f][5]['fig'][nm] for f in FOLDS]); nanc = np.array([got[f][5]['fig_nan_count'][nm] for f in FOLDS])
        complete = nanc.sum(0) == 0
        qb = np.mean([got[f][5]['figq'][nm]['base'] for f in FOLDS], 0); qn = np.mean([got[f][5]['figq'][nm]['new'] for f in FOLDS], 0)
        fr[nm] = dict(threshold_averaged=dict(base=qb.tolist(), new=qn.tolist(),
                                              default_q_mean=float(np.mean([got[f][5]['figq'][nm]['q0'] for f in FOLDS]))),
                      new_at_base_fold_mean=[float(x) if complete[i] else None for i, x in enumerate(np.nanmean(curves, 0))],
                      n_repeats_undefined=nanc.sum(0).tolist(),
                      default_point=dict(base=float(np.mean(lvl[nm]['base0'])), new=float(np.mean(lvl[nm]['new0'])),
                                         base_per_fold=lvl[nm]['base0'], new_per_fold=lvl[nm]['new0']),
                      maxHA=float(np.mean(lvl[nm]['maxHA'])))
    FR = dict(label=LABEL + '; ' + ORACLE, K=5, base_grid_points=FIG_GRID.tolist(), q_grid=Q_GRID.tolist(),
              definition_threshold_averaged='DRAWN IN THE FIGURE. Per repeat, base and new accuracy (points) on the exact frontier at each '
                         'q of q_grid, q = expected fraction of all 16,000 test_30 rows assigned to the new group (linear interpolation '
                         'between frontier vertices); mean over 30 repeats, then over 8 folds. Defined for every repeat at every q (no NaN). '
                         'default_q_mean = mean q at the default offset 0',
              definition='new_at_base_fold_mean (vertical averaging, the convention of the matched-base statistics): new-class accuracy on the exact offset frontier at each base accuracy of the grid, per repeat; mean over 30 repeats '
                         'then over 8 folds; a grid point is null unless defined for all 240 repeat curves (n_repeats_undefined = 0)',
              chance_points=dict(base=c, new=c, note='40-way chance 2.5 points for base and new accuracy (prediction among all 40 seen classes)'),
              series=fr, members_not_available=NOT_SWEPT)
    va.write_strict(f'{OUT}/frontier.json', FR)

    P['checks'] = checks
    P['n_checks'] = len(checks); P['n_mismatch'] = sum(ch['result'] == 'MISMATCH' for ch in checks)
    P['runtime_s'] = time.time() - t0
    va.write_strict(f'{OUT}/posthoc.json', P)
    P['figure'] = draw(FR)
    va.write_strict(f'{OUT}/posthoc.json', P)
    print(f'{OUT}/posthoc.json\n{OUT}/frontier.json\n{FIG}.pdf\n{FIG}.png\nchecks {P["n_checks"]}, mismatches {P["n_mismatch"]}')


FIG_STYLE = {   # Okabe-Ito palette; line style differs per series as well as colour; (colour, ls, lw, label, marker, ms, face, z)
    'continuous NCM(aug)': ('#000000', (0, (1, 1.2)), 1.2, 'NCM, continuous (approx.)', 's', 5.0, 'white', 4),
    'binary NCM(aug)': ('#0072B2', '-', 1.6, 'NCM, binary', 'o', 5.0, 'white', 4),
    'binary prototype(aug)': ('#56B4E9', (0, (6, 1.5, 1, 1.5)), 0.9, 'binary prototype', 'v', 4.5, 'white', 5),
    'F1_sw': ('#CC79A7', (0, (3, 1, 1, 1, 1, 1)), 0.9, 'rule, 1 neuron/class (F1_sw)', 'P', 5.0, 'white', 4),
    'F chip': ('#D55E00', (0, (5, 2)), 1.6, 'rule, chip (F)', 'D', 6.0, '#D55E00', 6),
    'F_sw': ('#009E73', (0, (3, 1.5, 1, 1.5)), 1.1, 'rule, software (F_sw)', '^', 3.6, '#009E73', 7),
}
FIG_FONT = 'Liberation Sans'          # metric-compatible with Helvetica/Arial (TrueType -> Type 42)
FIG_PT = 8                            # every text element in points at final size
FIG_W_CM, FIG_H_CM = 8.5, 7.6


def draw(FR):
    """Main-text frontier figure (K5): threshold-averaged exact frontiers and mean default operating points (offset 0)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib import font_manager as fm
    if FIG_FONT not in {f.name for f in fm.fontManager.ttflist}:
        raise RuntimeError(f'font {FIG_FONT} not installed')
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'sans-serif', 'font.sans-serif': [FIG_FONT],
                         'font.size': FIG_PT, 'axes.labelsize': FIG_PT, 'legend.fontsize': FIG_PT, 'xtick.labelsize': FIG_PT,
                         'ytick.labelsize': FIG_PT, 'axes.linewidth': 0.6, 'mathtext.fontset': 'custom', 'mathtext.rm': FIG_FONT})
    fig, ax = plt.subplots(figsize=(FIG_W_CM / 2.54, FIG_H_CM / 2.54))
    ch = FR['chance_points']; grey = '#B0B0B0'
    ax.axhline(ch['new'], color=grey, lw=0.8, ls='-', zorder=0)
    ax.axvline(ch['base'], color=grey, lw=0.8, ls='-', zorder=0)
    ax.text(ch['base'] + 0.7, ch['new'] + 0.5, 'chance 2.5% (40-way; grey lines)', color='0.35', ha='left', va='bottom', fontsize=FIG_PT)
    handles = []
    for nm, (col, ls, lw, lab, mk, ms, face, z) in FIG_STYLE.items():
        sr = FR['series'][nm]; ta = sr['threshold_averaged']; dp = sr['default_point']
        ax.plot(ta['base'], ta['new'], color=col, ls=ls, lw=lw, zorder=z - 3)
        ax.plot(dp['base'], dp['new'], marker=mk, ms=ms, mfc=face, mec=col, mew=1.0, ls='none', zorder=z)
        handles.append(Line2D([], [], color=col, ls=ls, lw=lw, marker=mk, ms=ms, mfc=face, mec=col, mew=1.0, label=lab))
    ax.set_xlabel('Base-class accuracy (%)')
    ax.set_ylabel('New-class accuracy (%)')
    ax.set_xlim(0, 45); ax.set_ylim(0, 60)
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.075, 0.115), frameon=False, handlelength=3.0,
              borderaxespad=0.2, labelspacing=0.25, handletextpad=0.5, title='marker: default point (offset 0)',
              title_fontsize=FIG_PT, alignment='left')
    ax.grid(alpha=0.2, lw=0.4)
    fig.tight_layout(pad=0.25)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(f'{FIG}.pdf'); fig.savefig(f'{FIG}.png', dpi=300)
    sizes = sorted({round(t.get_fontsize(), 2) for t in fig.findobj(matplotlib.text.Text) if t.get_text()})
    plt.close(fig)
    return dict(font=FIG_FONT, text_sizes_pt=sizes, width_cm=FIG_W_CM, height_cm=FIG_H_CM, pdf_fonttype=42,
                series=[FIG_STYLE[k][3] for k in FIG_STYLE])


if __name__ == '__main__':
    main()
