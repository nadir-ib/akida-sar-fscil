"""V7 pre-registered power simulation, regenerated 8 Oct 2026 (FINAL_PLAN A1, A3, A9, A17; c1 PLAN §4.11 as amended
by A15). Only the output file docs/paper/evidence/v7_prereg/power.json is cited. The superseded 6 Oct version of this
script and its output are kept as v7_power_sim_stale_6Oct.py / power_stale_6Oct.json in the same folder.

Design (every row): n = 8 folds, 95% Fieller-type set (v7_common.fieller logic, vectorised), Nadeau-Bengio correction
with rho0 = 0.125, folds simulated equicorrelated with rho_true = rho0 = 0.125 (also in the MDE), r0 = 0.80, c = 2.5,
regions by the v7_common.region map (S5(a) gate -> NL), S5(a) exactly as v7_common.s5a.

Model (the synthesis model of arena/synthesis/endpoint_power_matched.py, A17; SDs converted to marginal sigma = sample SD /
  sqrt(1 - rho0) for the fold components, G5 audit B minor 1), per simulated study and fold f:
  host new   N_h = c + A (1 + h z1)                         h = V6 host fold SD / V6 host level of the endpoint
  chip new   N_c = c + theta (N_h - c) + s_fold z2 + s_within / sqrt(R) e
  host base  B_h = 50 + 6 z3;  chip base B_c = B_h + 0.5 + 1.0 z4  (HA = 2BN/(B+N) of fold means; approximation)
  z1..z4 equicorrelated across folds (rho_true); e independent across folds and of everything else.
  Endpoint level A = A5 * (V6 host level of the endpoint / V6 host level of K5) (A17: levels from V6 ratios).
  V6 components (F - NCM(aug), new class, step, final; runs_v6/atr/EOC_f*/v6) are recomputed here from the V6 JSONs.
s_e scalings (s_fold and s_within both multiplied by): const = 1 (V6 SDs unscaled, as the synthesis scripts),
  sqrt = sqrt(A / A_V6), linear = A / A_V6; plus explicit constant rows (graft from c2): the whole fold-level chip noise
  is one correlated term with SD 1.8 or 2.5 points (no repeat term).
Fold-SD variants: 'V6' (as estimated; for K{5,10} = the optimistic synthesis rows), 'K5_foldSD' (conservative: the
  K5 fold SD carried to the endpoint level with the row's scaling; = endpoint_power_conservative.py after Phase F),
  'upper80' (the one-sided 80% upper bound of the V6 fold SD, chi-square on the between-fold variance).
Common random numbers: one array set from default_rng([2027, 7171]) reused for every row (seed differs from the
synthesis scripts on purpose, test U24). This script prints nothing but the output path.
Usage: v7_power_sim.py [OUT.json] [--nsim N]"""
import os, sys, json, time, math
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc

C = vc.C
args = [a for a in sys.argv[1:]]
NSIM = 100000
if '--nsim' in args:
    i = args.index('--nsim'); NSIM = int(args[i + 1]); del args[i:i + 2]
OUT = args[0] if args else f'{vc.PREREG}/power.json'
N, CH, RHO, R0 = C['N_FOLDS'], C['CHANCE'], C['RHO0'], C['R0']
TC = vc.tcrit(C['LEVEL'], N - 1)
K2 = vc.corr_factor(N, RHO)
V6 = f'{vc.REPO}/runs_v6/atr'
SEED = [2027, 7171]


# ------------------------------------------------------------------ V6 variance components (existing result JSONs only)
def v6_rep_values(f, K):
    c = json.load(open(f'{V6}/EOC_f{f}/v6/F.json')); h = json.load(open(f'{V6}/EOC_f{f}/v6/host_aug.json'))
    cr = {r['rep']: 100 * r['chip']['final']['novel']['tie_random'] for r in c['runs'] if r['K'] == K and r['mode'] == 'step'}
    hr = {r['rep']: 100 * r['ncm']['final']['novel'] for r in h['runs'] if r['K'] == K and r['mode'] == 'step'}
    ks = sorted(cr); assert ks == sorted(hr)
    return np.array([cr[k] for k in ks]), np.array([hr[k] for k in ks])


def v6_components():
    VC = {}
    for name, Ks in (('K5', [5]), ('K10', [10]), ('avg510', [5, 10])):
        D, H = [], []
        for f in range(8):
            cs, hs = zip(*[v6_rep_values(f, K) for K in Ks])
            D.append(np.mean([c - h for c, h in zip(cs, hs)], 0)); H.append(np.mean(hs, 0))
        D, H = np.array(D), np.array(H); Rr = D.shape[1]; fm = D.mean(1)
        w = D.var(1, ddof=1).mean(); b = fm.var(ddof=1); n = len(fm)
        b_up80 = b * (n - 1) / stats.chi2.ppf(0.20, n - 1)
        VC[name] = dict(mean_diff=float(fm.mean()), host_above=float(H.mean() - 10), host_fold_sd=float(H.mean(1).std(ddof=1)),
                        sd_fold=float(np.sqrt(max(b - w / Rr, 0))), sd_within=float(np.sqrt(w)), R_v6=int(Rr),
                        sd_between=float(np.sqrt(b)), sd_fold_upper80=float(np.sqrt(max(b_up80 - w / Rr, 0))))
    return VC


# ------------------------------------------------------------------ vectorised statistics (mirror v7_common; test U24b)
def fieller_vec(a, b):
    tt = TC ** 2 * K2
    ma, mb = a.mean(1), b.mean(1); Saa, Sbb = a.var(1, ddof=1), b.var(1, ddof=1)
    Sab = ((a - ma[:, None]) * (b - mb[:, None])).sum(1) / (N - 1)
    qa = mb ** 2 - tt * Sbb; qb = -2 * (ma * mb - tt * Sab); qc = ma ** 2 - tt * Saa; disc = qb ** 2 - 4 * qa * qc
    bd = qa > 0                                     # v7_common.fieller: qa > 0 -> bounded (disc >= 0 then holds)
    sq = np.sqrt(np.where(bd, np.maximum(disc, 0), 0)); q = np.where(bd, qa, 1.0)
    return np.where(bd, (-qb - sq) / (2 * q), -np.inf), np.where(bd, (-qb + sq) / (2 * q), np.inf), bd


def s5a_vec(b):
    return b.mean(1) - TC * b.std(1, ddof=1) * math.sqrt(K2) > C['S5A_MIN']


def regions_vec(LB, UB, bd, LBh, bdh, gate):
    """Exactly v7_common.region, vectorised. Returns an array of region letters."""
    ha_ok = bdh & (LBh > R0)
    reg = np.full(LB.shape, 'E', dtype='<U2')
    c_ = bd & (UB < R0); b_ = bd & ~c_ & (UB < 1) & (LB > R0) & ha_ok; d_ = bd & ~c_ & (UB < 1) & ~b_
    hi = bd & (UB >= 1); s_ = hi & (LB > 1) & ha_ok; a_ = hi & ~s_ & (LB > R0) & (LB <= 1) & ha_ok
    for m, k in ((c_, 'C'), (b_, 'B'), (d_, 'D'), (s_, 'S'), (a_, 'A')):
        reg[m] = k
    reg[~gate] = 'NL'
    return reg


# ------------------------------------------------------------------ simulation
_g = np.random.default_rng(SEED)
ZC = _g.standard_normal((NSIM, 1, 4)); Z0 = _g.standard_normal((NSIM, N, 4)); EPS = _g.standard_normal((NSIM, N))
Z = math.sqrt(RHO) * ZC + math.sqrt(1 - RHO) * Z0
del ZC, Z0


SD_CONVENTIONS = ('marginal', 'sample')


def noise_sds(VC, endpoint, variant, scaling, A5, conv='marginal'):
    """conv 'marginal' (registered, G5 audit B minor 1): a V6 between-fold sample SD estimates sigma sqrt(1 - rho) under the
    model's own equicorrelation, so the fold component and the host fold SD are divided by sqrt(1 - rho0) (the same rule as
    the aggregate's post-run power). The within-fold (repeat) SD is not affected. conv 'sample': the synthesis scripts'
    convention (SDs used as sigma), kept only to reproduce endpoint_power_*.json (test U24)."""
    k = 1.0 / math.sqrt(1 - RHO) if conv == 'marginal' else 1.0
    v = VC[endpoint]; A = A5 * v['host_above'] / VC['K5']['host_above']; ref = v['host_above']
    if scaling in ('const1.8', 'const2.5'):
        return A, float(scaling[5:]), 0.0, k * v['host_fold_sd'] / ref
    g = {'const': lambda x: 1.0, 'sqrt': math.sqrt, 'linear': lambda x: x}[scaling]
    fac = g(A / ref)
    if variant == 'V6':
        sf = v['sd_fold']
    elif variant == 'K5_foldSD':
        sf = VC['K5']['sd_fold'] * g(v['host_above'] / VC['K5']['host_above'])
    elif variant == 'upper80':
        sf = v['sd_fold_upper80']
    else:
        raise KeyError(variant)
    return A, k * sf * fac, v['sd_within'] * fac, k * v['host_fold_sd'] / ref


def simulate(A, theta, sf, sw, hsd, R, full=True):
    host = CH + A * (1 + hsd * Z[..., 0])
    chip = CH + theta * (host - CH) + sf * Z[..., 1] + (sw / math.sqrt(R)) * EPS
    LB, UB, bd = fieller_vec(chip - CH, host - CH)
    hw = np.where(bd, (UB - LB) / 2, np.nan)
    out = dict(P_NI=float((LB > R0).mean()), P_deficit=float((UB < 1).mean()), P_E=float(((LB <= R0) & (UB >= 1)).mean()),
               P_inferior=float((UB < R0).mean()), P_unbounded=float((~bd).mean()),
               hw_median=float(np.nanmedian(hw)) if bd.any() else float('nan'),
               hw_mean=float(np.nanmean(hw)) if bd.any() else float('nan'),
               hw_median_incl_unbounded=float(np.median(np.where(bd, hw, np.inf))),
               P_hw_gt_030_or_unbounded=float(((hw > C['IMPRECISE_HALF_WIDTH']) | ~bd).mean()))
    if full:
        Bh = 50 + 6 * Z[..., 2]; Bc = Bh + 0.5 + 1.0 * Z[..., 3]
        HAh = 2 * Bh * host / (Bh + host); HAc = 2 * Bc * chip / (Bc + chip)
        LBh, UBh, bdh = fieller_vec(HAc - CH, HAh - CH)
        gate = s5a_vec(host - CH)
        reg = regions_vec(LB, UB, bd, LBh, bdh, gate)
        out.update(P_S5a=float(gate.mean()), P_CNI=float(np.isin(reg, ['S', 'A', 'B']).mean()),
                   P_deficit_gated=float((gate & (UB < 1)).mean()),
                   P_region={k: float((reg == k).mean()) for k in ('S', 'A', 'B', 'C', 'D', 'E', 'NL')})
    return out


def rnd(d):
    if isinstance(d, dict):
        return {k: rnd(v) for k, v in d.items()}
    return round(d, 4) if isinstance(d, float) else d


def main():
    t0 = time.time(); VC = v6_components()
    A5S = (10.0, 12.0, 15.0, 17.5, 20.0, 27.5, 30.0); THETAS = (1.0, 0.9, 0.8, 0.6)
    specs = []
    for endpoint, variant in (('K5', 'V6'), ('K5', 'upper80'), ('avg510', 'V6'), ('avg510', 'K5_foldSD')):
        for scaling in ('const', 'sqrt', 'linear') + (('const1.8', 'const2.5') if (endpoint, variant) == ('K5', 'V6') else ()):
            for A5 in A5S:
                Rs = (30,)
                if variant == 'V6' and A5 in (12.0, 17.5, 27.5) and not scaling.startswith('const1') and not scaling.startswith('const2'):
                    Rs = (10, 20, 30) if endpoint == 'K5' else (20, 30)
                for R in Rs:
                    for th in THETAS:
                        specs.append((endpoint, variant, scaling, A5, R, th))
    rows = []
    for endpoint, variant, scaling, A5, R, th in specs:
        A, sf, sw, hsd = noise_sds(VC, endpoint, variant, scaling, A5)
        r = simulate(A, th, sf, sw, hsd, R)
        rows.append(rnd(dict(endpoint=endpoint, fold_sd_variant=variant, scaling=scaling, A5=A5, A_endpoint=round(A, 3), R=R,
                             theta=th, s_fold=round(sf, 4), s_within=round(sw, 4), host_fold_sd_frac=round(hsd, 4), **r)))

    synth = []                                          # U24: synthesis convention ('sample'), the matched/conservative cells
    for endpoint, variant in (('K5', 'V6'), ('avg510', 'V6'), ('avg510', 'K5_foldSD')):
        for scaling in ('const', 'sqrt', 'linear'):
            for A5 in (12.0, 17.5, 27.5):
                for R in ((20, 30) if variant == 'V6' else (30,)):
                    for th in ((1.0, 0.8) if variant == 'V6' else (1.0,)):
                        A, sf, sw, hsd = noise_sds(VC, endpoint, variant, scaling, A5, conv='sample')
                        r = simulate(A, th, sf, sw, hsd, R, full=False)
                        synth.append(rnd(dict(endpoint=endpoint, fold_sd_variant=variant, scaling=scaling, A5=A5, R=R, theta=th, **r)))

    def find(endpoint, variant, scaling, A5, R, th):
        m = [r for r in rows if (r['endpoint'], r['fold_sd_variant'], r['scaling'], r['A5'], r['R'], r['theta']) ==
             (endpoint, variant, scaling, A5, R, th)]
        assert len(m) == 1, (endpoint, variant, scaling, A5, R, th); return m[0]

    # MDE of the deficit claim (UB < 1, 80% power), rho_true = rho0 = 0.125, common random numbers, bisection on theta
    mde = []
    for endpoint, variant in (('K5', 'V6'), ('avg510', 'V6'), ('avg510', 'K5_foldSD')):
        for scaling in ('const', 'sqrt', 'linear') + (('const1.8', 'const2.5') if endpoint == 'K5' else ()):
            for A5 in (12.0, 17.5, 27.5):
                A, sf, sw, hsd = noise_sds(VC, endpoint, variant, scaling, A5)
                lo, hi = 0.0, 1.0
                for _ in range(22):
                    mid = (lo + hi) / 2
                    p = simulate(A, mid, sf, sw, hsd, 30, full=False)['P_deficit']
                    lo, hi = (mid, hi) if p >= 0.80 else (lo, mid)
                mde.append(rnd(dict(endpoint=endpoint, fold_sd_variant=variant, scaling=scaling, A5=A5, A_endpoint=round(A, 3), R=30,
                                    theta_at_80pct=lo, MDE_points=(1 - lo) * A,
                                    P_deficit_at_theta=simulate(A, lo, sf, sw, hsd, 30, full=False)['P_deficit'])))
    prec = {s: dict(hw_median=find('K5', 'V6', s, 17.5, 30, 1.0)['hw_median'], hw_mean=find('K5', 'V6', s, 17.5, 30, 1.0)['hw_mean'],
                    P_imprecise=find('K5', 'V6', s, 17.5, 30, 1.0)['P_hw_gt_030_or_unbounded'])
            for s in ('const', 'sqrt', 'linear', 'const1.8', 'const2.5')}
    prec_up = {s: find('K5', 'upper80', s, 17.5, 30, 1.0)['hw_median'] for s in ('const', 'sqrt', 'linear')}
    res = dict(
        script='exp/v7_power_sim.py', script_sha256=vc.sha256_file(os.path.abspath(__file__)),
        settings=dict(n_folds=N, n_sim=NSIM, chance=CH, level=C['LEVEL'], t_crit=TC, rho0=RHO, rho_true=RHO, r0=R0,
                      S5A_MIN=C['S5A_MIN'], seed=SEED, common_random_numbers=True, primary_endpoint='K5 (A1)', R_primary=C['R_PRIMARY'],
                      set='95% Fieller-type set {r: |T(r)| <= t_{0.975,7}}, SE(r) = s_d(r) sqrt(1/n + rho0/(1-rho0))',
                      regions='v7_common.region (D-REG); S5(a) gate -> NL; HA set required for S/A/B'),
        assumptions=[
            'Only the fold component is correlated across folds (rho_true = 0.125); the repeat (shot-sampling) noise is independent across folds.',
            'Marginal SDs: V6 between-fold sample SDs (fold component, host fold SD) are divided by sqrt(1 - rho0), because under equicorrelation a sample SD estimates sigma sqrt(1 - rho); the explicit 1.8 / 2.5-point rows are taken as marginal sigma as stated.',
            'The host fold SD is proportional to the host level (fraction taken from V6 for the endpoint), also under the constant s_e model.',
            'Endpoint host levels come from V6 ratios (10-way, 5 base classes, c = 10): A = A5 x (V6 level of endpoint / V6 level of K5).',
            'V6 variance components are those of F - NCM(aug), new class, 1-step, final session, file-random shots, R_v6 = 5; V7 uses acquisition-distinct shots and 35 base classes.',
            'The chip-host difference has the same SD whatever theta (theta enters only through the mean).',
            'Base accuracy 50 +- 6 points (fold SD), chip base = host base + 0.5 +- 1.0; HA is computed from fold means (the V7 estimand averages per-repeat HA within the fold; approximation).',
            'Normal errors; no clipping to [0, 100].',
            "Synthesis-comparable columns (P_NI, P_deficit, P_E, hw_median) ignore the S5(a) gate and HA; P_CNI and P_region apply both.",
            'hw_median and hw_mean are over bounded sets only; hw_median_incl_unbounded counts unbounded sets as infinite.'],
        column_labels=dict(ungated='P_NI, P_deficit, P_E, P_inferior, hw_*: ungated (S5(a) and the HA requirement ignored), comparable with the synthesis files',
                           gated='P_CNI, P_deficit_gated, P_region (incl. region E and NL): S5(a) gate and HA applied (v7_common.region)'),
        sd_convention='marginal: sigma = V6 between-fold sample SD / sqrt(1 - rho0) for the fold component and the host fold SD (G5 audit B minor 1)',
        definitions=dict(P_NI='P(LB_new > r0)', P_deficit='P(UB_new < 1)', P_E='P(LB_new <= r0 and UB_new >= 1), unbounded included',
                         P_inferior='P(UB_new < r0)', P_CNI='P(region in {S, A, B})', P_S5a='P(S5(a) holds)',
                         P_hw_gt_030_or_unbounded="P(abstract must say 'imprecise')",
                         size='theta = 0.8 rows: P_NI is the size of the non-inferiority claim (nominal 0.025)'),
        v6_components=rnd(VC),
        precision_target=dict(note='A3: expected median half-width of the K5 theta set, A5 = 17.5, R = 30, theta = 1; replaces the A3 placeholders (0.11 / 0.17 / 0.27); sqrt is the planning default',
                              A5=17.5, planning_default='sqrt', by_scaling=rnd(prec), upper80_fold_sd_sensitivity=rnd(prec_up)),
        a1_check=rnd({f'{e}_{v}': {s: dict(P_NI_theta1=find(e, v, s, 17.5, 30, 1.0)['P_NI'], P_deficit_theta08=find(e, v, s, 17.5, 30, 0.8)['P_deficit'],
                                           P_E_ungated_theta1=find(e, v, s, 17.5, 30, 1.0)['P_E'],
                                           P_region_E_gated_theta1=find(e, v, s, 17.5, 30, 1.0)['P_region']['E'],
                                           P_region_NL_theta1=find(e, v, s, 17.5, 30, 1.0)['P_region']['NL'],
                                           P_CNI_gated_theta1=find(e, v, s, 17.5, 30, 1.0)['P_CNI'],
                                           hw_median_theta1=find(e, v, s, 17.5, 30, 1.0)['hw_median'])
                                    for s in ('const', 'sqrt', 'linear')}
                      for e, v in (('K5', 'V6'), ('avg510', 'V6'), ('avg510', 'K5_foldSD'))}),
        rows=rows, mde_deficit=mde, synthesis_convention_check=dict(
            note="conv 'sample' (SDs used as sigma, as arena/synthesis/endpoint_power_*.py); reproduces those files (U24); not registered",
            rows=synth), runtime_s=round(time.time() - t0, 1))
    vc.atomic_json(OUT, res)
    print(OUT)


if __name__ == '__main__':
    main()
