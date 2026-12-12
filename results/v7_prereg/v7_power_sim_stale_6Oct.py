"""V7 pre-registered power simulation (FROZEN_PROTOCOL_V7 draft §13, with parent-review amendment P1).

Model (per simulated study, n = 8 folds, chance c = 2.5 points):
  host new   N_h = c + A0 * (1 + 0.3 z1)              (above-chance level A0, fold SD 0.3*A0)
  chip new   N_c = c + theta * (N_h - c) + s_e z2
  host base  B_h = 50 + 6 z3
  chip base  B_c = B_h + 0.5 + 1.0 z4
  HA = 2 B N / (B + N) for host and chip.
  z1..z4 iid N(0,1) across folds (primary); a sensitivity block draws them equicorrelated across folds with rho_true = rho0.

Tests (P1 rule: every directional claim is a one-sided alpha = 0.05 test read off ONE 90% confidence set; no familywise claim):
  d_f(r) = (chip_f - c) - r (host_f - c);  SE(r) = s_d(r) sqrt(1/n + rho0/(1-rho0));  T(r) = mean d(r) / SE(r);  df = n - 1.
  90% Fieller-type set {r : |T(r)| <= t_{0.95,n-1}}, solved in closed form (quadratic in r); unbounded sets give no claim.
  H7.1 : LB_new > r0          H7.2 : LB_HA > r0          C-NI = H7.1 and H7.2
  D7.1 : UB_new < 1           I7.1 : UB_new < r0
  Regions A-E as in §8 (A/B also require H7.2).
  The direct one-sided t tests (T(r0) > t, T(1) < -t, T(r0) < -t) are stored alongside for comparison.
MDE for D7.1 (80% power): deficit (1 - theta) * A0 in points, by bisection on theta with common random numbers.

Common random numbers: one standard-normal array from default_rng([2027, 1313]) (shape NSIM x n x 4) is reused for every row.
Usage: v7_power_sim.py [OUT.json]   (default docs/paper/evidence/v7_prereg/power.json)"""
import os, sys, json, hashlib, time
import numpy as np
from scipy import stats

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/umut/DEV/Radar-Classification/docs/paper/evidence/v7_prereg/power.json'
N, NSIM, C, ALPHA = 8, 40000, 2.5, 0.05
TCRIT = stats.t.ppf(1 - ALPHA, N - 1)
Z0 = np.random.default_rng([2027, 1313]).standard_normal((NSIM, N, 4))
Zc = np.random.default_rng([2027, 1314]).standard_normal((NSIM, 1, 4))   # shared fold component (sensitivity block only)


def fieller(a, b, rho0):
    """90% set for r in mean(a) - r mean(b) = 0 with corrected SE. a, b: (NSIM, n). Returns LB, UB (+-inf if unbounded)."""
    k2 = 1.0 / N + rho0 / (1 - rho0); tt = TCRIT ** 2 * k2
    ma, mb = a.mean(1), b.mean(1)
    Saa, Sbb = a.var(1, ddof=1), b.var(1, ddof=1)
    Sab = ((a - ma[:, None]) * (b - mb[:, None])).sum(1) / (N - 1)
    qa = mb ** 2 - tt * Sbb; qb = -2 * (ma * mb - tt * Sab); qc = ma ** 2 - tt * Saa
    disc = qb ** 2 - 4 * qa * qc
    bounded = (qa > 0) & (disc >= 0)
    sq = np.sqrt(np.where(bounded, disc, 0.0)); qa_ = np.where(bounded, qa, 1.0)
    LB = np.where(bounded, (-qb - sq) / (2 * qa_), -np.inf); UB = np.where(bounded, (-qb + sq) / (2 * qa_), np.inf)
    return LB, UB, bounded


def tstat(a, b, r, rho0):
    d = a - r * b; return d.mean(1) / (d.std(1, ddof=1) * np.sqrt(1.0 / N + rho0 / (1 - rho0)))


def simulate(A0, se, theta, rho0, r0, rho_true=0.0):
    Z = Z0 if rho_true == 0 else np.sqrt(rho_true) * Zc + np.sqrt(1 - rho_true) * Z0
    Nh = C + A0 * (1 + 0.3 * Z[..., 0]); Nc = C + theta * (Nh - C) + se * Z[..., 1]
    Bh = 50 + 6 * Z[..., 2]; Bc = Bh + 0.5 + 1.0 * Z[..., 3]
    HAh = 2 * Bh * Nh / (Bh + Nh); HAc = 2 * Bc * Nc / (Bc + Nc)
    an, bn = Nc - C, Nh - C; ah, bh = HAc - C, HAh - C
    LBn, UBn, bdn = fieller(an, bn, rho0); LBh, UBh, bdh = fieller(ah, bh, rho0)
    h71 = LBn > r0; h72 = LBh > r0; cni = h71 & h72; d71 = UBn < 1; i71 = UBn < r0
    reg = {'A': cni & (UBn >= 1), 'B': cni & (UBn < 1), 'C': UBn < r0,
           'D': ~cni & ~(UBn < r0) & (UBn < 1), 'E': ~cni & (UBn >= 1)}
    T0n, T0h, T1n = tstat(an, bn, r0, rho0), tstat(ah, bh, r0, rho0), tstat(an, bn, 1.0, rho0)
    m = lambda x: round(float(np.mean(x)), 4)
    return {'A0': A0, 's_e': round(se, 3), 'theta': theta, 'rho0': rho0, 'r0': r0, 'rho_true_in_data': rho_true,
            'P_H7.1': m(h71), 'P_H7.2': m(h72), 'P_C-NI': m(cni), 'P_D7.1': m(d71), 'P_I7.1': m(i71),
            'P_H7.1_or_I7.1': m(h71 | i71),
            'P_region': {k: m(v) for k, v in reg.items()},
            'P_set_unbounded_new': m(~bdn), 'P_set_unbounded_HA': m(~bdh),
            'ttest_P_H7.1': m(T0n > TCRIT), 'ttest_P_H7.2': m(T0h > TCRIT), 'ttest_P_D7.1': m(T1n < -TCRIT), 'ttest_P_I7.1': m(T0n < -TCRIT),
            'mean_host_new': round(float(Nh.mean()), 2), 'mean_chip_new': round(float(Nc.mean()), 2)}


def mde_d71(A0, se, rho0, target=0.8):
    lo, hi = 0.0, 1.0   # theta: hi -> no deficit (power ~alpha), lo -> large deficit
    for _ in range(30):
        mid = (lo + hi) / 2
        p = simulate(A0, se, mid, rho0, 0.8)['P_D7.1']
        lo, hi = (mid, hi) if p >= target else (lo, mid)
    th = lo; return {'A0': A0, 's_e': round(se, 3), 'rho0': rho0, 'theta_at_80pct': round(th, 4), 'MDE_points': round((1 - th) * A0, 2),
                     'P_D7.1_at_theta': simulate(A0, se, th, rho0, 0.8)['P_D7.1']}


t_start = time.time()
DRAFT_ROWS = [(15, 3, 1.0), (15, 3, 0.58), (20, 3, 1.0), (20, 3, 0.9), (20, 3, 0.58), (30, 4, 1.0)]
SIZE_ROWS = [(15, 3, 0.8), (20, 3, 0.8), (30, 4, 0.8)]   # theta = r0: size of H7.1 / I7.1 at the boundary (P1)
lin = lambda A0: 1.82 * A0 / 6.9                          # s_e scaled linearly from V6 (1.82 at A0 = 6.9)
LIN_ROWS = [(A0, lin(A0), th) for A0 in (15, 20, 30) for th in (1.0, 0.9, 0.58)]
res = {'script': 'exp/v7_power_sim.py', 'script_sha256': hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
       'settings': {'n_folds': N, 'n_sim': NSIM, 'chance': C, 'alpha_one_sided': ALPHA, 't_crit': float(TCRIT),
                    'confidence_set': '90% Fieller-type, corrected SE (Nadeau-Bengio, rho0), df n-1',
                    'decision_rule': 'P1: each directional claim = one-sided 0.05 test read off one 90% set; no FWER claim over {C-NI, D7.1, I7.1}',
                    'seeds': {'Z': [2027, 1313], 'Z_shared_fold_component': [2027, 1314]}, 'common_random_numbers': True,
                    'model': 'host new = c + A0(1+0.3 z); chip new = c + theta(host-c) + s_e z; host base 50 +- 6; chip base host + 0.5 +- 1.0'},
       'primary': {'rho0': 0.10, 'r0': 0.80}, 'tables': {}}
for name, rho0, r0 in (('rho0.10_r0.80', 0.10, 0.80), ('rho0.05_r0.80', 0.05, 0.80), ('rho0.10_r0.90', 0.10, 0.90)):
    rows = [simulate(A0, se, th, rho0, r0) for A0, se, th in DRAFT_ROWS]
    rows += [simulate(A0, se, r0, rho0, r0) for A0, se, _ in SIZE_ROWS]
    res['tables'][name] = {'draft_rows_and_boundary': rows,
                           'se_linear_scaling_rows': [simulate(A0, se, th, rho0, r0) for A0, se, th in LIN_ROWS]}
    print(name, flush=True)
    for x in rows: print('  ', x['A0'], x['s_e'], x['theta'], '| H7.1', x['P_H7.1'], 'H7.2', x['P_H7.2'], 'C-NI', x['P_C-NI'], 'D7.1', x['P_D7.1'], 'I7.1', x['P_I7.1'], flush=True)
res['tables']['sensitivity_rho_true_0.10_in_data'] = [simulate(A0, se, th, 0.10, 0.80, rho_true=0.10) for A0, se, th in DRAFT_ROWS + SIZE_ROWS]
res['mde_D7.1'] = [mde_d71(A0, se, rho0) for rho0 in (0.10, 0.05) for A0, se in ((20, 2), (20, 3), (15, 3), (30, 4), (20, lin(20)))]
for x in res['mde_D7.1']: print('MDE', x, flush=True)
res['runtime_s'] = round(time.time() - t_start, 1)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
tmp = OUT + '.tmp'; json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, OUT)
print('wrote', OUT)
