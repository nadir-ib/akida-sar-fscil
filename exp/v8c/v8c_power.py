"""V8-C power for the protocol table (ADDENDUM_V8C.md section 6). Host only; reads saved V7 aggregates, no test image.

Extends docs/paper/evidence/v8c_prep/scripts/power_v8c.py (imported unchanged: sd_from_ci, contrasts, RHO, NF, K):
  * one-sided level alpha (the V8-C Holm family uses one-sided p values; Holm levels 0.025/m for m = 1..4: 0.025, 0.0125, 0.00833, 0.00625);
  * TOST equivalence power (both one-sided tests at alpha, i.e. the (1 - 2 alpha) corrected interval inside +-delta);
  * the K = 10 gate (one-sided 97.5% lower bound of mean(NCM new - chance) > 7.5, V7 S5(a));
  * a seed allowance: V8-C averages two fine-tune seeds per fold; if the seed variance of a fold value equals half of
    the V7 fold variance, the fold variance grows by a factor 1 + 0.5/2 = 1.25 (V7 had one seed, so its SD holds none).
Variance model (as power_v8c.py): s(n)^2 = s_b^2 + s_t^2 * 400/n, n = harmonic-mean test images per type.
Brackets: optimistic (s_t = 0), analytic (binomial bound on s_t; accuracy contrasts and the gate), pessimistic (all V7
fold variance is test noise). Planned n = 116 = harmonic mean of min(n_type, 176) after the near-duplicate exclusion.
Run: python3 -P exp/v8c/v8c_power.py  -> docs/paper/evidence/v8c/power_v8c_confirm.json"""
import json, sys, os
import numpy as np
from scipy import stats

R = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{R}/docs/paper/evidence/v8c_prep/scripts')
import power_v8c as pv            # noqa: E402  (unchanged audit script; main() is not called)

RHO, NF, KF = pv.RHO, pv.NF, pv.K
NS = (176, 134, 116, 100, 73)
N_PLAN = 116
SEED_FACTOR = 1.25
NSIM = 200000
OUT = f'{R}/docs/paper/evidence/v8c/power_v8c_confirm.json'


def draws(mu, sd, seed):
    rng = np.random.default_rng(list(seed))
    z0 = rng.standard_normal((NSIM, 1)); zf = rng.standard_normal((NSIM, NF))
    d = mu + sd * (np.sqrt(RHO) * z0 + np.sqrt(1 - RHO) * zf)
    return d.mean(1), d.std(1, ddof=1) * KF


def p_direction(mu, sd, alpha, seed=(2028, 1)):
    """P(one-sided corrected t rejects H0: d >= 0 (mu < 0) or d <= 0 (mu > 0)) at level alpha."""
    m, se = draws(mu, sd, seed); tc = stats.t.ppf(1 - alpha, NF - 1)
    return float(np.mean(m + tc * se < 0)) if mu < 0 else float(np.mean(m - tc * se > 0))


def p_tost(mu, sd, delta, alpha, seed=(2028, 2)):
    m, se = draws(mu, sd, seed); tc = stats.t.ppf(1 - alpha, NF - 1)
    return float(np.mean((m - tc * se > -delta) & (m + tc * se < delta)))


def p_gate(mu, sd, thr=7.5, seed=(2028, 3)):
    m, se = draws(mu, sd, seed); tc = stats.t.ppf(0.975, NF - 1)
    return float(np.mean(m - tc * se > thr))


def sd_n(s_obs, s_t, n):
    return float(np.sqrt(max(s_obs ** 2 - s_t ** 2, 0.0) + s_t ** 2 * 400 / n))


def main():
    gap = json.load(open(f'{R}/docs/paper/evidence/v7_posthoc_gap/gap.json'))['P2_2']['rows']['ncm']
    k10 = json.load(open(f'{R}/docs/paper/evidence/v7_posthoc/posthoc.json'))['S10_K10']
    C = pv.contrasts()                       # audit's contrasts: means, SDs and binomial p's
    rows = {
        'H1 AUSUC chip F - binary NCM': dict(kind='dir', mu=-1.833, sd=float(np.std(gap['chip_minus_head_ausuc']['per_fold'], ddof=1)), p=None),
        'H6 new acc at chip base, chip F - binary NCM (exact sweep)': dict(kind='dir', mu=C['new-class acc, chip - NCM at chip base (gap.json P2_2)']['mean'],
                                                                       sd=C['new-class acc, chip - NCM at chip base (gap.json P2_2)']['sd'], p=(0.12, 0.20)),
        'H3 new acc at common base, F_sw - binary prototype': dict(kind='dir', mu=-4.10, sd=pv.sd_from_ci(-5.17, -3.03), p=(0.10, 0.14)),
        'H2 AUSUC binary NCM - continuous NCM (TOST +-0.5)': dict(kind='tost', mu=0.11, sd=pv.sd_from_ci(-0.25, 0.47), delta=0.5, p=None),
        'H4 AUSUC chip F - F_sw (TOST +-0.3)': dict(kind='tost', mu=-0.03, sd=pv.sd_from_ci(-0.16, 0.09), delta=0.3, p=None),
        'D new acc at common base, chip F - binary NCM (descriptive)': dict(kind='dir', mu=C['new-class acc, chip - NCM at common base (B_sweep R2)']['mean'],
                                                                          sd=C['new-class acc, chip - NCM at common base (B_sweep R2)']['sd'], p=(0.10, 0.16)),
        'D new acc at common base, F_sw - binary NCM (descriptive)': dict(kind='dir', mu=C['new-class acc, F_sw - binary NCM at common base (Table 4, from CI)']['mean'],
                                                                         sd=C['new-class acc, F_sw - binary NCM at common base (Table 4, from CI)']['sd'], p=(0.10, 0.16)),
        'D new acc at common base, binary prototype - binary NCM (descriptive)': dict(kind='dir', mu=-1.48, sd=pv.sd_from_ci(-2.43, -0.53), p=(0.14, 0.16)),
    }
    d1 = np.array(json.load(open(f'{R}/docs/paper/evidence/v7_posthoc_p3/p3.json'))['P3_1']['primary']['Delta1']['per_fold'])
    rows['H7 AUSUC F_sep_sw - same-W binary prototype (P3-1 Delta1)'] = dict(kind='dir', mu=float(d1.mean()), sd=float(d1.std(ddof=1)), p=None)
    ncm10 = np.array(k10['host_ncm_aug_new_fold']) - 2.5
    gate = dict(kind='gate', mu=float(ncm10.mean()), sd=float(ncm10.std(ddof=1)), p=(float(np.mean(k10['host_ncm_aug_new_fold'])) / 100,))
    out = dict(doc=__doc__, settings=dict(rho=RHO, folds=NF, n_plan=N_PLAN, seed_factor=SEED_FACTOR, nsim=NSIM,
                                          alphas_one_sided=[0.025, 0.0125, 0.025 / 3, 0.00625]), rows={})
    for name, c in list(rows.items()) + [('H5 K = 10 gate: LB97.5 of mean(NCM new) - 2.5 > 7.5', gate)]:
        s_obs = c['sd']
        if c['kind'] == 'gate':
            p = c['p'][0]; s_t = min(100 * np.sqrt(p * (1 - p) / (5 * 400)), s_obs)
        elif c['p'] is not None:
            s_t = min(100 * np.sqrt(sum(c['p']) / (5 * 400)), s_obs)
        else:
            s_t = None
        res = dict(v7_mean=round(c['mu'], 3), v7_fold_sd=round(s_obs, 3), s_t_bound_at_400=None if s_t is None else round(float(s_t), 3), by_n={})
        for n in NS:
            r = {}
            brackets = [('optimistic', 0.0)] + ([('analytic', s_t)] if s_t is not None else []) + [('pessimistic', s_obs)]
            for lab, st in brackets:
                for seedlab, fac in (('', 1.0), ('+seed', SEED_FACTOR)):
                    sd = sd_n(s_obs, st, n) * np.sqrt(fac)
                    if c['kind'] == 'dir':
                        v = {f'a{a:.5g}': round(p_direction(c['mu'], sd, a), 3) for a in (0.025, 0.0125, 0.025 / 3, 0.00625)}
                        v['half_effect_a0.00833'] = round(p_direction(c['mu'] / 2, sd, 0.025 / 3), 3)
                    elif c['kind'] == 'tost':
                        v = {f'a{a:.5g}': round(p_tost(c['mu'], sd, c['delta'], a), 3) for a in (0.025, 0.0125, 0.025 / 3)}
                    else:
                        v = {'gate': round(p_gate(c['mu'], sd), 3), 'gate_half_margin': round(p_gate(7.5 + (c['mu'] - 7.5) / 2, sd), 3)}
                    v['sd_fold'] = round(sd, 3)
                    r[lab + seedlab] = v
            res['by_n'][str(n)] = r
        out['rows'][name] = res
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=1)
    for name, res in out['rows'].items():
        r = res['by_n'][str(N_PLAN)]
        print(name, res['v7_mean'], res['v7_fold_sd'])
        for lab, v in r.items():
            print('   ', lab.ljust(20), v)


if __name__ == '__main__':
    main()
