"""V8-C prep: rough power for a confirmatory replication of the V7 post hoc contrasts with a smaller fresh test set.
Inputs: V7 per-fold differences (docs/paper/evidence/v7_posthoc_gap/gap.json, review_google/B_sweep.json) or, where only a
CI is saved, the SD backed out of the corrected interval (half-width = t_{.975,7} * s * sqrt(1/8 + rho0/(1-rho0))).
Model: per-fold difference d_f ~ equicorrelated normal (rho = 0.125, as the V7 protocol), marginal SD
  s(n) = sqrt(s_b^2 + s_t^2 * 400/n), where n = test images per type and s_t^2 the test-sampling part at V7's 400/type.
Three variance splits are bracketed: optimistic (s_t = 0), analytic (s_t from a binomial bound, new-class accuracy
contrasts only), pessimistic (s_b = 0: all V7 fold variance is test noise, scaling 400/n).
Test: two-sided 95% Nadeau-Bengio corrected t, df 7 (V7 convention); power = P(CI excludes 0 in the V7 direction).
Also: power if the true effect is half the V7 estimate (winner's curse allowance).
Output: docs/paper/evidence/v8c_prep/power_v8c.json. Run: python3 -P power_v8c.py [n1 n2 ...]"""
import json, sys
import numpy as np

R = '/home/umut/DEV/Radar-Classification'
T7 = 2.364624251592784; RHO = 0.125; NF = 8; K = np.sqrt(1 / NF + RHO / (1 - RHO))


def sd_from_ci(lo, hi):
    return (hi - lo) / 2 / (T7 * K)


def contrasts():
    g = json.load(open(f'{R}/docs/paper/evidence/v7_posthoc_gap/gap.json'))['P2_2']['rows']['ncm']
    b = json.load(open(f'{R}/docs/paper/evidence/review_google/B_sweep.json'))['R2']['gap_at_common_base']['per_fold']
    C = {
        'AUSUC chip - binary NCM (gap.json P2_2)': dict(per_fold=g['chip_minus_head_ausuc']['per_fold'], kind='ausuc'),
        'new-class acc, chip - NCM at chip base (gap.json P2_2)': dict(per_fold=g['chip_minus_head_new_at_chip_base']['per_fold'], kind='acc', p=(0.12, 0.20)),
        'new-class acc, chip - NCM at common base (B_sweep R2)': dict(per_fold=b, kind='acc', p=(0.10, 0.16)),
        'new-class acc, F_sw - binary NCM at common base (Table 4, from CI)': dict(mean=-5.58, sd=sd_from_ci(-6.90, -4.26), kind='acc', p=(0.10, 0.16)),
        'new-class acc, binary prototype - binary NCM at common base (Table 4, from CI)': dict(mean=-1.48, sd=sd_from_ci(-2.43, -0.53), kind='acc', p=(0.14, 0.16)),
        'new-class acc, F_sw - binary prototype at common base (Table 4, from CI)': dict(mean=-4.10, sd=sd_from_ci(-5.17, -3.03), kind='acc', p=(0.10, 0.14)),
    }
    for c in C.values():
        if 'per_fold' in c:
            a = np.array(c['per_fold']); c['mean'] = float(a.mean()); c['sd'] = float(a.std(ddof=1))
    return C


def sim_power(mu, sd, n_sim=200000, seed=(2028, 77)):
    rng = np.random.default_rng(list(seed))
    # equicorrelated: d = mu + sd*(sqrt(rho) z0 + sqrt(1-rho) z_f)
    z0 = rng.standard_normal((n_sim, 1)); zf = rng.standard_normal((n_sim, NF))
    d = mu + sd * (np.sqrt(RHO) * z0 + np.sqrt(1 - RHO) * zf)
    m = d.mean(1); s = d.std(1, ddof=1); hw = T7 * s * K
    if mu < 0:
        return float(np.mean(m + hw < 0)), float(np.median(hw))
    return float(np.mean(m - hw > 0)), float(np.median(hw))


def main():
    ns = [int(x) for x in sys.argv[1:]] or [400, 300, 200, 150, 100, 75, 50, 25]
    out = dict(model=__doc__.split('\n')[2:10], settings=dict(rho=RHO, folds=NF, t_crit=T7, corr_factor=float(K)), contrasts={})
    for name, c in contrasts().items():
        s_obs = c['sd']
        if c['kind'] == 'acc':
            p1, p2 = c['p']
            # upper bound on the per-fold sampling SD of a paired accuracy difference averaged over repeats:
            # Var <= (p1 + p2) / N_new, N_new = 5 new types x 400 images (discordance at most p1 + p2), in points
            st = min(100 * np.sqrt((p1 + p2) / (5 * 400)), s_obs)
        else:
            st = None
        rows = {}
        for n in ns:
            r = {}
            for lab, s_t in (('optimistic_s_t0', 0.0), ('analytic_binomial_bound', st), ('pessimistic_all_test_noise', s_obs)):
                if s_t is None:
                    continue
                s_b2 = max(s_obs ** 2 - s_t ** 2, 0.0)
                sd_n = float(np.sqrt(s_b2 + s_t ** 2 * 400 / n))
                pw, hw = sim_power(c['mean'], sd_n)
                pw_half, _ = sim_power(c['mean'] / 2, sd_n)
                r[lab] = dict(sd_fold=round(sd_n, 3), power=round(pw, 3), power_if_true_effect_half=round(pw_half, 3),
                              median_ci_halfwidth=round(hw, 3))
            rows[str(n)] = r
        out['contrasts'][name] = dict(v7_mean=round(c['mean'], 3), v7_fold_sd=round(s_obs, 3),
                                      test_sd_bound_at_400=None if st is None else round(float(st), 3), by_n_test_per_type=rows)
    json.dump(out, open(f'{R}/docs/paper/evidence/v8c_prep/power_v8c.json', 'w'), indent=1)
    for k, v in out['contrasts'].items():
        print(k, v['v7_mean'], v['v7_fold_sd'], {n: {a: b['power'] for a, b in r.items()} for n, r in v['by_n_test_per_type'].items()})


if __name__ == '__main__':
    main()
