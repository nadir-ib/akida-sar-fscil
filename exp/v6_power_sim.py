"""Methods v2 kanit: V6 birincil karar kuralinin guc simulasyonu (FROZEN_PROTOCOL_V6 §6; exp/v6_aggregate.py:58-69 ile ayni kural).
Kural (RULE_A, protokol ve v6_aggregate ile ayni): her hipotez icin eşli farklar (n=8) uzerinde tek yonlu t(7) p;
IUT hipotezinde p = bilesen p'lerinin buyugu; Holm alpha=.05 yalniz p'ler uzerinde; SONRA ek kosul: her bilesende >=7/8 kat pozitif.
Karsilastirma icin: RULE_B = 7/8 Holm'dan ONCE kapi (gecemeyen hipotez p=1 sayilir), RULE_T = yalniz t+Holm (7/8 yok).
Farklar ~ N(dz,1) iid, katmanlar ve hipotezler bagimsiz (IUT bilesenleri icin rho ayrica). 200000 tekrar, seed 20261003.
Cikti: docs/paper/evidence/methods_v2/v6_power_sim.json"""
import json, numpy as np
from scipy import stats
R = '/home/umut/DEV/Radar-Classification'
N, ALPHA, NEED, REPS, SEED = 8, 0.05, 7, 200_000, 20261003


TWO_SIDED = False                              # yalniz plan tablosunun yeniden kurulumu icin True


def comp(rng, dz, rho=None, base=None):
    """bir bilesen: (p, n_pos). rho verilirse base ile korelasyonlu."""
    z = rng.standard_normal((REPS, N))
    if rho is not None: z = rho * base + np.sqrt(1 - rho ** 2) * z
    d = dz + z
    t = d.mean(1) / (d.std(1, ddof=1) / np.sqrt(N))
    p = 2 * stats.t.sf(np.abs(t), N - 1) if TWO_SIDED else stats.t.sf(t, N - 1)
    return p, (d > 0).sum(1), z


def hyp(rng, dz, iut=False, rho=0.0):
    p1, k1, z1 = comp(rng, dz)
    if not iut: return p1, k1 >= NEED
    p2, k2, _ = comp(rng, dz, rho, z1)
    return np.maximum(p1, p2), (k1 >= NEED) & (k2 >= NEED)


def holm(P):                                   # P: (REPS, m) -> bool (REPS, m)
    m = P.shape[1]; order = np.argsort(P, 1); Ps = np.take_along_axis(P, order, 1)
    ok = np.cumprod(Ps <= ALPHA / (m - np.arange(m)), 1).astype(bool)
    rej = np.zeros_like(ok); np.put_along_axis(rej, order, ok, 1); return rej


def power(dz, m, scen, target_iut=False, rho=0.0, seed=SEED):
    rng = np.random.default_rng(seed)
    H = [hyp(rng, dz, target_iut, rho)] + [hyp(rng, dz if scen == 'all' else 0.0) for _ in range(m - 1)]
    P = np.stack([h[0] for h in H], 1); G = np.stack([h[1] for h in H], 1)
    rA = holm(P)[:, 0] & G[:, 0]
    rB = holm(np.where(G, P, 1.0))[:, 0] & G[:, 0]
    rT = holm(P)[:, 0]
    # FWER under global null for rule A (any rejection)
    return dict(rule_A=round(float(rA.mean()), 4), rule_B_gate_first=round(float(rB.mean()), 4), rule_T_no_7of8=round(float(rT.mean()), 4))


DZ = 1.13
out = {'settings': dict(n=N, alpha=ALPHA, need_pos=NEED, reps=REPS, seed=SEED, dz=DZ, model='diffs ~ N(dz,1) iid'),
       'rule_A_definition': 'Holm on one-sided t(7) p of every family member, then target also needs >=7/8 folds positive (FROZEN_PROTOCOL_V6 §6; v6_aggregate.py:63-69)',
       'simple_target': {}, 'iut_target': {}}
for m in (1, 2, 3, 4):
    for scen in (('all',) if m == 1 else ('all', 'others_null')):
        out['simple_target'][f'm{m}_{scen}'] = power(DZ, m, scen)
for rho in (0.0, 0.5):
    for m in (1, 2, 3):
        for scen in (('all',) if m == 1 else ('all', 'others_null')):
            out['iut_target'][f'rho{rho}_m{m}_{scen}'] = power(DZ, m, scen, True, rho)
# analitik kontroller (m=1)
ncp = DZ * np.sqrt(N); tc = stats.t.isf(ALPHA, N - 1); q = stats.norm.cdf(DZ)
out['analytic_m1'] = dict(t_power=round(float(stats.nct.sf(tc, N - 1, ncp)), 4),
                          p_ge7of8=round(float(q ** 8 + 8 * q ** 7 * (1 - q)), 4))
# FWER kontrolu: tum hipotezler null, m=3
out['fwer_global_null_m3_ruleA_any'] = None
rng = np.random.default_rng(SEED + 1)
H = [hyp(rng, 0.0) for _ in range(3)]
P = np.stack([h[0] for h in H], 1); G = np.stack([h[1] for h in H], 1)
out['fwer_global_null_m3_ruleA_any'] = round(float((holm(P) & G).any(1).mean()), 4)
out['p_ge7of8_under_null'] = round(float(stats.binom.sf(6, 8, 0.5)), 4)
# dz D2'den: EOC +1.86, %95 GA [-0.19, +3.91], n=5 (t(4))
mean, lo, hi, n = 1.86, -0.19, 3.91, 5
sd = (hi - lo) / 2 / stats.t.isf(0.025, n - 1) * np.sqrt(n)
s = json.load(open(f'{R}/docs/paper/evidence/atrnet_clite/summary.json'))['EOC']
d = np.array([r['new'] - r['old'] for r in s['rows']]) * 100
out['dz_from_D2'] = dict(from_CI=dict(mean=mean, sd=round(float(sd), 4), dz=round(float(mean / sd), 4)),
                         from_rows=dict(diffs_pp=d.round(3).tolist(), mean=round(float(d.mean()), 4), sd=round(float(d.std(ddof=1)), 4),
                                        dz=round(float(d.mean() / d.std(ddof=1)), 4)),
                         source='docs/paper/evidence/atrnet_clite/summary.json EOC rows (new-old)')
out['plan_table_PLAN_V3_ARENA_117_124'] = {'m1': 0.68, 'm3': 0.54, 'm4': 0.49, 'note': 'plan columns are m=1, m=3, m=4 (no m=2 column); FROZEN_PROTOCOL_V6 §6 quotes ~0.6 for m=2'}
out['auditor_resim'] = {'m1': 0.71, 'm3_all_true': 0.70, 'm3_others_null': 0.65}
# plan tablosunun yeniden kurulumu: AYNI kural ama IKI yonlu t p (alpha/m'ye karsi)
TWO_SIDED = True
out['plan_reconstruction_two_sided'] = {f'm{m}_{sc}': power(DZ, m, sc)['rule_A'] for m in (1, 2, 3, 4) for sc in (('all',) if m == 1 else ('all', 'others_null'))}
out['plan_reconstruction_note'] = ('PLAN_V3_ARENA table (0.68/0.54/0.49 at m=1/3/4) is reproduced by the 7/8 rule with a TWO-sided t(7) p '
                                   'and the other family members null; the frozen rule is one-sided, so the plan table understates power.')
TWO_SIDED = False
json.dump(out, open(f'{R}/docs/paper/evidence/methods_v2/v6_power_sim.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
