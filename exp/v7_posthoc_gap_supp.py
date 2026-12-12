"""POST HOC (DEV-008, added after the claim audit AUDIT_claims_gap.md of 13 Nov 2026): quantities the audit asked to be put into
an artefact before they are printed. Reads only saved V7 artefacts and gap.json; writes evidence/v7_posthoc_gap/gap_supp.json.
 (a) The registered A5 'systematic HW-SW difference' criterion (FROZEN_PROTOCOL_V7 §10: corrected CI excludes 0 and |mean_f(HW-SW)|
     exceeds mean_f|F_sw - F_sw_alt| and mean_f|F_sw - F_sw_eps|, new-class points) evaluated post hoc at K = 1, 5, 10 for every
     registered chip/software pair. The yardsticks exist only for F_sw (F_sw_alt, F_sw_eps); they are applied to F1 and C10 as well.
 (b) P2-7 transfer contrast: (maxHA - HA)_chip - (maxHA - HA)_ncm per fold, and maxHA chip - ncm (Nadeau-Bengio rho0 = 0.125).
 (c) Five-session Avg.HA chip - F_sw (copied from gap.json P2_8)."""
import json, sys, numpy as np
from scipy import stats
RUNS = 'runs_v7'; GP = 'docs/paper/evidence/v7_posthoc_gap'
G = json.load(open(f'{GP}/gap.json'))

def nb(v):
    v = np.asarray(v, float); n = len(v); m = v.mean(); h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) * np.sqrt(1 / n + .125 / .875)
    return dict(mean=float(m), ci95=[float(m - h), float(m + h)], per_fold=v.tolist(), n_neg=int((v < 0).sum()), n_pos=int((v > 0).sum()))

def fold_new(f, arm, K):
    d = json.load(open(f'{RUNS}/EOC_f{f}/arms/{arm}.json'))
    v = [r['sessions'][-1]['test30']['seen']['new']['exp'] for r in d['runs'] if r['K'] == K and r['mode'] == 'step']
    return 100 * float(np.mean(v))

out = dict(label='POST HOC (DEV-008, after the claim audit)', A5={}, transfer={}, five_session={})
for K in (1, 5, 10):
    alt = float(np.mean([abs(fold_new(f, 'F_sw', K) - fold_new(f, 'F_sw_alt', K)) for f in range(8)]))
    eps = float(np.mean([abs(fold_new(f, 'F_sw', K) - fold_new(f, 'F_sw_eps', K)) for f in range(8)]))
    for pair in ('F-F_sw', 'F1-F1_sw', 'C10-C10_sw'):
        r = G['P2_1']['rows'][f'{pair}|K{K}']['new']
        ex = not (r['ci95'][0] <= 0 <= r['ci95'][1])
        out['A5'][f'{pair}|K{K}'] = dict(mean=r['mean'], ci95=r['ci95'], ref_alt_mean_abs=alt, ref_eps_mean_abs=eps,
                                        ci_excludes_0=ex, criterion_met=bool(ex and abs(r['mean']) > alt and abs(r['mean']) > eps),
                                        note='registered for F at K = 5 only; F_sw yardsticks reused for F1 and C10')
    # reproduction: K5 eps equals registered 0.0164
    if K == 5: assert abs(eps - G['P2_6']['F_sw_eps']) < 1e-9, (eps, G['P2_6']['F_sw_eps'])
L = G['P2_7']['levels']
out['transfer']['gap_chip_minus_gap_ncm'] = nb(np.array(L['chip']['gap']['per_fold']) - np.array(L['ncm']['gap']['per_fold']))
out['transfer']['maxHA_chip_minus_ncm'] = nb(np.array(L['chip']['maxHA']['per_fold']) - np.array(L['ncm']['maxHA']['per_fold']))
out['five_session']['AvgHA_chip_minus_F_sw'] = {k: v for k, v in G['P2_8']['ATRNet_STAR_K5_seq']['chip-F_sw']['AvgHA'].items()}
json.dump(out, open(f'{GP}/gap_supp.json', 'w'), indent=1)
for k, v in out['A5'].items():
    print(k, round(v['mean'], 3), np.round(v['ci95'], 3), 'alt', round(v['ref_alt_mean_abs'], 3), 'eps', round(v['ref_eps_mean_abs'], 4), 'MET' if v['criterion_met'] else '-')
for k, v in out['transfer'].items(): print(k, round(v['mean'], 2), np.round(v['ci95'], 2))
a = out['five_session']['AvgHA_chip_minus_F_sw']; print('AvgHA chip-F_sw', round(a['mean'], 2), np.round(a['ci95'], 2))
