"""Compare vp_rest_result.json with gap.json element by element. Usage: python3 vp_rest_compare.py [result.json]"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vp_rest import nb_ci, HEADS
D = os.path.dirname(os.path.abspath(__file__)); GD = os.path.dirname(D)
V = json.load(open(sys.argv[1] if len(sys.argv) > 1 else f'{D}/vp_rest_result.json')); G = json.load(open(f'{GD}/gap.json'))
F = [V['folds'][str(f)] for f in range(8)]; n = mm = 0; LOG = []
def cmp(name, got, ref, tol=1e-9, show=False):
    global n, mm
    n += 1; ok = (got is None and ref is None) or (got is not None and ref is not None and abs(got - ref) <= tol); mm += (not ok)
    if not ok or show: LOG.append(f"{'MATCH' if ok else 'MISMATCH'} | {name} | {got} | {ref}")
# P2-2
chipA = np.array([x['ausuc']['chip'] for x in F]); ncmA = np.array([x['ausuc']['ncm'] for x in F])
print('own-vs-helper AUSUC max dev (rep 0, 21 matrices x 8 folds):', max(x['ausuc_xchk_maxdev'] for x in F))
R2 = G['P2_2']['rows']
for h in HEADS:
    A = np.array([x['ausuc'][h] for x in F])
    cmp(f'P2-2 AUSUC {h}', A.mean(), R2[h]['ausuc'], show=True)
    for lab, s, ref in ((f'{h}-ncm', nb_ci(A - ncmA), R2[h]['minus_ncm']), (f'chip-{h} AUSUC', nb_ci(chipA - A), R2[h]['chip_minus_head_ausuc']),
                        (f'chip-{h} new@chipbase', nb_ci([x['nab'][h][0] for x in F]), R2[h]['chip_minus_head_new_at_chip_base'])):
        if h == 'ncm' and lab == 'ncm-ncm': continue
        cmp(f'P2-2 {lab} mean', s['mean'], ref['mean'], show=True); cmp(f'P2-2 {lab} lo', s['lo'], ref['ci95'][0]); cmp(f'P2-2 {lab} hi', s['hi'], ref['ci95'][1])
        cmp(f'P2-2 {lab} neg', s['neg'], ref['n_neg'], 0); cmp(f'P2-2 {lab} pos', s['pos'], ref['n_pos'], 0)
    cmp(f'P2-2 NaN reps {h}', sum(x['nab'][h][1] for x in F), 0, 0)
cmp('P2-2 AUSUC chip', chipA.mean(), R2['chip (F)']['ausuc'], show=True)
best = max(HEADS, key=lambda h: np.mean([x['ausuc'][h] for x in F])); s = nb_ci(chipA - np.array([x['ausuc'][best] for x in F]))
LOG.append(f'INFO | best head by AUSUC = {best}; chip - best = {s}')
for t, d in (('teen', 'teen_default'), ('slda', 'slda_default'), ('fecam', 'fecam_default'), ('fecam_cont', 'fecam_cont_default'), ('ridge', 'ridge_default'), ('logreg', 'logreg_default')):
    s = nb_ci(np.array([x['ausuc'][t] for x in F]) - np.array([x['ausuc'][d] for x in F])); ref = G['P2_2']['tuned_minus_default_ausuc'][f'{t}-{d}']
    cmp(f'P2-2 {t}-{d} mean', s['mean'], ref['mean'], show=True); cmp(f'P2-2 {t}-{d} lo', s['lo'], ref['ci95'][0]); cmp(f'P2-2 {t}-{d} hi', s['hi'], ref['ci95'][1])
    cmp(f'P2-2 {t}-{d} neg', s['neg'], ref['n_neg'], 0); cmp(f'P2-2 {t}-{d} pos', s['pos'], ref['n_pos'], 0)
# P2-4
for b, c in (('ncm', 'ncm_cont'), ('fecam', 'fecam_cont'), ('fecam_default', 'fecam_cont_default')):
    s = nb_ci(np.array([x['ausuc'][b] for x in F]) - np.array([x['ausuc'][c] for x in F])); ref = G['P2_4'][f'{b}-{c}']
    cmp(f'P2-4 {b}-{c} mean', s['mean'], ref['mean'], show=True); cmp(f'P2-4 {b}-{c} lo', s['lo'], ref['ci95'][0]); cmp(f'P2-4 {b}-{c} hi', s['hi'], ref['ci95'][1])
# P2-1
R1 = G['P2_1']['rows']
for key, ref in R1.items():
    pair, K = key.split('|')
    sj = [x['p21_json'].get(key) for x in F]
    if all(v is not None for v in sj):
        for k in ('new', 'base'):
            s = nb_ci([v[k] for v in sj]); cmp(f'P2-1 {key} {k} (json) mean', s['mean'], ref[k]['mean'], show=(k == 'new')); cmp(f'P2-1 {key} {k} lo', s['lo'], ref[k]['ci95'][0]); cmp(f'P2-1 {key} {k} hi', s['hi'], ref[k]['ci95'][1])
            cmp(f'P2-1 {key} {k} neg', s['neg'], ref[k]['n_neg'], 0); cmp(f'P2-1 {key} {k} pos', s['pos'], ref[k]['n_pos'], 0)
        cmp(f'P2-1 {key} reps/fold', sj[0]['n'], ref['n_common_repeats_per_fold'][0], 0)
    if K in ('K5', 'K10'):
        sc = [x['p21_sc'][key] for x in F]
        cmp(f'P2-1 {key} new (score matrices vs json)', nb_ci([v['new'] for v in sc])['mean'], ref['new']['mean'], 1e-9)
        s = nb_ci([v['ausuc'] for v in sc]); cmp(f'P2-1 {key} AUSUC mean', s['mean'], ref['ausuc']['mean'], show=True)
        cmp(f'P2-1 {key} AUSUC lo', s['lo'], ref['ausuc']['ci95'][0]); cmp(f'P2-1 {key} AUSUC hi', s['hi'], ref['ausuc']['ci95'][1])
    else:
        cmp(f'P2-1 {key} AUSUC absent', None, ref['ausuc'])
eps = float(np.mean([abs(x['p21_json']['F_sw-F_sw_eps|K5']['new']) for x in F]))
cmp('P2-1/P2-6 F_sw_eps mean_f|F_sw - F_sw_eps| (json)', eps, G['P2_1']['F_sw_eps_registered']['mean_abs_F_sw_minus_F_sw_eps'], 1e-9, True)
eps2 = float(np.mean([abs(x['p21_sc']['F_sw-F_sw_eps|K5']['new']) for x in F]))
cmp('F_sw_eps from score matrices', eps2, G['P2_6']['F_sw_eps'], 1e-9, True)
# P2-3
for arm in ('F', 'F_sw'):
    rows = [r for x in F for r in x['p23'][arm]]; g = G['P2_3']['arms'][arm]
    cmp(f'P2-3 {arm} n fold-repeats', len(rows), g['n_fold_repeats'], 0, True)
    cmp(f'P2-3 {arm} n with base unit changed', sum(r['n_ch_base'] > 0 for r in rows), g['n_with_any_base_unit_changed'], 0, True)
    cmp(f'P2-3 {arm} n with base TL changed', sum(r['tl_base'] > 0 for r in rows), g['n_with_any_base_TL_changed'], 0, True)
    cmp(f'P2-3 {arm} changed min idx', min(r['mn'] for r in rows), g['changed_unit_index_range'][0], 0, True)
    cmp(f'P2-3 {arm} changed max idx', max(r['mx'] for r in rows), g['changed_unit_index_range'][1], 0, True)
    cmp(f'P2-3 {arm} n changed min', min(r['n_ch'] for r in rows), g['n_changed_units_min_max'][0], 0, True)
    cmp(f'P2-3 {arm} n changed max', max(r['n_ch'] for r in rows), g['n_changed_units_min_max'][1], 0, True)
    LOG.append(f"INFO | P2-3 {arm} weight shape {rows[0]['w0_shape']}, repeats with 0 changed units: {sum(r['n_ch']==0 for r in rows)}")
# P2-5
for k, ref in G['P2_5']['pairs'].items():
    tot = [sum(x['p25'][k][i] for x in F) for i in (0, 1)]
    cmp(f'P2-5 {k} pooled', tot[1] / tot[0], ref['pooled'], 1e-12, True); cmp(f'P2-5 {k} n_both', tot[0], ref['n_both_base'], 0)
    cmp(f'P2-5 {k} fold mean', float(np.mean([x['p25'][k][1] / x['p25'][k][0] for x in F])), ref['fold_mean'], 1e-12)
# P2-8
A8 = G['P2_8']['ATRNet_STAR_K5_seq']
for nm in ('chip', 'F_sw', 'ncm'):
    cmp(f'P2-8 ATR {nm} Avg.HA', V['p28_atr'][nm]['avg'], A8['learners'][nm]['AvgHA'], 1e-9, True)
    for s in range(5): cmp(f'P2-8 ATR {nm} HA s{s+1}', V['p28_atr'][nm]['HA_sess'][s], A8['learners'][nm]['HA_per_session'][s])
    LOG.append(f"INFO | P2-8 {nm} repeats per fold {V['p28_atr'][nm]['nreps']}")
for c, s in V['p28_atr']['contrasts'].items():
    cmp(f'P2-8 ATR {c} mean', s['mean'], A8[c]['AvgHA']['mean'], 1e-9, True); cmp(f'P2-8 ATR {c} lo', s['lo'], A8[c]['AvgHA']['ci95'][0], 1e-9, True); cmp(f'P2-8 ATR {c} hi', s['hi'], A8[c]['AvgHA']['ci95'][1], 1e-9, True)
M8 = G['P2_8']['MSTAR_addendum']
for var in ('tie', 'argmax'):
    v = V['p28_mstar'][var]
    for nm in ('chip', 'ncm'):
        cmp(f'P2-8 MSTAR {nm} {var} Avg.HA', v['avg'][nm][0], M8['learners'][nm][var]['AvgHA_mean'], 1e-9, True)
        cmp(f'P2-8 MSTAR {nm} {var} Avg.HA SD', v['avg'][nm][1], M8['learners'][nm][var]['AvgHA_sd'], 1e-9)
        for s in range(6): cmp(f'P2-8 MSTAR {nm} {var} s{s+1}', v['sess'][nm][s], M8['learners'][nm][var]['HA_per_session_mean'][s])
    r = M8[f'chip-ncm_AvgHA_{var}']
    cmp(f'P2-8 MSTAR chip-ncm {var} mean', v['diff'][0], r['mean'], 1e-9, True); cmp(f'P2-8 MSTAR chip-ncm {var} lo', v['diff'][1], r['ci95_trials'][0]); cmp(f'P2-8 MSTAR chip-ncm {var} hi', v['diff'][2], r['ci95_trials'][1])
    LOG.append(f"INFO | MSTAR {var} n trials {v['n']} reps {v['reps']}")
for f in (0, 5):
    LOG.append(f"INFO | P2-8 chip seq weight spot check fold {f}: {F[f]['p28_weight_spotcheck']}")
print('\n'.join(LOG)); print(f'compared {n} numbers, mismatches {mm}')
