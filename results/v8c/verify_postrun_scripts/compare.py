"""Element-wise comparison of recompute_out.json (verifier) with results/analysis_v8c.json (under test). Read-only."""
import sys, json, math
import numpy as np
V = json.load(open(sys.argv[1])); A = json.load(open(sys.argv[2]))
rows = []
def cmp(name, a, v):
    a = np.atleast_1d(np.asarray(a, float)); v = np.atleast_1d(np.asarray(v, float))
    assert a.shape == v.shape, (name, a.shape, v.shape)
    rows.append((name, a.size, float(np.max(np.abs(a - v)))))
# per-backbone (16 x keys)
kmap = {'H6': 'H6', 'H1': 'H1', 'H3': 'H3', 'H2': 'H2', 'H4': 'H4', 'chip_ncm_common': 'chip_ncm_common', 'Fsw_ncm_common': 'Fsw_ncm_common',
        'proto_ncm_common': 'proto_ncm_common', 'chip_ncm_wn': 'wn', 'H6_grid81': 'grid81', 'H6_unw': 'H6_img', 'H1_unw': 'H1_img',
        'H3_unw': 'H3_img', 'common_target': 'tgt', 'K10_ncm_new': 'K10_ncm_new', 'K10_chip_new': 'K10_chip_new', 'K10_ncm_ha': 'K10_ncm_ha',
        'K10_chip_ha': 'K10_chip_ha', 'H7_ausuc': 'H7', 'H7_chipbase': 'Fsep_Fsw', 'H7_sw_ausuc': 'Fsep_ncm', 'ausuc_F': 'ausuc_F', 'ausuc_ncm': 'ausuc_ncm'}
bbs = sorted(A['per_backbone']); assert bbs == sorted(V['per_backbone']), 'backbone sets differ'
for ka, kv in kmap.items():
    cmp('bb.' + ka, [A['per_backbone'][b][ka]['mean'] for b in bbs], [V['per_backbone'][b][kv]['mean'] for b in bbs])
    cmp('bb.' + ka + '.nan', [A['per_backbone'][b][ka]['nan'] for b in bbs], [V['per_backbone'][b][kv]['nan'] for b in bbs])
    cmp('bb.' + ka + '.n', [A['per_backbone'][b][ka]['n'] for b in bbs], [V['per_backbone'][b][kv]['n'] for b in bbs])
F = A['family']['tests']
for h in ('H6', 'H1', 'H3'):
    v = V['family'][h]; a = F[h]
    cmp(h + '.per_fold', a['per_fold'], v['per_fold']); cmp(h + '.mean', a['mean'], v['mean'])
    cmp(h + '.ci95', a['ci95'], [v['lo'], v['hi']]); cmp(h + '.p', a['p_one_sided'], v['p_less'])
    cmp(h + '.n_neg', a['n_neg'], v['n_neg']); cmp(h + '.holm', a['holm_rejected'], v['holm_rejected'])
D = A['descriptive']; VD = V['descriptive']
dm = {'chip_minus_ncm_common_base': 'chip_ncm_common', 'Fsw_minus_ncm_common_base': 'Fsw_ncm_common', 'proto_minus_ncm_common_base': 'proto_ncm_common',
      'chip_minus_ncm_within_new': 'wn', 'H6_grid81': 'grid81', 'H6_image_weighted': 'H6_img', 'H1_image_weighted': 'H1_img', 'H3_image_weighted': 'H3_img',
      'Fsep_sw_minus_ncm_ausuc': 'Fsep_ncm', 'Fsep_sw_minus_Fsw_ausuc': 'Fsep_Fsw', 'H7_descriptive_Fsep_sw_minus_sameW_proto_ausuc': 'H7'}
for ka, kv in dm.items():
    cmp(ka + '.mean', D[ka]['mean'], VD[kv]['mean']); cmp(ka + '.ci95', D[ka]['ci95'], [VD[kv]['lo'], VD[kv]['hi']])
    cmp(ka + '.p', D[ka]['p_one_sided'], VD[kv]['p_less']); cmp(ka + '.n_neg', D[ka]['n_neg'], VD[kv]['n_neg'])
for ka, kv in (('H2_binary_minus_continuous_ncm_ausuc', 'H2'), ('H4_chip_minus_sw_ausuc', 'H4')):
    for f in ('mean', 'ci90', 'ci95', 'p_tost'): cmp(ka + '.' + f, D[ka][f], VD[kv][f])
cmp('common_target_mean', D['common_target_mean'], V['common_target_mean'])
cmp('ausuc_levels', [D['ausuc_levels']['F'], D['ausuc_levels']['ncm']], [V['ausuc_levels']['F'], V['ausuc_levels']['ncm']])
for r in D['rho_grid']:
    cmp('rho' + r, [D['rho_grid'][r][h] for h in ('H6', 'H1', 'H3')], [V['rho_grid'][r if r in V['rho_grid'] else str(float(r))][h] for h in ('H6', 'H1', 'H3')])
h5 = D['H5_K10']; v5 = V['H5']
cmp('H5.gate_LB', h5['gate']['LB'], v5['gate_LB']); cmp('H5.gate_holds', h5['gate']['holds'], v5['gate_holds'])
for s in ('theta_new', 'theta_HA'):
    cmp('H5.' + s, [h5[s]['LB'], h5[s]['UB'], h5[s]['est']], [v5[s]['LB'], v5[s]['UB'], v5[s]['est']])
print('H5 region analysis/verifier:', h5['region'], v5['region'])
tot = 0
for n, k, m in rows:
    tot += k; print(f'{n:60s} n={k:3d} max|diff|={m:.3e}')
print('compared items:', len(rows), 'scalars:', tot, 'worst:', max(rows, key=lambda r: r[2]))
