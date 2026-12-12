"""Reanalysis A: collect all comparisons into docs/paper/evidence/v6_reanalysis_A/result.json."""
import json, glob, os, sys, subprocess, hashlib, datetime
sys.path.insert(0, 'exp/reanalysis_A'); from jsondiff import diff
O = 'runs_reanalysis_A'; EV = 'docs/paper/evidence/v6'; OUT = 'docs/paper/evidence/v6_reanalysis_A/result.json'
L = lambda p: json.load(open(p))
res = dict(what='Reanalysis A (FROZEN_PROTOCOL_V7 §18): host-side V6 numbers re-computed under taskset -c 0-3,6-31',
           date=datetime.date.today().isoformat(), python='/home/umut/DEV/neuromorphic/venv/bin/python (akida 2.19.3, cnn2snn 2.19.3, tensorflow 2.19.1, numpy 2.1.3; same packages as V6, installed 10 Sep 2026)',
           affinity='every python process launched under taskset -c 0-3,6-31; CUDA_VISIBLE_DEVICES=-1; no akida device, no ak.map')
# A arrays
A = {os.path.basename(p)[7:-5]: L(p) for p in sorted(glob.glob(f'{O}/cmp/arrays_*.json'))}
res['A_data_arrays'] = dict(tolerance='bit-exact (np.array_equal on every array; manifest file lists identical)',
                            runs={k: v['all_equal'] for k, v in A.items()}, n_runs=len(A), n_pass=sum(v['all_equal'] for v in A.values()))
# B features
B = {os.path.basename(p)[:-5]: L(p) for p in sorted(glob.glob(f'{O}/features/*.json'))}
res['B_features'] = dict(tolerance='bit-exact on every saved array (Ftr, Fnp, Fte, Fnp_aug, labels) and exact float equality of the 12 C-lite occupancy values per run',
    backend='Akida software backend (V6 used the AKD1000 chip for this forward pass); identical code otherwise',
    runs={k: dict(all_equal=v['all_equal'], files={f: dict(all_equal=r['_all_equal'], n_diff={a: r[a]['n_diff_elements'] for a in r if not a.startswith('_')})
                                                for f, r in v['files'].items()}, occupancy_equal=v['occupancy_all_equal'], seconds=round(v['seconds']))
          for k, v in B.items()}, n_runs=len(B), n_pass=sum(v['all_equal'] for v in B.values()))
# C host heads
C = {}
for p in sorted(glob.glob(f'{O}/host/*/*.json')):
    run, fn = p.split('/')[-2], os.path.basename(p)[:-5]
    sv = glob.glob(f'runs_v6/*/{run}/v6/{fn}.json')[0]
    d = diff(L(sv), L(p)); C[f'{run}/{fn}'] = dict(leaves=d['n'], n_diff=d['ndiff'], max_abs=d['max'], struct=len(d['struct']),
        code='preedit' if 'before' not in L(sv)['runs'][0]['ncm'] else 'v6', pass_=d['ndiff'] == 0 and not d['struct'])
res['C_host_heads'] = dict(tolerance='exact equality of every leaf of the JSON (all per-repeat, per-session values and summaries)', files=C,
                           n_files=len(C), n_pass=sum(v['pass_'] for v in C.values()))
# D aggregates
D = {}
for fam in ('EOC', 'SOC'):
    d = diff(L(f'{EV}/summary_{fam}.json'), L(f'{O}/agg/summary_{fam}.json')); D[f'summary_{fam}.json'] = dict(leaves=d['n'], n_diff=d['ndiff'], max_abs=d['max'], struct=d['struct'], pass_=d['ndiff'] == 0 and not d['struct'])
d = diff(L(f'{EV}/mstar.json'), L(f'{O}/agg/mstar.json')); D['mstar.json'] = dict(leaves=d['n'], n_diff=d['ndiff'], max_abs=d['max'], struct=d['struct'], pass_=d['ndiff'] == 0 and not d['struct'])
w = L(f'{EV}/host_w30_summary.json'); n = m = 0; mx = 0.0
for run, meths in w['folds'].items():
    fam = run.split('_')[0]; r = L(f'{O}/host/{run}/host_w30.json')['summary']
    for meth, cases in meths.items():
        for case, fields in cases.items():
            for k, v in fields.items():
                n += 1; dd = abs(v - r[meth][case][k]); mx = max(mx, dd); m += dd > 0
D['host_w30_summary.json'] = dict(leaves=n, n_diff=m, max_abs=mx, pass_=m == 0)
res['D_aggregates'] = dict(tolerance='exact equality of every leaf; chip JSONs are the saved V6 files, host JSONs the re-computed ones', files=D)
# E retention (forking-path values)
R = L(f'{O}/agg/retention_v6.json')
quoted = {'K5_c10': (0.58, 0.583), 'K5_c2.5': (0.80, None), 'K5_c0': (0.83, None), 'meanK5_10_c10': (0.74, 0.735), 'meanK1_5_10_c10': (0.46, 0.459), 'K10_c10': (0.84, 0.839)}
E = {}
for k, (q2, q3) in quoted.items():
    rc, sv = R['recomputed_host'][k]['theta'], R['saved_host'][k]['theta']
    E[k] = dict(recomputed=round(rc, 4), from_saved_files=round(sv, 4), quoted_V7_s18=q2, quoted_VERIFY_md=q3,
                pass_=abs(rc - q2) <= 0.005 and (q3 is None or abs(rc - q3) <= 0.0005) and rc == sv,
                chip_input='F.json new-class accuracy: unseeded, unpinned chip run, not re-verifiable (arithmetic re-checked only)')
res['E_forking_path_retention'] = dict(tolerance='|recomputed - quoted| <= 0.005 for 2-decimal quotes (FROZEN_PROTOCOL_V7 §18), <= 0.0005 for 3-decimal quotes (arena/synthesis/VERIFY.md B1); recomputed host input must equal saved host input exactly',
                                       values=E, detail=R)
res['F_chip_arithmetic'] = dict(note='arm F new-class accuracy recomputed from saved chip scores (F_preds.npz); argmax exact, tie_random within 4 Monte Carlo SE of its exact expectation; checks arithmetic only, the chip scores are unseeded/unpinned/not re-verifiable',
                                summary=L(f'{O}/agg/chip_arith_F.json')['summary'])
res['code_sha256_16'] = {p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16] for p in sorted(glob.glob('exp/reanalysis_A/*.py') + glob.glob('exp/reanalysis_A/*.sh') +
    ['exp/extract_features_v6.py', 'exp/host_baselines.py', 'exp/atrnet_pipeline_v6.py', 'exp/mstar_data.py', 'exp/v6_aggregate.py', 'exp/mstar_aggregate.py', 'exp/novel_data.py'])}
res['overall_pass'] = (res['A_data_arrays']['n_pass'] == res['A_data_arrays']['n_runs'] and res['B_features']['n_pass'] == res['B_features']['n_runs']
                       and res['C_host_heads']['n_pass'] == res['C_host_heads']['n_files'] and all(v['pass_'] for v in D.values()) and all(v['pass_'] for v in E.values()))
os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, 'w'), indent=1, default=str)
print(json.dumps({k: (v.get('n_pass'), v.get('n_runs', v.get('n_files'))) if isinstance(v, dict) and 'n_pass' in v else None for k, v in res.items()}))
print('D', {k: v['pass_'] for k, v in D.items()}); print('E', {k: (v['recomputed'], v['quoted_V7_s18'], v['pass_']) for k, v in E.items()}); print('OVERALL', res['overall_pass'])
