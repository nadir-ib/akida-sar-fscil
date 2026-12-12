"""Unit tests U16, U20-U24 (+ A7 constants check, fold validator, aggregate units) for the V7 statistics code:
exp/v7_aggregate.py, exp/v7_power_sim.py, exp/v7_check_constants.py, exp/v7_validate_fold.py.
Synthetic data only (exp/v7_tests/synth_tree.py); the only real files read are the V6 EOC result JSONs (U22 V6
reproduction) and the synthesis power JSONs (U24). No accuracy is computed on V7 data. Run:
TMPDIR=runs_v7/tmp /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_tests/test_stats.py [prefix ...]"""
import os, sys, ast, re, json, math, glob, shutil, tempfile, subprocess, contextlib, io, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP); sys.path.insert(0, HERE)
import numpy as np
from scipy import stats
import v7_common as vc
import v7_aggregate as ag
import v7_validate_fold as vf
import v7_check_constants as cc
import synth_tree as st
from harness import test, run_all, PY

C = vc.C
TMP = os.environ.get('TMPDIR') or f'{vc.RUNS}/tmp'
os.makedirs(TMP, exist_ok=True)
SYN = f'{vc.REPO}/docs/paper/evidence/v7_prereg/arena/synthesis'
_TREES = {}


def tmpdir(tag):
    return tempfile.mkdtemp(prefix=f'v7g1stats_{tag}_', dir=TMP)


def full_tree(tag, **params):
    """A complete 8-fold synthetic tree (validated, DONE everywhere), built once per tag and copied by the caller."""
    if tag not in _TREES:
        d = tmpdir(f'full_{tag}'); st.FAST_IO[0] = True
        try:
            st.make_tree(d, **params)
        finally:
            st.FAST_IO[0] = False
        _TREES[tag] = d
    return _TREES[tag]


def copy_tree(src, tag):
    d = tmpdir(tag); shutil.rmtree(d); shutil.copytree(src, d); return d


def cli(args, env_extra=None):
    env = dict(os.environ, TMPDIR=TMP, **(env_extra or {}))
    return subprocess.run([PY, f'{EXP}/v7_aggregate.py'] + args, capture_output=True, text=True, env=env, cwd=vc.REPO)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ------------------------------------------------------------------ U16: static check, no print of an accuracy
ACC_KEYS = {'exp', 'argmax', 'device', 'HA', 'new', 'base', 'all', 'novel', 'tie_random', 'per_class', 'within_new_exp',
            'new_to_base_mass', 'new_to_new_mass', 'closed', 'acc', 'accuracy', 'LB', 'UB', 'est', 'theta', 'theta_new', 'theta_HA'}
NAME_RE = re.compile(r'^(?i:acc\w*|\w*_acc|accuracy\w*|theta\w*|ha|exp|summary|res|results?|scores?|table|tab|evals?)$|^(S|D)$')
TEXT_RE = re.compile(r'(?i)(\bacc\b|accura|\bHA\b|theta|retention|tie_random|novel|\bexp\b)')
PRINTERS = {'print', 'pprint'}


def _is_printer(call):
    f = call.func
    if isinstance(f, ast.Name) and f.id in PRINTERS:
        return True
    if isinstance(f, ast.Attribute):
        if f.attr == 'write' and isinstance(f.value, ast.Attribute) and f.value.attr in ('stdout', 'stderr'):
            return True
        if f.attr in ('info', 'warning', 'debug', 'error', 'pprint') and isinstance(f.value, ast.Name) and f.value.id in ('logging', 'log', 'logger', 'pprint'):
            return True
    return False


def accuracy_prints(src, fname='<src>'):
    """Every print-like call whose arguments touch an accuracy key, an accuracy-like name, accuracy text or json.dumps."""
    bad = []
    for node in ast.walk(ast.parse(src, fname)):
        if not (isinstance(node, ast.Call) and _is_printer(node)):
            continue
        args = list(node.args) + [k.value for k in node.keywords if k.arg not in ('file', 'sep', 'end', 'flush')]
        why = None
        for a in args:
            for sub in ast.walk(a):
                if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) and sub.slice.value in ACC_KEYS:
                    why = f'subscript {sub.slice.value!r}'
                elif isinstance(sub, ast.Name) and NAME_RE.match(sub.id) and sub.id not in ('__doc__',):
                    why = f'name {sub.id}'
                elif isinstance(sub, ast.Attribute) and NAME_RE.match(sub.attr):
                    why = f'attribute {sub.attr}'
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and TEXT_RE.search(sub.value):
                    why = f'text {sub.value[:40]!r}'
                elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ('dumps', 'dump'):
                    why = 'json dump'
                if why:
                    break
            if why:
                break
        if why:
            bad.append(f'{fname}:{node.lineno}: {why}')
    return bad


@test('U16 static check: no V7 script prints an accuracy key (positive and negative controls)')
def u16():
    planted = ["print(e['new']['exp'])", "print(f'acc {acc:.3f}')", "print('accuracy', x)", "print(json.dumps(summary))",
               "sys.stdout.write(str(r['HA']))", "print(theta)", "print(f\"{r['all']['tie_random']}\")", "print(x, res)",
               "logging.info('mean %s', acc_new)", "print(f'region {D[\"region\"]} theta {t}')", "pprint.pprint(S)"]
    for s in planted:
        assert accuracy_prints(s), f'checker missed: {s}'
    clean = ["print(path)", "print(f'wrote {out}')", "print(__doc__)", "print(f'chip lock held: {path}', file=sys.stderr)",
             "print(f'{out}/summary_EOC.json')", "print(OUT)", "print(f'{fold_dir(root, a.fold)}/DONE')", "print(f'epoch {e + 1} {s:.0f}s', flush=True)"]
    for s in clean:
        assert not accuracy_prints(s), f'false positive: {s} {accuracy_prints(s)}'
    files = sorted(set(glob.glob(f'{EXP}/v7_*.py') + glob.glob(f'{EXP}/*_v7.py')))
    assert f'{EXP}/v7_aggregate.py' in files and f'{EXP}/v7_common.py' in files
    bad = sum((accuracy_prints(open(f).read(), os.path.basename(f)) for f in files), [])
    assert not bad, bad


# ------------------------------------------------------------------ U20: refusals
@test('U20 aggregate refuses: fold without marker, DONE+FAILED, freeze hash mismatch, real mode before freeze, test flags without --synthetic')
def u20():
    base = full_tree('A', theta=0.8)
    # baseline: a complete tree with a matching freeze file is accepted
    d = copy_tree(base, 'u20ok'); out = f'{d}/out'
    open(f'{d}/PROTO.md', 'w').write('protocol\n'); open(f'{d}/script.py', 'w').write('x = 1\n')
    ff = f'{d}/FREEZE'; open(ff, 'w').write(''.join(f'{vc.sha256_file(f"{d}/{n}")}  {n}\n' for n in ('PROTO.md', 'script.py')))
    r = cli(['--synthetic', '--root', d, '--out-dir', out, '--freeze-file', ff, '--freeze-repo', d, '--boot-B', '200', '--no-scores'])
    assert r.returncode == 0, r.stderr[-2000:]
    assert os.path.exists(f'{out}/decision.json') and r.stdout.strip().splitlines() == [f'{out}/summary_EOC.json', f'{out}/decision.json']
    # 1-byte change in a frozen file -> refuse, nothing written
    open(f'{d}/PROTO.md', 'w').write('protocoL\n'); out2 = f'{d}/out2'
    r = cli(['--synthetic', '--root', d, '--out-dir', out2, '--freeze-file', ff, '--freeze-repo', d])
    assert r.returncode == 2 and 'freeze check failed' in r.stderr and not os.path.exists(out2), (r.returncode, r.stderr[-500:])
    # one fold without DONE/FAILED
    d2 = copy_tree(base, 'u20miss'); os.unlink(f'{d2}/EOC_f3/DONE')
    r = cli(['--synthetic', '--root', d2, '--out-dir', f'{d2}/out'])
    assert r.returncode == 2 and 'EOC_f3: neither DONE nor FAILED' in r.stderr and not os.path.exists(f'{d2}/out'), r.stderr[-500:]
    # a fold with both markers
    d3 = copy_tree(base, 'u20both'); open(f'{d3}/EOC_f2/FAILED', 'w').write('{}')
    r = cli(['--synthetic', '--root', d3, '--out-dir', f'{d3}/out'])
    assert r.returncode == 2 and 'EOC_f2: both DONE and FAILED' in r.stderr
    # real mode before the freeze: refuses and writes nothing to the evidence folder (skipped once the freeze exists,
    # so that re-running the suite after the freeze never starts the real aggregation)
    if not os.path.exists(vc.FREEZE_FILE):
        before = os.path.exists(ag.EVID) and sorted(os.listdir(ag.EVID))
        r = cli([])
        assert r.returncode == 2 and 'freeze check failed' in r.stderr, r.stderr[-500:]
        assert (os.path.exists(ag.EVID) and sorted(os.listdir(ag.EVID))) == before
    for extra in (['--root', d], ['--out-dir', d], ['--primary-only'], ['--boot-B', '5']):
        r = cli(extra); assert r.returncode == 2 and 'for --synthetic tests only' in r.stderr, extra
    r = cli(['--synthetic', '--root', vc.RUNS, '--out-dir', f'{d}/o'])
    assert r.returncode == 2 and 'must not use the real' in r.stderr


@test('U20b D-MISS: FAILED folds dropped with n - 1 df; fewer than 6 DONE -> not completed (NC, no title, Holm not tested)')
def u20b():
    base = full_tree('A', theta=0.8)
    d = copy_tree(base, 'dmiss1'); os.replace(f'{d}/EOC_f5/DONE', f'{d}/EOC_f5/FAILED')
    S, D = quiet(ag.run, ['--synthetic', '--root', d, '--out-dir', f'{d}/out', '--boot-B', '200', '--no-scores'])
    assert S['folds_done'] == [0, 1, 2, 3, 4, 6, 7] and S['folds_failed'] == [5] and S['status'] == 'completed'
    a, b = np.array(S['primary']['chip_new_fold']), np.array(S['primary']['host_new_fold'])
    want = vc.fieller(a - 2.5, b - 2.5)          # n = 7 -> t_{0.975,6} and 1/7 inside v7_common.fieller
    assert len(a) == 7 and abs(want['LB'] - S['primary']['theta_new']['LB']) < 1e-12
    d2 = copy_tree(base, 'dmiss3')
    for f in (1, 4, 6):
        os.replace(f'{d2}/EOC_f{f}/DONE', f'{d2}/EOC_f{f}/FAILED')
    S, D = quiet(ag.run, ['--synthetic', '--root', d2, '--out-dir', f'{d2}/out', '--boot-B', '200', '--no-scores'])
    assert S['status'] == 'confirmatory analysis not completed' and D['region'] == 'NC' and D['title_row'] is None
    assert all(v['verdict'] == 'not tested' for v in S['secondary_family']['tests'].values())
    assert D['key_secondary_sentence'] is None and D['robust_label'] is None and D['mechanism_clause'] is None


# ------------------------------------------------------------------ U21: coverage of the 95% set on synthetic trees
def _cov_worker(job):
    theta, rho_true, idx0, n = job
    d = tmpdir(f'cov_{theta}_{rho_true}_{idx0}'); st.FAST_IO[0] = True; out = []
    for i in range(idx0, idx0 + n):
        for redraw in range(20):      # a normal draw outside [0, 100] points (far tail) cannot be written: redraw, count it
            shutil.rmtree(d, ignore_errors=True)
            try:
                st.make_tree(d, primary_only=True, primary_cases=((1, 'step'), (5, 'step')), theta=theta, rho_true=rho_true,
                             seed=[2027, 21, int(theta * 10), int(rho_true * 1000), i, redraw])
                break
            except ValueError:
                continue
        else:
            raise RuntimeError('20 redraws')
        S, _ = quiet(ag.run, ['--synthetic', '--root', d, '--out-dir', f'{d}/out', '--primary-only'])
        def cov(s):
            if s['kind'] == 'bounded':
                return s['LB'] <= theta <= s['UB']
            if s['kind'] == 'unbounded':
                return True
            return theta <= s['rays'][0] or theta >= s['rays'][1]
        g0 = [r for r in S['rho']['grid'] if r['rho'] == 0.0][0]['new']
        out.append((cov(S['primary']['theta_new']), cov(g0), S['primary']['theta_new']['kind'], redraw))
    shutil.rmtree(d, ignore_errors=True)
    return out


N_COV = 1000


@test(f'U21 coverage of the 95% Fieller set on {N_COV} synthetic results trees per cell (theta 0.6/1.0, rho_true 0/0.125)')
def u21():
    jobs = [(th, rt, i, 50) for th in (0.6, 1.0) for rt in (0.0, 0.125) for i in range(0, N_COV, 50)]
    with mp.get_context('fork').Pool(min(16, os.cpu_count() or 4)) as pool:
        res = pool.map(_cov_worker, jobs)
    cells = {}
    for (th, rt, _, _), r in zip(jobs, res):
        cells.setdefault((th, rt), []).extend(r)
    report = {}
    for (th, rt), r in sorted(cells.items()):
        assert len(r) == N_COV
        prim = np.mean([x[0] for x in r]); at0 = np.mean([x[1] for x in r])
        report[f'theta={th} rho_true={rt}'] = dict(coverage_rho0_0125=round(float(prim), 4), coverage_rho0_0=round(float(at0), 4),
                                                   n_unbounded=sum(x[2] != 'bounded' for x in r), n_redrawn=sum(x[3] for x in r))
        assert sum(x[3] for x in r) <= 10, 'too many out-of-range draws: the generator no longer matches the normal model'
        nominal = prim if rt == 0.125 else at0           # the set computed with rho0 = rho_true
        assert 0.93 <= nominal <= 0.97, (th, rt, prim, at0)
        if rt == 0.0:
            assert prim >= 0.95, (th, rt, prim)          # rho0 = 0.125 on independent folds is conservative
    vc.atomic_json(f'{TMP}/U21_coverage.json', report)
    print('   U21', json.dumps(report))


# ------------------------------------------------------------------ U22: gate, Holm, NaN, V6 reproduction
@test('U22a gate closed (S5(a) fails) -> region NL, every secondary verdict "not tested", NL title row (full tree, CLI)')
def u22a():
    d = copy_tree(full_tree('lowA', theta=0.8, A=3.0, sd_fold=0.5, sd_within=0.5), 'u22a'); out = f'{d}/out'
    r = cli(['--synthetic', '--root', d, '--out-dir', out, '--boot-B', '200', '--no-scores'])
    assert r.returncode == 0, r.stderr[-2000:]
    S = json.load(open(f'{out}/summary_EOC.json')); D = json.load(open(f'{out}/decision.json'))
    assert S['primary']['S5a']['holds'] is False and D['region'] == 'NL' and D['title_row'] == ag.TITLE_ROWS['NL']
    fam = S['secondary_family']
    assert fam['gate_open'] is False and set(fam['tests']) == {'S7.1', 'S7.2', 'S7.3', 'S7.4'}
    assert all(v['verdict'] == 'not tested' and 'p' not in v for v in fam['tests'].values())
    assert D['mechanism_clause'] is None and D['key_secondary_sentence'] is None


@test('U22b Holm: textbook example (decisions and adjusted p), order with NaN p, gate open path')
def u22b():
    p = {'H1': 0.010, 'H2': 0.015, 'H3': 0.030, 'H4': 0.040}       # thresholds .0125 .0167 .025 .05 -> H1, H2 only
    assert vc.holm(p) == {'H1': True, 'H2': True, 'H3': False, 'H4': False}
    adj = ag.holm_adjusted(p)
    want = {'H1': 0.04, 'H2': 0.045, 'H3': 0.06, 'H4': 0.06}
    assert all(abs(adj[k] - want[k]) < 1e-12 for k in want), adj
    fam = ag.secondary_family(p, True)
    assert [fam[k]['verdict'] for k in ('H1', 'H2', 'H3', 'H4')] == ['rejected', 'rejected', 'not rejected', 'not rejected']
    pn = {'S7.1': 0.001, 'S7.2': float('nan'), 'S7.3': 0.012, 'S7.4': 0.02}
    fam = ag.secondary_family(pn, True)
    assert [fam[k]['verdict'] for k in ('S7.1', 'S7.3', 'S7.4', 'S7.2')] == ['rejected'] * 3 + ['not rejected']
    assert fam['S7.2']['p_holm'] == 1.0
    fam = ag.secondary_family({'a': float('nan'), 'b': float('nan')}, True)
    assert all(v['verdict'] == 'not rejected' for v in fam.values())
    # TOST equals the textbook two one-sided t computation at rho0 = 0
    d = np.array([-1.3, -1.0, 0.0, -0.8, -1.3, -1.0, -0.1, -0.9]); se = d.std(ddof=1) / math.sqrt(8)
    want = max(stats.t.sf((d.mean() + 2) / se, 7), stats.t.cdf((d.mean() - 2) / se, 7))
    assert abs(ag.tost(d, 2.0, 0.0)['p'] - want) < 1e-15
    # band IUT and deficit tests on hand values
    hw = np.array([10., 11, 12, 13, 12, 11, 10, 12]); sw = hw + np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.2, 0.0, -0.1])
    t = ag.band_iut(hw, sw, 2.5, 0.9)
    assert abs(t['p1'] - vc.corrected_t((hw - 2.5) - 0.9 * (sw - 2.5))['p_greater']) < 1e-15 and t['p'] == max(t['p1'], t['p2'])


@test('U22c V6 reproduction: V7 statistics on V6 EOC JSONs (K5, c = 10, rho0 = 0) give E6.5 TOST p = 0.00017 and the A1 retentions')
def u22c():
    d = tmpdir('v6'); st.make_v6_tree(d); tree = ag.Tree(d); folds = list(range(8))
    aa, ab = ag.paired(tree, folds, ag.CHIP_F, ag.NCM_AUG, ag.ALL)
    v6 = json.load(open(f'{vc.REPO}/docs/paper/evidence/v6/summary_EOC.json'))['E6.5']
    assert np.allclose(aa - ab, v6['diff']['diffs'], atol=5e-4)
    p = ag.tost(aa - ab, C['TOST_DELTA'], rho0=0.0)['p']
    assert abs(p - v6['tost_p']) < 1e-12 and round(p, 5) == 0.00017, (p, v6['tost_p'])
    th = {}
    for name, Ks in (('K5', (5,)), ('K10', (10,)), ('avg510', (5, 10)), ('avg1510', (1, 5, 10))):
        a, b = ag.paired(tree, folds, ag.CHIP_F, ag.NCM_AUG, ag.NEW, Ks=Ks)
        th[name] = ag.fset(a, b, 10.0, rho0=0.0)['est']
    want = dict(K5=0.583, avg510=0.735, avg1510=0.459, K10=0.839)      # VERIFY.md B1 / FINAL_PLAN A1
    assert all(round(th[k], 3) == want[k] for k in want), th


# ------------------------------------------------------------------ U23: title row
GOLDEN = {
    'S': 'A local on-chip learning rule learns new radar targets better than a class mean on identical features',
    'A': 'A local on-chip learning rule is non-inferior to a class mean for new radar target classes',
    'B': 'A local on-chip learning rule stays within a 20% margin of a class mean on new radar targets, but trails it',
    'C': "A local on-chip learning rule loses more than a fifth of a class mean's accuracy on new radar targets",
    'D': 'A local on-chip learning rule learns new radar targets less well than a class mean on identical features',
    'E': 'How much does on-chip learning lose against a class mean? Bounds for new radar target classes',
    'NL': 'New radar target classes stay near chance for on-chip and host learners alike',
    'NC': None}


@test('U23 title row is a pure function of decision.json (golden table per region; end-to-end decision.json agrees)')
def u23():
    r = np.random.default_rng(23)
    for reg, want in GOLDEN.items():
        for _ in range(20):
            dec = dict(region=reg, imprecise=bool(r.integers(2)), robust_label=str(r.choice(['robust', 'dependence-sensitive'])),
                       mechanism_clause=r.choice([None, ag.MECH_CLAUSES['software']]), primary=dict(est=float(r.random())))
            assert ag.title_row(dec) == want and ag.title_row(json.loads(json.dumps(dec))) == want
    assert set(ag.TITLE_ROWS) == set(GOLDEN)
    for t in filter(None, GOLDEN.values()):
        assert not re.search(r'(?i)akida|brainchip|akd|commercial|\bSAR\b', t), t
    d = copy_tree(full_tree('A', theta=0.8), 'u23'); out = f'{d}/out'
    S, D = quiet(ag.run, ['--synthetic', '--root', d, '--out-dir', out, '--boot-B', '200', '--no-scores'])
    Dj = json.load(open(f'{out}/decision.json'))
    assert Dj['title_row'] == ag.title_row(Dj) == GOLDEN[Dj['region']] and Dj['region'] == S['primary']['region']
    assert Dj == json.loads(json.dumps(D))


# ------------------------------------------------------------------ U24: power file
def _find(rows, **kw):
    m = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(m) == 1, (kw, len(m)); return m[0]


def ps_noise(*a):
    import importlib
    argv = sys.argv; sys.argv = [argv[0], '--nsim', '50']
    try:
        ps = importlib.import_module('v7_power_sim')
    finally:
        sys.argv = argv
    return ps.noise_sds(ps.v6_components(), *a[:4], conv=a[4])


@test('U24 power.json reproduces the synthesis K5 (and K{5,10}) rows within Monte Carlo error (different seed); size at theta = r0 in [0.020, 0.030]; file is fresh')
def u24():
    P = json.load(open(f'{vc.PREREG}/power.json'))
    assert P['script_sha256'] == vc.sha256_file(f'{EXP}/v7_power_sim.py'), 'power.json is stale: re-run exp/v7_power_sim.py'
    ns = P['settings']['n_sim']; assert P['settings']['seed'] != 1 and P['settings']['rho_true'] == P['settings']['rho0'] == 0.125
    tol = lambda p: 4 * math.sqrt(max(p * (1 - p), 0.0025) * (1 / 40000 + 1 / ns)) + 0.0005
    SC = P['synthesis_convention_check']['rows']      # the synthesis SD convention ('sample'), recomputed by v7_power_sim
    M = json.load(open(f'{SYN}/endpoint_power_matched.json'))['rows']; n = 0
    for r in M:
        if r['endpoint'] not in ('K5', 'avg510'):
            continue
        mine = _find(SC, endpoint=r['endpoint'], fold_sd_variant='V6', scaling=r['scaling'], A5=r['A5'], R=r['R'], theta=r['theta'])
        for k in ('P_NI', 'P_deficit', 'P_E'):
            assert abs(mine[k] - r[k]) <= tol(r[k]), (r, k, mine[k])
        assert abs(mine['hw_median'] - r['med_hw']) <= 0.004 and abs(mine['P_unbounded'] - r['P_unb']) <= tol(r['P_unb']), (r, mine['hw_median'])
        n += 1
    assert n == 72, n
    Cn = json.load(open(f'{SYN}/endpoint_power_conservative.json'))['rows']; n = 0
    for r in Cn:
        if r['endpoint'] not in ('K5', 'avg510'):
            continue
        mine = _find(SC, endpoint=r['endpoint'], fold_sd_variant='V6' if r['endpoint'] == 'K5' else 'K5_foldSD',
                     scaling=r['scaling'], A5=r['A5'], R=30, theta=1.0)
        for k in ('P_NI', 'P_deficit', 'P_E'):
            assert abs(mine[k] - r[k]) <= tol(r[k]), (r, k, mine[k])
        assert abs(mine['hw_median'] - r['med_hw']) <= 0.004
        n += 1
    assert n == 18, n
    sizes = [r['P_NI'] for r in P['rows'] if r['theta'] == 0.8 and r['R'] == 30]          # the registered design
    assert len(sizes) == 98 and all(0.020 <= s <= 0.030 for s in sizes), (min(sizes), max(sizes))
    ref = [r['P_NI'] for r in P['rows'] if r['theta'] == 0.8 and r['R'] != 30]           # R = 10/20 reference rows
    assert all(s <= 0.030 for s in ref), max(ref)        # more independent repeat noise -> conservative, never liberal
    # registered rows use the marginal-sigma convention (G5 audit B minor 1): the auditor's independent recomputation
    # (nsim 40,000) gave half-width 0.113 / 0.180 / 0.287 and P(NI) 0.870 / 0.596 / 0.312 at K5, A5 17.5, theta 1
    assert P['sd_convention'].startswith('marginal') and 'ungated' in P['column_labels']
    a1 = P['a1_check']
    for s_, hw_, ni_ in (('const', 0.113, 0.870), ('sqrt', 0.180, 0.596), ('linear', 0.287, 0.312)):
        assert abs(P['precision_target']['by_scaling'][s_]['hw_median'] - hw_) <= 0.004, s_
        assert abs(a1['K5_V6'][s_]['P_NI_theta1'] - ni_) <= 0.015, (s_, a1['K5_V6'][s_]['P_NI_theta1'])
        assert a1['K5_V6'][s_]['P_region_E_gated_theta1'] < a1['K5_V6'][s_]['P_E_ungated_theta1']
    # the marginal convention is exactly the sample convention with fold SDs divided by sqrt(1 - rho0)
    A, sf, sw, h = ps_noise('K5', 'V6', 'sqrt', 17.5, 'marginal'); A2, sf2, sw2, h2 = ps_noise('K5', 'V6', 'sqrt', 17.5, 'sample')
    k = 1 / math.sqrt(1 - 0.125); assert abs(sf - k * sf2) < 1e-12 and abs(h - k * h2) < 1e-12 and sw == sw2 and A == A2
    assert {r['scaling'] for r in P['rows']} >= {'const', 'sqrt', 'linear', 'const1.8', 'const2.5'}
    assert all(k in P['rows'][0] for k in ('hw_median', 'hw_mean', 'P_unbounded', 'P_E', 'P_region', 'P_S5a'))
    assert len(P['assumptions']) >= 3 and P['mde_deficit']


@test('U24b power vectorised Fieller, S5(a) and region map equal v7_common on 3,000 simulated studies')
def u24b():
    import importlib
    argv = sys.argv; sys.argv = [argv[0], '--nsim', '50']
    try:
        ps = importlib.import_module('v7_power_sim')
    finally:
        sys.argv = argv
    r = np.random.default_rng(24); n = 3000
    host = 2.5 + r.uniform(2, 25, (n, 1)) * (1 + 0.32 * r.standard_normal((n, 8)))
    chip = 2.5 + r.uniform(0.3, 1.3, (n, 1)) * (host - 2.5) + r.uniform(0.5, 4, (n, 1)) * r.standard_normal((n, 8))
    Bh = 50 + 6 * r.standard_normal((n, 8)); Bc = Bh + 0.5 + r.standard_normal((n, 8))
    HAh, HAc = 2 * Bh * host / (Bh + host), 2 * Bc * chip / (Bc + chip)
    LB, UB, bd = ps.fieller_vec(chip - 2.5, host - 2.5); LBh, UBh, bdh = ps.fieller_vec(HAc - 2.5, HAh - 2.5)
    gate = ps.s5a_vec(host - 2.5); reg = ps.regions_vec(LB, UB, bd, LBh, bdh, gate); seen = set()
    for i in range(n):
        f = vc.fieller(chip[i] - 2.5, host[i] - 2.5); fh = vc.fieller(HAc[i] - 2.5, HAh[i] - 2.5)
        assert (f['kind'] == 'bounded') == bool(bd[i])
        if bd[i]:
            assert abs(f['LB'] - LB[i]) < 1e-9 and abs(f['UB'] - UB[i]) < 1e-9
        s5 = vc.s5a(host[i] - 2.5)['holds']; assert s5 == bool(gate[i])
        want = vc.region(f, fh, s5); assert want == reg[i], (i, want, reg[i]); seen.add(want)
    assert seen >= {'A', 'B', 'C', 'D', 'E', 'NL'}, seen


# ------------------------------------------------------------------ A7 constants block
@test('A7 v7_check_constants: generated block matches; changed, missing, extra keys, no block and two blocks all exit 1')
def a7():
    d = tmpdir('a7'); blk = cc.code_block()
    ok = f'# Protocol\n\ntext\n\n```v7-constants\n{json.dumps(blk, indent=1)}\n```\n\nmore\n'
    p = f'{d}/P.md'; open(p, 'w').write(ok)
    assert cc.main(['--protocol', p]) == 0 and cc.check(p) == []
    assert json.load(open(f'{vc.PREREG}/v7_constants_block.json')) == blk, 'v7_constants_block.json differs from v7_common'
    def variant(mut):
        b = json.loads(json.dumps(blk)); mut(b); open(p, 'w').write(f'```v7-constants\n{json.dumps(b)}\n```\n'); return cc.check(p)
    assert any('RHO0' in e for e in variant(lambda b: b['CONST'].__setitem__('RHO0', 0.1)))
    assert any('min_plasticity' in e for e in variant(lambda b: b['CONST']['OPT_DEFAULTS'].__setitem__('min_plasticity', 0.1)))
    assert any('missing in protocol: CONST.R0' == e for e in variant(lambda b: b['CONST'].pop('R0')))
    assert any('extra in protocol' in e for e in variant(lambda b: b['STREAM'].__setitem__('new_stream', 1)))
    assert any('KS' in e for e in variant(lambda b: b['CONST'].__setitem__('KS', [1, 5])))
    assert any('MODE_CODE' in e for e in variant(lambda b: b['MODE_CODE'].__setitem__('seq', 2)))
    assert any('type differs' in e for e in variant(lambda b: b['CONST'].__setitem__('N_FOLDS', True)))
    open(p, 'w').write('no block\n'); assert cc.main(['--protocol', p]) == 1
    open(p, 'w').write(ok + ok); assert cc.main(['--protocol', p]) == 1
    assert cc.main(['--protocol', f'{d}/absent.md']) == 1
    r = subprocess.run([PY, f'{EXP}/v7_check_constants.py', '--protocol', p], capture_output=True, text=True)
    assert r.returncode == 1


# ------------------------------------------------------------------ fold validator
@test('VF validate_fold: complete synthetic fold -> DONE with SHAs; injected faults -> FAILED with the specific reason; markers renamed')
def uvf():
    dims = json.dumps(st.SMALL_DIMS)
    base = full_tree('A', theta=0.8)
    d = copy_tree(base, 'vf'); f = 0
    r = subprocess.run([PY, f'{EXP}/v7_validate_fold.py', '--fold', '0', '--root', d, '--synthetic', '--dims', dims],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == f'{d}/EOC_f0/DONE', r.stdout + r.stderr
    done = json.load(open(f'{d}/EOC_f0/DONE')); assert 'arms/F.json' in done['sha256'] and 'host/host_aug_scores.npz' in done['sha256']
    r = subprocess.run([PY, f'{EXP}/v7_validate_fold.py', '--fold', '0', '--root', d], capture_output=True, text=True)
    assert r.returncode == 2 and 'synthetic tests only' in r.stderr
    def fault(tag, mutate, want):
        e = copy_tree(base, f'vf_{tag}'); mutate(e)
        ok, errs = vf.validate(e, f, st.SMALL_DIMS)
        assert not ok and any(want in x for x in errs), (tag, errs[:5])
        assert os.path.exists(f'{e}/EOC_f0/FAILED') and not os.path.exists(f'{e}/EOC_f0/DONE')
        assert any(n.startswith('DONE.superseded_') for n in os.listdir(f'{e}/EOC_f0'))
        assert not any(re.search(r'\d\.\d{3}', x) for x in errs), 'a reason contains a number that could be a value'
    def drop_rep(e):
        j = json.load(open(f'{e}/EOC_f0/arms/F.json')); j['runs'] = [r for r in j['runs'] if not (r['rep'] == 7 and r['K'] == 5)]
        json.dump(j, open(f'{e}/EOC_f0/arms/F.json', 'w'))
    fault('rep', drop_rep, 'missing run rep=7 K=5 step acq')
    def bad_score(e):
        z = dict(np.load(f'{e}/EOC_f0/arms/F_scores.npz')); z['r3_K10_acq'] = z['r3_K10_acq'][:-1]
        np.savez_compressed(f'{e}/EOC_f0/arms/F_scores.npz', **z)
    fault('score', bad_score, 'arms/F_scores.npz: r3_K10_acq shape/dtype wrong')
    def frac_score(e):
        z = dict(np.load(f'{e}/EOC_f0/arms/F1_scores.npz')); z['r0_K5_acq'] = (z['r0_K5_acq'].astype(np.float32) + 0.5).astype(np.float16)
        np.savez_compressed(f'{e}/EOC_f0/arms/F1_scores.npz', **z)
    fault('frac', frac_score, 'arms/F1_scores.npz: r0_K5_acq not finite non-negative integers')
    def host_head(e):
        j = json.load(open(f'{e}/EOC_f0/host/host_aug.json'))
        for r in j['runs']:
            if r['rep'] == 2 and r['K'] == 10:
                del r['sessions'][-1]['test45']['fecam']
        json.dump(j, open(f'{e}/EOC_f0/host/host_aug.json', 'w'))
    fault('head', host_head, 'missing readout fecam')
    def close_shots(e):
        j = json.load(open(f'{e}/EOC_f0/arms/C10.json')); z = np.load(f'{e}/EOC_f0/feat/f_clite.npz')
        ynp, paz = z['ynp'], z['pool_az']
        for r in j['runs']:
            if r['rep'] == 1 and r['K'] == 5 and r['mode'] == 'step':
                ix = np.where(ynp == 0)[0]; a0 = paz[ix[0]]; near = [i for i in ix if vc.circ(paz[i], a0) < 10]
                if len(near) < 2:
                    near = [ix[0], ix[0]]
                r['shots']['35'] = [int(near[0]), int(near[1])] + r['shots']['35'][2:]
        json.dump(j, open(f'{e}/EOC_f0/arms/C10.json', 'w'))
    fault('shots', close_shots, 'arms/C10.json[rep=1,K=5,step]: ')
    fault('file', lambda e: os.unlink(f'{e}/EOC_f0/arms/F_sw_eps_weights.npz'), 'missing arms/F_sw_eps_weights.npz')
    def wrong_weights(e):
        z = dict(np.load(f'{e}/EOC_f0/arms/CR_weights.npz')); z['r0_K10_step_s1'] = np.zeros((8, 40), np.uint8)
        np.savez_compressed(f'{e}/EOC_f0/arms/CR_weights.npz', **z)
    fault('cr', wrong_weights, 'arms/CR_weights.npz: r0_K10_step_s1 missing or not packed (8, 200) uint8')
    def nan_value(e):
        j = json.load(open(f'{e}/EOC_f0/arms/F.json')); j['runs'][0]['sessions'][-1]['test30']['seen']['new']['exp'] = float('nan')
        json.dump(j, open(f'{e}/EOC_f0/arms/F.json', 'w'))
    fault('nan', nan_value, 'new.exp missing or out of [0,1]')
    def eps(e):
        j = json.load(open(f'{e}/EOC_f0/arms/F_sw_eps.json')); j['runs'][4]['optimizer']['min_plasticity'] = C['OPT_DEFAULTS']['min_plasticity']
        json.dump(j, open(f'{e}/EOC_f0/arms/F_sw_eps.json', 'w'))
    fault('eps', eps, 'arms/F_sw_eps.json: runs[*].optimizer.min_plasticity missing or not the registered value (1 rows)')
    def eps_into_sw(e):                                  # an F_sw file that is really the eps arm (min_plasticity 0.1)
        j = json.load(open(f'{e}/EOC_f0/arms/F_sw.json'))
        for r in j['runs']:
            r['optimizer']['min_plasticity'] = 0.1
        json.dump(j, open(f'{e}/EOC_f0/arms/F_sw.json', 'w'))
    fault('eps2', eps_into_sw, 'arms/F_sw.json: runs[*].optimizer.min_plasticity')
    def eps_flag(e):
        j = json.load(open(f'{e}/EOC_f0/arms/F_sw_eps.json')); j['config']['eps'] = False
        json.dump(j, open(f'{e}/EOC_f0/arms/F_sw_eps.json', 'w'))
    fault('epsflag', eps_flag, 'arms/F_sw_eps.json: config.eps flag wrong')
    # skip_prep (runner smoke) mode still checks shots against the feature file's pool (audit A-m5)
    e = copy_tree(base, 'vf_skip'); close_shots(e)
    ok, errs = vf.validate(e, 0, dict(st.SMALL_DIMS, skip_prep=True))
    assert not ok and any(x.startswith('arms/C10.json[rep=1,K=5,step]: ') for x in errs), errs[:5]
    fault('feat', lambda e: np.savez_compressed(f'{e}/EOC_f0/feat/f_clite.npz', **{k: v for k, v in np.load(f'{e}/EOC_f0/feat/f_clite.npz').items() if k != 'Fte45'}),
          'f_clite.npz: missing key Fte45')
    # a FAILED fold that later validates is superseded (renamed), not deleted
    e = copy_tree(base, 'vf_refix'); os.replace(f'{e}/EOC_f0/DONE', f'{e}/EOC_f0/FAILED')
    ok, _ = vf.validate(e, 0, st.SMALL_DIMS)
    assert ok and os.path.exists(f'{e}/EOC_f0/DONE') and not os.path.exists(f'{e}/EOC_f0/FAILED')
    assert any(n.startswith('FAILED.superseded_') for n in os.listdir(f'{e}/EOC_f0'))
    h = vf.npz_headers(f'{base}/EOC_f0/arms/F_weights.npz'); z = np.load(f'{base}/EOC_f0/arms/F_weights.npz')
    assert all(h[k] == (z[k].shape, z[k].dtype) for k in list(z.files)[:50])


# ------------------------------------------------------------------ aggregate units and the full end-to-end run
@test('AGG units: vectorised rho-Fieller = v7_common.fieller; R19 sentence; mechanism clause; HW-SW systematic rule; score helpers = evaluate')
def uagg():
    r = np.random.default_rng(31)
    for _ in range(300):
        b = 15 + 5 * r.standard_normal(8); a = r.uniform(0.3, 1.2) * b + r.uniform(0.5, 4) * r.standard_normal(8)
        rhos = np.array([0.0, 0.05, 0.125, 0.3, 0.6])
        LB, UB, bd = ag.fieller_rho_vec(a, b, rhos)
        for i, rho in enumerate(rhos):
            f = vc.fieller(a, b, rho0=rho)
            assert (f['kind'] == 'bounded') == bool(bd[i]) and (not bd[i] or (abs(f['LB'] - LB[i]) < 1e-9 and abs(f['UB'] - UB[i]) < 1e-9))
    assert ag.r19_sentence('A', {'meanK510': 'A', 'device': 'A', 'masked': 'A', 'F1': 'A'}) is None
    assert ag.r19_sentence('A', {'meanK510': 'A', 'device': 'E', 'masked': 'A', 'F1': 'A'}) == \
        "Under the device's first-index readout, the interval fell in region E instead."
    assert ag.r19_sentence('A', {'meanK510': 'E', 'device': 'A', 'masked': 'E', 'F1': 'E'}) == \
        "Under one neuron per class, a readout of trained neurons only and an average over five and ten shots, the interval fell in region E instead."
    assert ag.r19_sentence('B', {'meanK510': 'A', 'device': 'E', 'masked': 'E', 'F1': 'B'}) == \
        "Under the device's first-index readout, a readout of trained neurons only and an average over five and ten shots, the interval fell in regions E, E and A, respectively, instead."
    assert ag.r19_sentence('NL', {'meanK510': 'A'}) is None
    rej = lambda *ks: {k: {'verdict': 'rejected' if k in ks else 'not rejected'} for k in ('S7.1', 'S7.2', 'S7.3', 'S7.4')}
    assert ag.mechanism_clause('D', rej('S7.3', 'S7.4'), 0.1, False)[0] == ag.MECH_CLAUSES['software']
    assert ag.mechanism_clause('A', rej('S7.3', 'S7.4'), 0.9, True)[0] is None
    assert ag.mechanism_clause('C', rej('S7.4'), 0.6, True)[0] == ag.MECH_CLAUSES['hardware']
    assert ag.mechanism_clause('C', rej('S7.4'), 0.4, True)[0] is None and ag.mechanism_clause('C', rej('S7.4'), 0.6, False)[0] is None
    assert ag.mechanism_clause('B', {k: {'verdict': 'not tested'} for k in ('S7.3', 'S7.4')}, 0.9, True)[0] is None
    hw = np.array([10., 11, 9, 12, 10, 11, 9, 10]); sw = hw + 2 + 0.1 * r.standard_normal(8)
    s = ag.hwsw_systematic(hw, sw, sw + 0.3, sw - 0.2); assert s['systematic'] and s['mean_hw_minus_sw'] < 0
    s = ag.hwsw_systematic(hw, sw, sw + 3.0, sw - 0.2); assert s['ci_excludes_0'] and not s['systematic']
    s = ag.hwsw_systematic(hw, hw + 0.5 * r.standard_normal(8), hw, hw); assert not s['systematic'] or s['ci_excludes_0']
    nb = 35; y = np.repeat(np.arange(40), 6)
    for _ in range(20):
        S = r.integers(0, 6, (240, 40)).astype(np.float32)
        e = vc.evaluate(S, y, list(range(40)), list(range(nb)), list(range(nb, 40)))
        bcur, ncur = ag.bias_curve(S, y, nb, [0.0])
        assert abs(bcur[0] - e['base']['exp']) < 1e-12 and abs(ncur[0] - e['new']['exp']) < 1e-12
        isn = y >= nb
        assert abs(ag.tie_credit(S[isn][:, nb:], y[isn] - nb).mean() - e['within_new_exp']) < 1e-12
        bc, nc = ag.bias_curve(S, y, nb, np.linspace(-6, 6, 25))
        assert np.all(np.diff(bc) <= 1e-12) and np.all(np.diff(nc) >= -1e-12)
        assert ag.new_at_base(bc, nc, float(bc[12])) == nc[12] or abs(ag.new_at_base(bc, nc, float(bc[12])) - nc[12]) < 1e-9
    assert math.isnan(ag.new_at_base(np.array([0.2, 0.5]), np.array([0.9, 0.4]), 0.9))


@test('AGG end-to-end on a full synthetic tree: every section computed (none unavailable), scores used, regions and diagnostics consistent')
def uagg_full():
    d = copy_tree(full_tree('A', theta=0.8), 'e2e'); out = f'{d}/out'
    r = cli(['--synthetic', '--root', d, '--out-dir', out, '--boot-B', '2000'])
    assert r.returncode == 0, r.stderr[-3000:]
    S = json.load(open(f'{out}/summary_EOC.json')); D = json.load(open(f'{out}/decision.json'))
    def unav(x, path=''):
        if isinstance(x, dict):
            if 'unavailable' in x:
                return [path]
            return sum((unav(v, f'{path}.{k}') for k, v in x.items()), [])
        return []
    assert not unav(S), unav(S)
    for k in ('primary', 'key_secondaries', 'secondary_family', 'hw_sw', 'mechanism', 'rho', 'diagnostics', 'per_type', 'decomposition',
              'c0_sensitivity', 'margin_curves', 'test45', 'tables', 'five_q', 'chip_side', 'scores'):
        assert k in S, k
    assert S['secondary_family']['gate_open'] is True and all(v['verdict'] in ('rejected', 'not rejected') for v in S['secondary_family']['tests'].values())
    assert set(S['key_secondaries']['results']) == {'meanK510', 'device', 'masked', 'F1'}
    for k, v in S['key_secondaries']['results'].items():            # §11.1: key secondaries get their region at each rho of the grid
        assert set(v['region_by_rho']) == {str(r) for r in C['RHO_GRID']}, k
        assert v['region_by_rho'][str(C['RHO0'])] == v['region'], (k, v['region_by_rho'], v['region'])
    g = {x['rho']: x['region'] for x in S['rho']['grid']}
    assert g[0.125] == S['primary']['region']
    assert D['robust_label'] == ('robust' if all(g[x] == g[0.125] for x in g if x <= 0.2) else 'dependence-sensitive')
    assert S['diagnostics']['two_stage_bootstrap']['B'] == 2000 and S['diagnostics']['signflip_d_r0']['n_perm'] == 256
    assert 'never' in S['diagnostics']['label'] and len(S['diagnostics']['jackknife']['rows']) == 8
    assert len(S['decomposition']['steps']) == 3 * 8 and S['decomposition']['chain'][0] == 'continuous NCM(aug)'
    assert len(S['per_type']['rows']) == 40 and len({x['type'] for x in S['per_type']['rows']}) == 40
    # subclass covariate per new type, from the real manifest shape (classes[type]['subclass'])
    want = {}
    for f in range(8):
        m = json.load(open(f'{d}/manifests/EOC_f{f}.json')); sub = {t: c['subclass'] for t, c in m['classes'].items()}
        bs = {sub[t] for t in m['base_types']}
        want.update({t: sub[t] in bs for t in m['new_types']})
    assert {x['type']: x['shares_subclass_with_base'] for x in S['per_type']['rows']} == want
    sc = S['per_type']['subclass_covariate']; assert sc['n_flagged'] + sc['n_unflagged'] == 40 and sc['n_unknown'] == 0
    assert 0 < sc['n_flagged'] < 40
    # readouts are distinguishable in the synthetic tree; the primary reads seen.exp and per-repeat HA (not HA of means)
    j = json.load(open(f'{d}/EOC_f3/arms/F.json')); rr = [x for x in j['runs'] if x['K'] == 5 and x['mode'] == 'step']
    fin = [x['sessions'][-1]['test30'] for x in rr]
    assert all(e['seen']['new']['exp'] != e['all']['new']['exp'] and e['seen']['new']['exp'] != e['seen']['new']['argmax'] for e in fin)
    assert abs(S['primary']['chip_HA_fold'][3] - 100 * np.mean([e['seen']['HA']['exp'] for e in fin])) < 1e-9
    # §11.3 / §11.9 / §11.10 / PD-Avg.HA everywhere / secondary break-even (audit B-M4)
    pc = S['predict_classes']; assert pc['available'] and pc['all_equal_1'] and pc['complete']
    assert set(pc['per_fold_arm']) == {f'f{f}/{a}' for f in pc['folds'] for a in ('F', 'F1', 'C10', 'CR', 'F_file')}, pc['per_fold_arm']
    am = S['argmax_agreement']; assert am['F|F_sw']['mean_all'] > am['F_sw|F_sw_alt']['mean_all'] + 0.3
    assert abs(am['F|F_sw']['mean_all'] - (1 - 0.02 * (1 - 1 / 40))) < 0.03
    assert S['joint_reference']['available'] is False and 'not available' in S['joint_reference']['note']
    ef = S['efficiency']; assert abs(ef['fit_timing_fold0']['slope_s_per_sample'] - 0.0014) < 1e-9
    assert set(ef['per_arm']) == set(vf.CHIP_ARMS) and len(ef['per_arm']['F']['K5_seq']['mean_s_per_session']) == 6
    fq = S['five_q']; assert all(a_ in fq for a_ in vf.CHIP_ARMS) and all(f'host_aug:{h}' in fq for h in vf.HOST_HEADS)
    assert all('PD' in fq[k] and 'AvgHA' in fq[k] for k in fq if k not in ('F_minus_ncm_aug', 'definitions'))
    be = S['rho']['secondary_break_even_rho']; assert set(be) == {'S7.1', 'S7.2', 'S7.3', 'S7.4', 'grid_step'}
    assert S['test45']['label'] == 'descriptive (harder pool; not image-fresh, §1)'
    assert set(S['scores']['by_K']) == {'K5', 'K10'} and len(S['five_q']['F']['acc']) == 6
    assert S['primary']['precision']['expected_median_half_width']['sqrt'] > 0
    vcr = S['rho']['variance_components_row']; assert math.isfinite(vcr['sd_fold']) and vcr['R'] == 30
    # the modelled fold values are what the aggregate read back (exact repeat means)
    m = st.Model(dict(st.DEFAULT, theta=0.8)); want = [m.chip(f, 'F', 5, 'test30') for f in range(8)]
    assert np.allclose(S['primary']['chip_new_fold'], want, atol=1e-9) and np.allclose(S['primary']['host_new_fold'], [m.host(f, 5, 'test30') for f in range(8)], atol=1e-9)
    # Holm p-values agree with direct recomputation
    a, b = np.array(S['primary']['chip_new_fold']), np.array(S['primary']['host_new_fold'])
    assert abs(S['primary']['theta_new']['LB'] - vc.fieller(a - 2.5, b - 2.5)['LB']) < 1e-12
    assert S['primary']['S5a'] == vc.s5a(b - 2.5)


@test('AGG mechanism end-to-end: F_sw equal to F and both below the host -> software clause in a deficit region')
def uagg_mech():
    d = copy_tree(full_tree('mech', theta=0.55, A=25.0, sd_fold=0.2, sd_within=1.0,
                            theta_arm={'F_sw': 0.55, 'F_sw_alt': 0.55, 'F_sw_eps': 0.55}), 'mech')
    S, D = quiet(ag.run, ['--synthetic', '--root', d, '--out-dir', f'{d}/out', '--boot-B', '200', '--no-scores'])
    fam = S['secondary_family']['tests']
    assert D['region'] == 'C' and fam['S7.3']['verdict'] == 'rejected' and fam['S7.4']['verdict'] == 'rejected', (D['region'], fam)
    assert D['mechanism_clause'] == ag.MECH_CLAUSES['software'] and S['hw_sw']['systematic'] is False
    # hardware clause: F_sw well above F (rule fine in software), systematic, most of the gap in the SW -> HW step
    d2 = copy_tree(full_tree('mechhw', theta=0.55, A=25.0, sd_fold=0.2, sd_within=1.0,
                             theta_arm={'F_sw': 0.95, 'F_sw_alt': 0.95, 'F_sw_eps': 0.95}), 'mechhw')
    S2, D2 = quiet(ag.run, ['--synthetic', '--root', d2, '--out-dir', f'{d2}/out', '--boot-B', '200', '--no-scores'])
    f2 = S2['secondary_family']['tests']
    assert D2['region'] == 'C' and f2['S7.3']['verdict'] == 'not rejected' and S2['hw_sw']['systematic'], (D2['region'], f2, S2['hw_sw'])
    assert S2['hw_sw']['hw_share_of_gap'] > 0.5 and D2['mechanism_clause'] == ag.MECH_CLAUSES['hardware']


@test('AGG strict mode (real-run integrity checks) on synthetic trees: passes when complete; refuses on differing shots or a missing repeat; missing input raises')
def uagg_strict():
    base = full_tree('A', theta=0.8)
    d = copy_tree(base, 'strict'); args = ['--synthetic', '--root', d, '--out-dir', f'{d}/out', '--boot-B', '200', '--strict']
    r = cli(args); assert r.returncode == 0, r.stderr[-2000:]
    S = json.load(open(f'{d}/out/summary_EOC.json'))
    assert 'scores' in S and 'unavailable' not in json.dumps(S)
    j = json.load(open(f'{d}/EOC_f4/host/host_aug.json'))
    for x in j['runs']:
        if x['rep'] == 3 and x['K'] == 5 and x['mode'] == 'step':
            x['shots']['36'] = list(reversed(x['shots']['36']))
    json.dump(j, open(f'{d}/EOC_f4/host/host_aug.json', 'w'))
    r = cli(args); assert r.returncode == 2 and 'EOC_f4: F and host_aug K5 shots differ' in r.stderr, r.stderr[-500:]
    d2 = copy_tree(base, 'strict2'); j = json.load(open(f'{d2}/EOC_f1/arms/F.json'))
    j['runs'] = [x for x in j['runs'] if not (x['rep'] == 29 and x['K'] == 5 and x['mode'] == 'step')]
    json.dump(j, open(f'{d2}/EOC_f1/arms/F.json', 'w'))
    r = cli(['--synthetic', '--root', d2, '--out-dir', f'{d2}/out', '--strict'])
    assert r.returncode == 2 and 'repeats of arms/F.json' in r.stderr, r.stderr[-500:]
    d3 = copy_tree(base, 'strict3'); os.unlink(f'{d3}/EOC_f2/arms/F_sw_eps.json')
    try:
        quiet(ag.run, ['--synthetic', '--root', d3, '--out-dir', f'{d3}/out', '--strict', '--no-scores', '--boot-B', '10'])
        raise AssertionError('no raise')
    except ag.MissingInput as e:
        assert 'F_sw_eps.json' in str(e)
    S, _ = quiet(ag.run, ['--synthetic', '--root', d3, '--out-dir', f'{d3}/out', '--no-scores', '--boot-B', '10'])
    assert 'unavailable' in S['hw_sw']                     # non-strict synthetic mode marks the section instead


@test('AGG weight agreement (§11.3): known flip rates recovered from the *_weights.npz files; HW-SW minus SW-SW reference')
def uagg_weights():
    d = copy_tree(full_tree('A', theta=0.8), 'wagree')
    S, _ = quiet(ag.run, ['--synthetic', '--root', d, '--out-dir', f'{d}/out', '--boot-B', '200', '--no-scores'])
    w = S['weight_agreement']['by_case']
    assert set(w) == {'K5_step', 'K1_step', 'K10_step', 'K5_seq'}
    for case in w.values():
        assert abs(case['F|F_sw']['mean_all'] - 0.99) < 0.004 and abs(case['F1|F1_sw']['mean_all'] - 0.99) < 0.01
        assert abs(case['F_sw|F_sw_eps']['mean_all'] - (1 - 0.01 - 0.02 + 2 * 0.0002)) < 0.005
        assert abs(case['F_sw|F_sw_alt']['mean_all'] - 0.5) < 0.01
        assert case['hw_sw_minus_sw_alt']['lo'] > 0.4 and case['F|F_sw']['mean_trained'] > 0.98
    # bit_agreement on a hand case
    Wa = np.zeros((16, 3), np.int8); Wb = Wa.copy(); Wb[0, 0] = 1; Wb[1:5, 2] = 1
    pa, _ = vc.packbits_weights(Wa); pb, _ = vc.packbits_weights(Wb)
    r = ag.bit_agreement(pa, pb, np.array([1, 0, 0]), np.array([0, 0, 1]))
    assert abs(r['all'] - (48 - 5) / 48) < 1e-12 and abs(r['trained'] - (32 - 5) / 32) < 1e-12


@test('AGG post-run power (§11.11): seeded and deterministic, size near nominal at theta = r0, MDE consistent, winner-curse note on claims')
def uagg_postpower():
    r = np.random.default_rng(88)
    b = 2.5 + 17.5 * (1 + 0.32 * r.standard_normal(8)); a = 2.5 + 0.8 * (b - 2.5) + 1.5 * r.standard_normal(8)
    s = ag.fset(a, b, 2.5); p1 = ag.postrun_power(a, b, 2.5, s); p2 = ag.postrun_power(a, b, 2.5, s)
    assert p1 == p2 and p1['n_sim'] == 20000 and p1['seed'] == ag.POSTPOWER_SEED
    row = {x['theta']: x for x in p1['rows']}
    assert 0.018 <= row[0.8]['P_NI'] <= 0.032 and 0.018 <= row[1.0]['P_deficit'] <= 0.032
    assert row[0.6]['P_deficit'] > row[0.8]['P_deficit'] > row[1.0]['P_deficit']
    m = p1['mde_deficit']; assert 0 < m['theta_at_80pct'] < 1 and abs(m['MDE_points'] - (1 - m['theta_at_80pct']) * p1['A_obs']) < 1e-9
    wc = ag.winners_curse(dict(kind='bounded', LB=0.7, UB=0.95), {'S7.1': {'verdict': 'rejected'}, 'S7.2': {'verdict': 'not rejected'}})
    assert wc['applies'] and wc['claims'] == ['deficit (UB < 1)', 'S7.1 Holm-rejected'] and 'winner' in wc['note']
    wc = ag.winners_curse(dict(kind='bounded', LB=0.7, UB=1.1), None); assert not wc['applies'] and wc['note'] is None
    assert ag.winners_curse(dict(kind='unbounded', LB=-math.inf, UB=math.inf), None)['applies'] is False


@test('AGG predict_classes check: every hw arm x fold listed; a missing arm or keyless row is reported, and refused in strict mode')
def uagg_pc():
    class T:
        def __init__(self, d): self.d = d
        def has(self, f, rel): return (f, rel) in self.d
        def load(self, f, rel): return self.d[(f, rel)]
    arms = ('F', 'F1', 'C10', 'CR', 'F_file')
    full = {(f, f'arms/{a}.json'): {'runs': [{'predict_classes_agree': 1.0}] * 3} for f in (0, 1) for a in arms}
    r = ag.predict_classes_check(T(full), [0, 1], strict=True)
    assert r['complete'] and r['n_rows'] == 30 and r['n_fold_arm'] == 10 and r['all_equal_1']
    gap = dict(full); del gap[(0, 'arms/C10.json')]
    r = ag.predict_classes_check(T(gap), [0, 1]); assert not r['complete'] and r['missing_arms'] == ['f0/C10']
    kl = dict(full); kl[(1, 'arms/CR.json')] = {'runs': [{'predict_classes_agree': 1.0}, {}]}
    r = ag.predict_classes_check(T(kl), [0, 1]); assert not r['complete'] and r['rows_without_key'][0]['fold_arm'] == 'f1/CR'
    lo = dict(full); lo[(1, 'arms/F1.json')] = {'runs': [{'predict_classes_agree': 0.99}]}
    for t in (gap, kl, lo):
        try:
            ag.predict_classes_check(T(t), [0, 1], strict=True); raise AssertionError('strict did not refuse')
        except ag.Refuse:
            pass


@test('AGG strict JSON: summary and decision contain no NaN/Infinity tokens; non-finite values become null + <key>_nonfinite')
def uagg_strictjson():
    x = dict(a=float('inf'), b=[1.0, float('nan'), -float('inf')], c=dict(d=np.float64('nan'), e=np.array([1.0, np.inf])), f=2,
             g=[[float('nan')]], h='x')
    y = ag.strict_json(x); json.dumps(y, allow_nan=False)
    assert y['a'] is None and y['a_nonfinite'] == 'inf' and y['b'] == [1.0, None, None] and y['b_nonfinite'] == {'1': 'nan', '2': '-inf'}
    assert y['c']['d'] is None and y['c']['d_nonfinite'] == 'nan' and y['c']['e'] == [1.0, None] and y['c']['e_nonfinite'] == {'1': 'inf'}
    assert y['f'] == 2 and y['g'] == [[None]] and y['h'] == 'x'
    # an unbounded primary set and NaN p-values end up as strict JSON on disk
    d = copy_tree(full_tree('lowA', theta=0.8, A=3.0, sd_fold=0.5, sd_within=0.5), 'sjson'); out = f'{d}/out'
    r = cli(['--synthetic', '--root', d, '--out-dir', out, '--boot-B', '200'])
    assert r.returncode == 0, r.stderr[-2000:]
    def bad(_):
        raise ValueError('non-strict token')
    for fn in ('summary_EOC.json', 'decision.json'):
        txt = open(f'{out}/{fn}').read()
        json.loads(txt, parse_constant=bad)
        assert not re.search(r'\b(NaN|Infinity)\b', txt), fn
    S = json.load(open(f'{out}/summary_EOC.json'))
    assert '_nonfinite' in json.dumps(S)


@test('S5(b) positive control and its direction: K5 > K1 holds by default; fails when K1 equals or exceeds K5')
def us5b():
    for tag, kf, want in (('s5b_ok', {1: 0.6, 5: 1.0, 10: 1.25}, True), ('s5b_eq', {1: 1.0, 5: 1.0, 10: 1.25}, False),
                          ('s5b_rev', {1: 1.3, 5: 1.0, 10: 1.25}, False)):
        d = tmpdir(tag); st.FAST_IO[0] = True
        try:
            st.make_tree(d, primary_only=True, primary_cases=((1, 'step'), (5, 'step')), kfac=kf)
        finally:
            st.FAST_IO[0] = False
        S, D = quiet(ag.run, ['--synthetic', '--root', d, '--out-dir', f'{d}/out', '--primary-only'])
        s5b = S['primary']['S5b']; assert s5b['holds'] is want and D['S5b'] is want, (tag, s5b)
        if tag == 's5b_rev':
            assert s5b['mean_K5_minus_K1'] < 0 and s5b['p'] > 0.5
    b5 = np.array([20., 22, 18, 21, 19, 23, 20, 21]); b1 = b5 - 3 + 0.5 * np.arange(8) % 2
    t = vc.corrected_t(b5 - b1); assert t['p_greater'] < 0.025


@test('AGG strict mode: manifest without subclass map refuses; a file changed after DONE refuses; power.json unreadable refuses; joint file read')
def uagg_strict2():
    base = full_tree('A', theta=0.8)
    d = copy_tree(base, 'st_man'); m = json.load(open(f'{d}/manifests/EOC_f2.json'))
    for t in m['classes']:
        m['classes'][t].pop('subclass')
    json.dump(m, open(f'{d}/manifests/EOC_f2.json', 'w'))
    r = cli(['--synthetic', '--root', d, '--out-dir', f'{d}/out', '--strict', '--no-scores', '--boot-B', '10'])
    assert r.returncode == 2 and 'subclass map empty' in r.stderr, r.stderr[-500:]
    d2 = copy_tree(base, 'st_hash'); j = json.load(open(f'{d2}/EOC_f6/host/host_plain.json')); j['config']['touched'] = 1
    json.dump(j, open(f'{d2}/EOC_f6/host/host_plain.json', 'w'))
    r = cli(['--synthetic', '--root', d2, '--out-dir', f'{d2}/out', '--strict', '--no-scores', '--boot-B', '10'])
    assert r.returncode == 2 and 'EOC_f6/host/host_plain.json: SHA-256 differs' in r.stderr, r.stderr[-500:]
    d3 = copy_tree(base, 'st_joint'); slices = {}
    for f in range(8):
        e = dict(base={'exp': 0.9}, new={'exp': 0.8}, all={'exp': 0.88}, HA={'exp': 0.85})
        slices[str(f)] = dict(new_types=[], head=e, ncm_binary=e)
    os.makedirs(f'{d3}/JOINT'); json.dump(dict(kind='joint_reference', ceil=0.5, n_train_per_class=160, folds=slices,
                                               all40=dict(head={'all': {'exp': 0.9}}, ncm_binary={'all': {'exp': 0.7}})), open(f'{d3}/JOINT/joint_reference.json', 'w'))
    S, _ = quiet(ag.run, ['--synthetic', '--root', d3, '--out-dir', f'{d3}/out', '--strict', '--no-scores', '--boot-B', '10'])
    js = S['joint_reference']; assert js['available'] and abs(js['head_mean']['new'] - 80) < 1e-9 and abs(js['ncm_binary_all40'] - 70) < 1e-9
    assert 'JOINT/joint_reference.json' in S['inputs_sha256'] and 'manifests/EOC_f0.json' in S['inputs_sha256']
    saved = ag.POWER_JSON; ag.POWER_JSON = f'{d3}/absent_power.json'
    try:
        try:
            quiet(ag.run, ['--synthetic', '--root', d3, '--out-dir', f'{d3}/out2', '--strict', '--no-scores', '--boot-B', '10'])
            raise AssertionError('no refusal')
        except ag.Refuse as e:
            assert 'power.json unreadable' in str(e)
        S, _ = quiet(ag.run, ['--synthetic', '--root', d3, '--out-dir', f'{d3}/out3', '--no-scores', '--boot-B', '10'])
        assert 'synthetic only' in S['primary']['precision']['note']
    finally:
        ag.POWER_JSON = saved


if __name__ == '__main__':
    only = sys.argv[1:] or None
    sys.exit(run_all(globals(), only=only))
