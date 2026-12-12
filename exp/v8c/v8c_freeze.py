"""V8-C freeze (ADDENDUM_V8C.md section 11). NOT RUN IN THE DRAFT. The main session runs it after the pre-freeze checks.
Writes docs/paper/evidence/v8c/FREEZE_V8C.sha256 (first line '# frozen_at <UTC>'), one 'sha256  path' line per file:
the protocol, the V8-C code and config, the reused V7 modules (unchanged; their hashes must equal FREEZE_V7.sha256's),
the inputs that fix the test pool (candidate_lists.json, exposure_audit.json, universe_sha1.npz), the power file, the
pre-freeze evidence (P0_swcheck.json, selftest.json, manifest_check.json), the manifests runs_v8c/manifests/EOC_f*.json,
the vendor .h5 and the pip freeze, and the board copies' list (board/CODE_SHA256SUMS is generated here).
Refuses: F_sep PLACEHOLDER; a reused V7 file whose hash differs from FREEZE_V7; missing P0 PASS or selftest PASS;
manifests not byte-identical to a fresh names-only rebuild; an existing freeze file.
Then: timestamp the hash of FREEZE_V8C.sha256 with exp/freeze_stamp.sh (FreeTSA + OpenTimestamps), log in GATE_LOG.
Run: python exp/v8c/v8c_freeze.py [--check-only]"""
import os, sys, json, time, argparse, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, EXP)
import v8c_common as v8
vc = v8.apply()

V7_REUSED = ['exp/v7_common.py', 'exp/v7_data.py', 'exp/v7_make_manifests.py', 'exp/pt_finetune_v7.py', 'exp/extract_features_v7.py',
             'exp/extract_continuous_v7.py', 'exp/fscil_chip_v7.py', 'exp/host_baselines_v7.py', 'exp/run_v7.py',
             'exp/v7_aggregate.py', 'exp/v7_validate_fold.py', 'exp/novel_data.py']
P3_REUSED = ['exp/v7_posthoc.py', 'exp/v7_posthoc_p3_tune_rule.py', 'exp/v7_posthoc_p3_common.py', 'docs/paper/evidence/review_pubscope/scripts/rule_core.py',
             'docs/paper/evidence/review_pubscope/scripts/pseudo_frontier_diag.py', 'docs/paper/evidence/review_pubscope/scripts/rule_sweep_tune.py']
V8_CODE = ['v8c_common.py', 'v8c_config.json', 'v8c_make_manifests.py', 'v8c_arrays.py', 'v8c_launch.py', 'v8c_extract_sw.py',
           'v8c_alias45.py', 'v8c_host.py', 'v8c_arms.py', 'v8c_export_board.py', 'v8c_p0_swcheck.py', 'v8c_run.py', 'v8c_validate.py',
           'v8c_analysis.py', 'v8c_power.py', 'v8c_selftest.py', 'v8c_freeze.py', 'v8c_fx_export.py', 'v8c_fx_assemble.py', 'v8c_fsep.py', 'v8c_b0prime_export.py', 'board/v8c_board_b0prime.py',
           'board/v8c_board_bitcheck.py', 'board/v8c_board_extract.py',
           'board/run_v8c_board.sh', 'board/sched_v8c_board.sh', 'board/sync_v8c.sh']
BOARD_COPY = ['exp/v7_common.py', 'exp/fscil_chip_v7.py', 'exp/v8c/v8c_arms.py', 'exp/v8c/v8c_config.json',
              'exp/v8c/board/v8c_board_bitcheck.py', 'exp/v8c/board/v8c_board_extract.py', 'exp/v8c/board/v8c_board_b0prime.py', 'exp/v8c/board/run_v8c_board.sh', 'exp/v8c/board/sched_v8c_board.sh']
EVID = ['docs/paper/evidence/v8c/ADDENDUM_V8C.md', 'docs/paper/evidence/v8c/dry/DRY_RUN.md', 'docs/paper/evidence/v8c/power_v8c_confirm.json',
        'docs/paper/evidence/v8c/P0_swcheck.json', 'docs/paper/evidence/v8c/dry/selftest.json',
        'docs/paper/evidence/v8c_prep/candidate_lists.json', 'docs/paper/evidence/v8c_prep/exposure_audit.json',
        'docs/paper/evidence/v8c_prep/universe_sha1.npz', 'docs/paper/evidence/v8c_prep/power_v8c.json',
        'docs/paper/evidence/v7_prereg/pip_freeze.txt', 'docs/paper/evidence/v7_posthoc_p3/p3.json',
        'docs/paper/evidence/v7_posthoc_p3/FREEZE_P3.sha256', 'docs/paper/evidence/v7_posthoc_p3/select_rule.json',
        'docs/paper/evidence/v8c_prep/scripts/power_v8c.py', 'exp/freeze_stamp.sh', 'exp/addendum_energy/r2_run.py',
        'docs/paper/evidence/chip_move/V7_RESULT_HASHES_from_GATE_LOG.sha256', 'docs/paper/evidence/v8c/VERIFY_prefreeze.md']


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--check-only', action='store_true'); A = ap.parse_args(argv)
    c = v8.cfg(); errs = []
    if c['F_sep']['status'] not in ('specified', 'dropped'):
        errs.append('F_sep is still a PLACEHOLDER')
    v7 = {l.split(None, 1)[1].strip(): l.split()[0] for l in open(f'{vc.REPO}/docs/paper/evidence/v7_prereg/FREEZE_V7.sha256') if l.strip() and not l.startswith('#')}
    for p in V7_REUSED:
        if v7.get(p) != vc.sha256_file(f'{vc.REPO}/{p}'):          # m-1: a file missing from FREEZE_V7 is an error too
            errs.append(f'reused V7 file missing from or differing from FREEZE_V7: {p}')
    p3 = {l.split(None, 1)[1].strip(): l.split()[0] for l in open(f'{vc.REPO}/docs/paper/evidence/v7_posthoc_p3/FREEZE_P3.sha256') if l.strip() and not l.startswith('#')}
    for p in P3_REUSED:
        if p3.get(p) != vc.sha256_file(f'{vc.REPO}/{p}'):
            errs.append(f'reused P3 file missing from or differing from FREEZE_P3: {p}')
    for p, key in (('docs/paper/evidence/v8c/P0_swcheck.json', 'PASS'), ('docs/paper/evidence/v8c/dry/selftest.json', 'PASS')):
        if not os.path.exists(f'{vc.REPO}/{p}') or not json.load(open(f'{vc.REPO}/{p}')).get(key):
            errs.append(f'{p}: missing or not PASS')
    mdir = f'{v8.RUNS8}/manifests'
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([sys.executable, f'{HERE}/v8c_make_manifests.py', '--out', td], check=True, cwd=vc.REPO)
        for f in range(8):
            a, b = f'{mdir}/EOC_f{f}.json', f'{td}/EOC_f{f}.json'
            if not os.path.exists(a) or vc.sha256_file(a) != vc.sha256_file(b):
                errs.append(f'manifest EOC_f{f} missing or not reproducible')
    if os.path.exists(v8.FREEZE8):
        errs.append('freeze file exists')
    if errs or A.check_only:
        print('\n'.join(errs) or 'all freeze preconditions hold'); return 1 if errs else 0
    with open(f'{HERE}/board/CODE_SHA256SUMS', 'w') as fh:
        for p in BOARD_COPY:
            fh.write(f'{vc.sha256_file(f"{vc.REPO}/{p}")}  {os.path.basename(p)}\n')
    files = EVID + [f'exp/v8c/{p}' for p in V8_CODE + ['board/CODE_SHA256SUMS']] + V7_REUSED + P3_REUSED + \
        [os.path.relpath(f'{mdir}/EOC_f{f}.json', vc.REPO) for f in range(8)] + [os.path.relpath(f'{mdir}/manifest_check.json', vc.REPO)]
    lines = [f'# frozen_at {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}']
    lines += [f'{vc.sha256_file(f"{vc.REPO}/{p}")}  {p}' for p in files] + [f'{vc.sha256_file(vc.VENDOR_H5)}  {vc.VENDOR_H5}']
    open(v8.FREEZE8, 'w').write('\n'.join(lines) + '\n')
    print(f'written {v8.FREEZE8}; next: exp/freeze_stamp.sh on it, GATE_LOG entry'); return 0


if __name__ == '__main__':
    sys.exit(main())
