"""V7 freeze writer (protocol §16, G6). Writes docs/paper/evidence/v7_prereg/FREEZE_V7.sha256:
line 1 '# frozen_at <ISO 8601 UTC with Z>' (read by v7_common.freeze_time), then 'sha256  path' lines (paths relative to
the repo; the vendor model absolute) for: the protocol, the schema, every V7 script and test, the manifests, power.json,
the constants block, the pre-freeze evidence files cited by the protocol, the vendor .h5 and a pip freeze of the venv.
Refuses to overwrite an existing freeze file. Run: python exp/v7_freeze.py [--dry-run]"""
import os, sys, glob, subprocess, datetime, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc

R = vc.REPO


def members():
    pats = ['docs/paper/FROZEN_PROTOCOL_V7.md', 'exp/V7_SCHEMA.md', 'exp/v7_*.py', 'exp/*_v7.py', 'exp/run_v7.py',
            'exp/v7_tests/*.py', 'exp/novel_data.py', 'exp/v7_feasibility/f6p_prep.py', 'exp/v7_feasibility/f7_extract_crash.py',
            'exp/v7_feasibility/f8_quantiser.py', 'exp/v7_feasibility/f15_f2p.py',
            'runs_v7/manifests/EOC_f*.json', 'runs_v7/manifests/JOINT.json',
            'docs/paper/evidence/v7_prereg/power.json', 'docs/paper/evidence/v7_prereg/v7_constants_block.json',
            'docs/paper/evidence/v7_prereg/pixel_dups_15deg.json', 'docs/paper/evidence/v7_prereg/v7_pool_overlap.json',
            'docs/paper/evidence/v7_prereg/pip_freeze.txt', 'docs/paper/evidence/v7_pilot/pilot_finetune_f0.json',
            'docs/paper/evidence/v7_feasibility/F15_F2p.json', 'docs/paper/evidence/v7_feasibility/T-C3.json',
            'docs/paper/evidence/v7_feasibility/F6p.json', 'docs/paper/evidence/v7_feasibility/F7.json',
            'docs/paper/evidence/v7_feasibility/F7_pinned.json', 'docs/paper/evidence/v7_feasibility/F8.json',
            'docs/paper/evidence/v7_feasibility/S2.json']
    out = []
    for p in pats:
        hits = sorted(glob.glob(f'{R}/{p}'))
        if not hits:
            raise SystemExit(f'freeze member missing: {p}')
        out += [os.path.relpath(h, R) for h in hits if os.path.isfile(h)]
    return sorted(set(out)) + [vc.VENDOR_H5]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true'); A = ap.parse_args(argv)
    if os.path.exists(vc.FREEZE_FILE) and not A.dry_run:
        raise SystemExit(f'refusing to overwrite {vc.FREEZE_FILE}')
    pip = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True).stdout
    pf = f'{vc.PREREG}/pip_freeze.txt'
    if not A.dry_run:
        vc.atomic_write(pf, lambda p: open(p, 'w').write(pip))
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')
    lines = [f'# frozen_at {now}'] + [f'{vc.sha256_file(p if os.path.isabs(p) else f"{R}/{p}")}  {p}' for p in members()]
    if A.dry_run:
        print('\n'.join(lines[:3] + [f'... {len(lines) - 1} members']))
        return 0
    vc.atomic_write(vc.FREEZE_FILE, lambda p: open(p, 'w').write('\n'.join(lines) + '\n'))
    vc.verify_freeze()
    print(f'frozen: {vc.FREEZE_FILE} ({len(lines) - 1} members), sha256 {vc.sha256_file(vc.FREEZE_FILE)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
