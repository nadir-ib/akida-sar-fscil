"""Addendum V7-M freeze writer (run by the author, not by Stage 1). Writes docs/paper/evidence/v7_addendum/mstar/FREEZE_M.sha256:
line 1 '# frozen_at <ISO 8601 UTC with Z>' (read by v7_common.freeze_time), then 'sha256  path' lines for: the addendum
text, the manifest, every addendum script and test, every V7 module the addendum imports (unchanged frozen code and
the post hoc helpers), the V6 constant module mstar_data.py, the V7 test harness imported by the addendum tests, the V7 freeze file itself and
the vendor .h5.
Refuses to overwrite an existing freeze file and refuses to run if any frozen V7 file fails its V7 hash.
The author then timestamps the SHA-256 of FREEZE_M.sha256 (OpenTimestamps + FreeTSA) before build_arrays.py runs.
Run: python exp/addendum_mstar/freeze_m.py [--dry-run]"""
import os, sys, glob, datetime, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mstar_common as mc
import v7_common as vc

R = mc.REPO
V7_IMPORTED = ['exp/v7_common.py', 'exp/v7_data.py', 'exp/pt_finetune_v7.py', 'exp/extract_features_v7.py',
               'exp/extract_continuous_v7.py', 'exp/fscil_chip_v7.py', 'exp/host_baselines_v7.py', 'exp/v7_aggregate.py',
               'exp/v7_validate_fold.py', 'exp/v7_posthoc.py', 'exp/mstar_data.py',
               'docs/paper/evidence/v7_prereg/FREEZE_V7.sha256', 'exp/v7_tests/harness.py']


def members():
    pats = ['docs/paper/evidence/v7_addendum/ADDENDUM_V7_M.md', 'docs/paper/evidence/v7_addendum/mstar/manifest_M.json',
            'exp/addendum_mstar/*.py', 'exp/addendum_mstar/*.sh', 'exp/addendum_mstar/tests/*.py'] + V7_IMPORTED
    out = []
    for p in pats:
        hits = sorted(glob.glob(f'{R}/{p}'))
        if not hits:
            raise SystemExit(f'freeze member missing: {p}')
        out += [os.path.relpath(h, R) for h in hits if os.path.isfile(h)]
    return sorted(set(out)) + [vc.VENDOR_H5]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default=mc.FREEZE_M); A = ap.parse_args(argv)
    if os.path.exists(A.out) and not A.dry_run:
        raise SystemExit(f'refusing to overwrite {A.out}')
    vc.verify_freeze()                                         # the frozen V7 code the addendum imports is unchanged
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')
    lines = [f'# frozen_at {now}'] + [f'{vc.sha256_file(p if os.path.isabs(p) else f"{R}/{p}")}  {p}' for p in members()]
    if A.dry_run:
        print('\n'.join(lines[1:])); print(f'... {len(lines) - 1} members (dry run; nothing written)')
        return 0
    vc.atomic_write(A.out, lambda p: open(p, 'w').write('\n'.join(lines) + '\n'))
    mc.verify_freeze_m(freeze_file=A.out)
    print(f'frozen: {A.out} ({len(lines) - 1} members), sha256 {vc.sha256_file(A.out)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
