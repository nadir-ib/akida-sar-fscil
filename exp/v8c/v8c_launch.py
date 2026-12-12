"""Run an UNCHANGED V7 step script under V8-C settings (precedent: exp/addendum_energy/r2_run.py).
The only change is made in this process before the script runs: v8c_common.apply() points v7_common at runs_v8c/,
FREEZE_V8C.sha256, DEVIATIONS_V8C.md and fold-seed base 20280, and --ft-seed sets C['FT']['seed']. The V7 script is
then executed with runpy as __main__, so its own verify_freeze(script=__file__) checks the V8-C freeze file, in which
it is listed with its V7 hash.
Run: python exp/v8c/v8c_launch.py [--ft-seed N] [--root R] SCRIPT.py [script args...]"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import v8c_common as v8

ALLOWED = ('pt_finetune_v7.py', 'extract_continuous_v7.py', 'host_baselines_v7.py')


def main():
    a = sys.argv[1:]; ft = root = None
    while a and a[0].startswith('--'):
        if a[0] == '--ft-seed':
            ft = int(a[1]); a = a[2:]
        elif a[0] == '--root':
            root = a[1]; a = a[2:]
        else:
            raise SystemExit(f'unknown launcher option {a[0]}')
    script = os.path.abspath(a[0])
    if os.path.basename(script) not in ALLOWED or os.path.dirname(script) != v8.EXP:
        raise SystemExit(f'not an allowed V7 step script: {script}')
    if os.path.basename(script) == 'pt_finetune_v7.py' and ft is None:
        raise SystemExit('pt_finetune_v7.py needs --ft-seed (V8-C fixes one seed per backbone)')
    v8.apply(ft_seed_value=ft, root=root)
    sys.argv = [script] + a[1:]
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
