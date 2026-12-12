"""Minimal test harness for V7 (pytest is not assumed). Each test file calls run_all(globals()); exit code = failures."""
import sys, time, traceback

PY = '/home/umut/DEV/neuromorphic/venv/bin/python'
_TESTS = []


class Skip(Exception):
    """Raise inside a test to report SKIP (never counted as PASS)."""


def test(name):
    def deco(fn):
        _TESTS.append((name, fn)); return fn
    return deco


def run_all(g=None, only=None):
    fails = ran = skipped = 0
    for name, fn in _TESTS:
        if only and not any(name.startswith(o) for o in only):
            continue
        t0 = time.perf_counter(); ran += 1
        try:
            fn(); print(f'PASS  {name}  ({time.perf_counter() - t0:.1f}s)', flush=True)
        except Skip as e:
            skipped += 1; print(f'SKIP  {name}  ({e})', flush=True)
        except Exception:
            fails += 1; print(f'FAIL  {name}  ({time.perf_counter() - t0:.1f}s)', flush=True); traceback.print_exc()
    print(f'{ran - fails - skipped}/{ran} passed, {skipped} skipped', flush=True)
    return min(fails, 1)


if __name__ == '__main__':
    print(__doc__)


def evidence_out(path):
    """PREFREEZE MAJOR-B: tests write a frozen evidence file only with V7_WRITE_EVIDENCE=1 and only before the freeze;
    otherwise the record goes to runs_v7/tmp/test_evidence/ (the frozen bytes are never touched by a re-run)."""
    import os, v7_common as vc
    if os.environ.get('V7_WRITE_EVIDENCE') == '1':
        if os.path.exists(vc.FREEZE_FILE):
            raise RuntimeError(f'V7_WRITE_EVIDENCE=1 after the freeze would rewrite a frozen file: {path}')
        return path
    d = f'{vc.RUNS}/tmp/test_evidence'; os.makedirs(d, exist_ok=True)
    return f'{d}/{os.path.basename(path)}'
