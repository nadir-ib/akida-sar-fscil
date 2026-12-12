"""V7 runner (c1 PLAN §4.13, §5 G7 order; FINAL_PLAN A11.7, A12; protocol §15). Python instead of bash so that the
retry and failure rules are testable (S-7). Idempotent: after a reboot the same command resumes.
- Starts with verify_freeze() (real runs); every child runs under `taskset -c CPU_AFFINITY` (protocol §15.5).
- A step is skipped when its output validates. Retries only on a signal (rc < 0) or a timeout (rc 124) or a held chip
  lock (rc 75): <= 5 for chip steps, <= 3 for CPU steps. rc > 0 -> <out>.FAILED with the last 50 log lines; the fold
  is FAILED and the runner moves on. After all folds: one extra cycle for FAILED folds, then FAILED is final.
- Two workers: PREP (arrays, fine-tune of every fold, then the joint reference) and FOLD (waits for PREP_OK with a
  deadline, then occupancy grid, C-lite choice, extraction, continuous extraction, host tuning, software arms, hardware
  arms, host heads, validation -> DONE/FAILED). At DONE the SHA-256 of every result file is appended to GATE_LOG.
- Prints progress only. Logs: <root>/logs/.
Real:  python exp/run_v7.py
Tests: python exp/run_v7.py --root DIR --synthetic-features SRC --folds 0,1 [--fault STEP=rc] (no freeze, no prep)"""
import os, sys, json, time, argparse, subprocess, threading, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc

C = vc.C
EXP = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CHIP_TRIES, CPU_TRIES = 5, 3                   # attempts (first try included)
CHIP_TIMEOUT_S = 2 * 3600                      # protocol §15.1: 2 h per chip step attempt
JOINT_TIMEOUT_S = 72 * 3600                    # per attempt; the joint script retries its own sub-steps inside it
SW_ARMS = ('F_sw', 'F_sw_alt', 'F_sw_eps', 'F1_sw', 'C10_sw')
HW_ARMS = ('F', 'F1', 'C10', 'CR', 'F_file')
HOST_RUNS = (('host_plain', []), ('host_aug', ['--aug-shots']), ('host_plain_file', ['--shot-mode', 'file']),
             ('host_aug_file', ['--aug-shots', '--shot-mode', 'file']))
_print_lock = threading.Lock()


def say(msg):
    with _print_lock:
        print(time.strftime('%m-%d %H:%M:%S'), msg, flush=True)


class StepFailed(RuntimeError):
    pass


class Runner:
    def __init__(self, root, real, faults=None, prep_deadline_s=12 * 3600, gate_log=None):
        self.root, self.real, self.faults = root, real, dict(faults or {})
        self.prep_deadline_s = prep_deadline_s
        self.gate_log = gate_log or f'{vc.REPO}/docs/paper/manuscript/GATE_LOG.md'
        self.logs = f'{root}/logs'; os.makedirs(self.logs, exist_ok=True); os.makedirs(f'{root}/tmp', exist_ok=True)
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='3',
                        TMPDIR=f'{root}/tmp', PYTHONUNBUFFERED='1')

    def step(self, name, out, cmd, chip, timeout_s, log):
        """Run one step unless its output validates. Returns normally or raises StepFailed."""
        if vc.validate_output(out):
            return 'skip'
        if os.path.exists(f'{out}.FAILED'):                      # final until the extra cycle renames it (§15.1)
            raise StepFailed(f'{name} previously FAILED')
        tries = CHIP_TRIES if chip else CPU_TRIES
        full = ['taskset', '-c', C['CPU_AFFINITY'], 'timeout', str(int(timeout_s)), PY] + cmd
        for t in range(1, tries + 1):
            inj = self.faults.get(name)
            if inj is not None:                                  # S-7 fault injection (tests only)
                if inj == 'sigsegv_once':
                    self.faults.pop(name); rc = -11
                else:
                    rc = int(inj)
            else:
                with open(log, 'a') as lf:
                    lf.write(f'\n### {time.strftime("%F %T")} {name} try {t}: {" ".join(full)}\n'); lf.flush()
                    rc = subprocess.run(full, cwd=vc.REPO, env=self.env, stdout=lf, stderr=subprocess.STDOUT).returncode
                    # `timeout` reports a killed child as 128+signal; a signal inside the child is 128+sig too
                    if rc > 128:
                        rc = -(rc - 128)
            if rc == 0 and vc.validate_output(out):
                return 'ok'
            if rc == 0:
                rc = 1                                           # exited 0 but no valid output: a real error
            if rc < 0 or rc in (124, 75):
                say(f'  retry {name} rc={rc} (try {t}/{tries})'); time.sleep(5 if rc != 75 else 60); continue
            break
        tail = open(log).read().splitlines()[-50:] if os.path.exists(log) else []
        vc.atomic_json(f'{out}.FAILED', dict(step=name, rc=rc, tries=t, time=time.strftime('%F %T'), log_tail=tail))
        raise StepFailed(f'{name} rc={rc}')

    # ---------------------------------------------------------------- PREP worker
    def frz(self):
        return ['--require-freeze'] if self.real else []

    def check_backbones(self):
        """D-10/A12 (REAUDIT MAJOR-2): no fold or JOINT backbone may predate the fixed freeze time, and each must record
        the freeze-file SHA it was trained under. Raises an ordinary exception (caught by the prep worker)."""
        if not self.real:
            return
        import v7_data as vd
        for h in vd.assert_backbones_after_freeze(self.root):
            man = json.load(open(os.path.join(os.path.dirname(h), 'manifest.json')))
            if not man.get('freeze_sha256'):
                raise vc.FreezeError(f'backbone without freeze provenance: {h}')

    def prep_fold(self, f):
        fd = f'{self.root}/EOC_f{f}'; log = f'{self.logs}/f{f}_prep.log'
        self.step('arrays', f'{fd}/arrays.npz', [f'{EXP}/atrnet_pipeline_v7.py', str(f)], False, 4 * 3600, log)
        self.step('finetune', f'{fd}/B1ft', [f'{EXP}/pt_finetune_v7.py', fd] + self.frz(), False, 8 * 3600, log)
        self.check_backbones()
        if not os.path.exists(f'{fd}/PREP_OK'):
            raise StepFailed('PREP_OK missing after a completed fine-tune')

    def joint_step(self):
        try:
            self.step('joint', f'{self.root}/JOINT/joint_reference.json', [f'{EXP}/v7_joint_reference.py'] + self.frz(), False,
                      JOINT_TIMEOUT_S, f'{self.logs}/joint.log')
        except Exception as e:
            say(f'joint reference FAILED ({e})')

    def prep_worker(self, folds, joint):
        for f in folds:
            try:
                self.prep_fold(f)
            except Exception as e:                                # never let the prep thread die silently
                vc.atomic_json(f'{self.root}/EOC_f{f}/PREP_FAILED', dict(reason=f'{type(e).__name__}: {e}'))
                say(f'fold {f}: prep FAILED ({e})')
        if joint:
            self.joint_step()

    # ---------------------------------------------------------------- FOLD worker
    def fold_steps(self, f, synthetic_src=None):
        fd = f'{self.root}/EOC_f{f}'; log = f'{self.logs}/f{f}.log'
        feat, cont = f'{fd}/feat/f_clite.npz', f'{fd}/feat/c_cont.npz'
        frz = self.frz()
        if synthetic_src is None:
            t0 = time.monotonic()
            while not os.path.exists(f'{fd}/PREP_OK'):
                if os.path.exists(f'{fd}/PREP_FAILED') or time.monotonic() - t0 > self.prep_deadline_s:
                    raise StepFailed('prep failed or PREP_OK deadline passed')
                time.sleep(min(30, max(1, self.prep_deadline_s / 4)))
            for c in C['CEIL_GRID']:
                self.step(f'occ_{c}', f'{fd}/occ/occ_{c}.json', [f'{EXP}/extract_features_v7.py', fd, '--train-only', '--ceil', str(c),
                          '--out', f'{fd}/occ/occ_{c}.json'] + frz, True, CHIP_TIMEOUT_S, log)
            self.step('choose', f'{fd}/occ/clite_choice.json', [f'{EXP}/extract_features_v7.py', '--choose', f'{fd}/occ'] + frz, False, 600, log)
            self.step('features', feat, [f'{EXP}/extract_features_v7.py', fd, '--clite', f'{fd}/occ/clite_choice.json', '--out', feat] + frz,
                      True, CHIP_TIMEOUT_S, log)
            self.step('continuous', cont, [f'{EXP}/extract_continuous_v7.py', fd, '--out', cont] + frz, False, 4 * 3600, log)
        else:
            os.makedirs(f'{fd}/feat', exist_ok=True)
            for src, dst in ((f'{synthetic_src}/EOC_f{f}/feat/f_clite', feat[:-4]), (f'{synthetic_src}/EOC_f{f}/feat/c_cont', cont[:-4])):
                for ext in ('.npz', '.json'):
                    if os.path.exists(src + ext) and not os.path.exists(dst + ext):
                        shutil.copy(src + ext, dst + ext)
        hd, ad = f'{fd}/host', f'{fd}/arms'
        self.step('host_tune', f'{hd}/host_tuning.json', [f'{EXP}/host_baselines_v7.py', feat, '--out-dir', hd, '--tune'] + frz,
                  False, 4 * 3600, log)
        for arm in SW_ARMS:
            self.step(arm, f'{ad}/{arm}.json', [f'{EXP}/fscil_chip_v7.py', feat, '--arm', arm, '--out-dir', ad] + frz, False, 4 * 3600, log)
        for arm in HW_ARMS:
            extra = ['--fit-timing'] if (arm == 'F' and f == 0) else []
            self.step(arm, f'{ad}/{arm}.json', [f'{EXP}/fscil_chip_v7.py', feat, '--arm', arm, '--out-dir', ad] + extra + frz,
                      True, CHIP_TIMEOUT_S, log)          # per-repeat checkpoints: a timed-out attempt resumes
        for tag, extra in HOST_RUNS:
            self.step(tag, f'{hd}/{tag}.json', [f'{EXP}/host_baselines_v7.py', feat, '--out-dir', hd] + extra + frz, False, 8 * 3600, log)

    def run_fold(self, f, synthetic_src=None):
        fd = f'{self.root}/EOC_f{f}'
        if os.path.exists(f'{fd}/DONE'):
            self.log_done(f); return 'DONE'
        if os.path.exists(f'{fd}/FAILED'):                       # final after the extra cycle; before it, waits for it
            return 'FAILED'
        try:
            self.fold_steps(f, synthetic_src)
            vargs = [f'{EXP}/v7_validate_fold.py', '--fold', str(f)] + ([] if self.real else ['--root', self.root, '--synthetic'] +
                                                                      (['--dims', self.dims] if getattr(self, 'dims', None) else []))
            rc = subprocess.run(['taskset', '-c', C['CPU_AFFINITY'], PY] + vargs, cwd=vc.REPO, env=self.env,
                                stdout=open(f'{self.logs}/f{f}.log', 'a'), stderr=subprocess.STDOUT).returncode
            if rc != 0 or not os.path.exists(f'{fd}/DONE'):
                raise StepFailed('validation failed')
            self.log_done(f)
            say(f'fold {f}: DONE'); return 'DONE'
        except StepFailed as e:
            if not os.path.exists(f'{fd}/FAILED'):
                vc.atomic_json(f'{fd}/FAILED', dict(reason=str(e), time=time.strftime('%F %T')))
            say(f'fold {f}: FAILED ({e})'); return 'FAILED'

    def log_done(self, f):
        fd = f'{self.root}/EOC_f{f}'
        if not self.real or os.path.exists(f'{fd}/LOGGED'):
            return
        lines = []
        for sub in ('arms', 'host', 'feat'):
            for n in sorted(os.listdir(f'{fd}/{sub}')) if os.path.isdir(f'{fd}/{sub}') else []:
                p = f'{fd}/{sub}/{n}'
                if os.path.isfile(p):
                    lines.append(f'{vc.sha256_file(p)}  {os.path.relpath(p, vc.REPO)}')
        with open(self.gate_log, 'a') as g:
            g.write(f'- {time.strftime("%-d %b %H:%M")} V7 fold {f} DONE; result-file SHA-256 (R20):\n' +
                    ''.join(f'  - `{l}`\n' for l in lines))
        vc.atomic_json(f'{fd}/LOGGED', dict(time=time.strftime('%F %T'), n_files=len(lines)))

    def fold_worker(self, folds, synthetic_src=None, before_retry=None):
        status = {f: self.run_fold(f, synthetic_src) for f in folds}
        if before_retry:
            before_retry()                                       # m12: never two fine-tunes of one fold at once
        failed = [f for f, s in status.items() if s == 'FAILED']
        for f in failed:                                          # one extra retry cycle (protocol §15.1)
            fd = f'{self.root}/EOC_f{f}'
            if os.path.exists(f'{fd}/RETRIED'):                   # extra cycle already used: FAILED is final
                continue
            vc.atomic_json(f'{fd}/RETRIED', dict(time=time.strftime('%F %T')))
            for dp, _, fs in os.walk(fd):
                for n in fs:
                    if n.endswith('.FAILED') or n == 'FAILED' or n == 'PREP_FAILED':
                        os.replace(f'{dp}/{n}', f'{dp}/{n}.cycle1')
            if not os.path.exists(f'{fd}/PREP_OK') and synthetic_src is None:
                try:
                    self.prep_fold(f)
                except Exception as e:                            # PREFREEZE MINOR-1: e.g. FreezeError must not kill the main thread
                    vc.atomic_json(f'{fd}/PREP_FAILED', dict(reason=f'{type(e).__name__}: {e}', cycle=2))
                    say(f'fold {f}: prep FAILED in the extra cycle ({e})')
            status[f] = self.run_fold(f, synthetic_src)
        return status


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=vc.RUNS); ap.add_argument('--folds', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--synthetic-features', help='tests: copy pre-made features from SRC/EOC_f{f}/feat/, skip prep')
    ap.add_argument('--dims', help='tests: validator dimensions JSON'); ap.add_argument('--fault', action='append', default=[])
    ap.add_argument('--prep-deadline-s', type=float, default=12 * 3600); ap.add_argument('--no-joint', action='store_true')
    A = ap.parse_args(argv)
    root = os.path.abspath(A.root); real = root == os.path.abspath(vc.RUNS)
    if real:
        if A.synthetic_features or A.fault or A.dims:
            ap.error('test options are not allowed on the real root')
        vc.verify_freeze(script=__file__)
        Runner(root, real).check_backbones()
    elif not A.synthetic_features:
        ap.error('a non-real root requires --synthetic-features')
    folds = [int(x) for x in A.folds.split(',')]
    faults = dict(x.split('=', 1) for x in A.fault)
    R = Runner(root, real, faults, A.prep_deadline_s); R.dims = A.dims
    cpus = set()
    for part in C['CPU_AFFINITY'].split(','):
        a, _, b = part.partition('-'); cpus |= set(range(int(a), int(b or a) + 1))
    os.sched_setaffinity(0, cpus)
    say(f'V7 runner root={root} folds={folds} affinity={sorted(os.sched_getaffinity(0))} real={real}')
    if A.synthetic_features:
        status = R.fold_worker(folds, os.path.abspath(A.synthetic_features))
    else:
        tp = threading.Thread(target=R.prep_worker, args=(folds, not A.no_joint), daemon=False); tp.start()
        status = R.fold_worker(folds, before_retry=tp.join)
        tp.join()
        if not A.no_joint and not vc.validate_output(f'{root}/JOINT/joint_reference.json'):
            jf = f'{root}/JOINT/joint_reference.json.FAILED'          # extra cycle for the joint reference (once)
            if os.path.exists(jf) and not os.path.exists(f'{root}/JOINT/RETRIED'):
                vc.atomic_json(f'{root}/JOINT/RETRIED', dict(time=time.strftime('%F %T'))); os.replace(jf, jf + '.cycle1')
                R.joint_step()
    vc.atomic_json(f'{root}/run_status.json', dict(time=time.strftime('%F %T'), status=status))
    say(f'finished: {status}')
    return 0 if all(s == 'DONE' for s in status.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
