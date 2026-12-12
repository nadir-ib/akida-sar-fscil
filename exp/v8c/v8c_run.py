"""V8-C host runner (ADDENDUM_V8C.md section 5). Reuses run_v7.Runner.step unchanged (skip-if-valid, retry only on signal,
timeout or held lock, <out>.FAILED with the log tail, taskset pinning) through a subclass that supplies the V8-C steps.
Commands
  prep     two threads as V7: PREP = arrays (per fold) + fine-tune (per backbone, one seed each); BACKBONE = occupancy grid
           (software), C-lite choice, software extraction, continuous extraction, 45-degree schema slot, board export,
           host tuning, software arms (F_sw, F1_sw[, F_sep_sw]), host heads (4 saved heads), cleanup (rule D).
  collect  after board results are synced to <root>/board_out/<backbone>/: copy them in, validate (v8c_validate.py),
           write DONE and append the result-file SHA-256 to GATE_LOG (real runs).
  status   print the state of every backbone.
  abandon --reason R   (with --folds/--backbones) terminal ABANDONED marker for backbones that cannot finish on the host.
  decline-fx --reason R  after HALT_F, record (GATE_LOG) that F-X is declined; collect then finalises every backbone.
  fx-export, fx-assemble  fallback F-X (only after a bit-check FAIL): rebuild arrays if deleted and export every image's
           prepared input (v8c_fx_export.py); after the board's F-X job and a pull, assemble chip features (v8c_fx_assemble.py);
           then prep re-runs the downstream steps on them.
Free-space rule D: prep refuses to start below 12 GB free; every step refuses to start below 2 GB free (status DISK_LOW,
no retry); cleanup deletes checkpoints and raw feature files once the assembled outputs validate, and the fold arrays
once both backbones are exported.
Dry (--dry --root DIR, DIR contains /dry): tiny manifests (pseudo-test = unused 15-degree files), 1 epoch, 2 repeats,
fold 0 / backbone 0; arm F runs in software (--dry-hw-as-sw) and the board bit check in its --software mode.
Run: python exp/v8c/v8c_run.py prep|collect|status [--folds 0,..] [--backbones 0,1] [--dry --root DIR]"""
import os, sys, json, time, argparse, threading, shutil, glob, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, EXP)
import v8c_common as v8
vc = v8.apply()
import run_v7

C = vc.C
CEILS = C['CEIL_GRID']


class V8Runner(run_v7.Runner):
    def __init__(self, root, real, dry):
        gl = f'{vc.REPO}/docs/paper/manuscript/GATE_LOG.md' if real else f'{root}/GATE_LOG_dry.md'
        super().__init__(root, real, gate_log=gl)
        self.dry = dry; c = v8.cfg()
        self.R = c['dry']['repeats'] if dry else c['repeats']

    def step(self, name, out, cmd, chip, timeout_s, log):
        v8.require_disk(self.root, v8.DISK_STEP_GB if self.real else 0.5)
        return super().step(name, out, cmd, chip, timeout_s, log)

    def frz(self):
        return ['--require-freeze'] if self.real else []

    def abandon(self, bb, reason, fx=False):
        """R2-B1: terminal marker for a backbone that failed permanently on the host; pushed to the board by sync_v8c.sh,
        where the scheduler treats it as final (phase 1, FX) and skips it (phase 2). Logged to GATE_LOG (real runs)."""
        d = f'{self.root}/board_in/{bb}' + ('_fx' if fx else ''); os.makedirs(d, exist_ok=True)
        if os.path.exists(f'{d}/ABANDONED'):
            return
        vc.atomic_json(f'{d}/ABANDONED', dict(backbone=bb, reason=str(reason), fx=fx, time=time.strftime('%F %T')))
        if self.real:
            with open(self.gate_log, 'a') as g:
                g.write(f'- {time.strftime("%-d %b %H:%M")} V8-C {bb} ABANDONED on the host{" (F-X)" if fx else ""}: {reason}\n')
        run_v7.say(f'{bb}: ABANDONED ({reason})')

    # ------------------------------------------------------------ PREP
    def arrays(self, f):
        out = f'{self.root}/arrays/EOC_f{f}/arrays.npz'
        cmd = [f'{HERE}/v8c_arrays.py', str(f), '--root-out', self.root] + (['--dry'] if self.dry else [])
        self.step('arrays', out, cmd, False, 4 * 3600, f'{self.logs}/f{f}_prep.log')
        for k in self.backbones:                                   # links exist for every backbone (v8c_arrays.py)
            assert os.path.exists(f'{self.root}/{v8.bb_name(f, k)}/arrays.npz')

    def finetune(self, f, k):
        bd = f'{self.root}/{v8.bb_name(f, k)}'
        cmd = [f'{HERE}/v8c_launch.py', '--ft-seed', str(v8.ft_seed(f, k)), '--root', self.root, f'{EXP}/pt_finetune_v7.py', bd] + \
              (['--max-epochs', str(v8.cfg()['dry']['max_epochs'])] if self.dry else []) + self.frz()
        self.step('finetune', f'{bd}/B1ft', cmd, False, 8 * 3600, f'{self.logs}/{v8.bb_name(f, k)}_prep.log')
        self.check_backbones()
        man = json.load(open(f'{bd}/B1ft/manifest.json'))
        assert man['seed'] == v8.ft_seed(f, k), ('fine-tune seed', man['seed'])

    def prep_worker(self):
        for f in self.folds:
            try:
                done = all(vc.validate_output(f'{self.root}/{v8.bb_name(f, k)}/feat/alias45.json') and
                           os.path.exists(f'{self.root}/{v8.bb_name(f, k)}/PREP_OK') for k in self.backbones)
                if not done:                                    # arrays are deleted by rule D once no step needs them
                    self.arrays(f)
                for k in self.backbones:
                    self.finetune(f, k)
            except v8.DiskLow as e:                              # m-12: resumable status, not a failure
                for k in self.backbones:
                    vc.atomic_json(f'{self.root}/{v8.bb_name(f, k)}/DISK_LOW', dict(reason=str(e), time=time.strftime('%F %T')))
                run_v7.say(f'fold {f}: DISK_LOW ({e}); free space and re-run prep'); return
            except Exception as e:
                for k in self.backbones:
                    if not os.path.exists(f'{self.root}/{v8.bb_name(f, k)}/PREP_OK'):
                        vc.atomic_json(f'{self.root}/{v8.bb_name(f, k)}/PREP_FAILED', dict(reason=f'{type(e).__name__}: {e}'))
                        self.abandon(v8.bb_name(f, k), f'prep failed: {type(e).__name__}: {e}')
                run_v7.say(f'fold {f}: prep FAILED ({e})')

    # ------------------------------------------------------------ BACKBONE
    def backbone_steps(self, f, k):
        bb = v8.bb_name(f, k); bd = f'{self.root}/{bb}'; log = f'{self.logs}/{bb}.log'; frz = self.frz()
        t0 = time.monotonic()
        while not os.path.exists(f'{bd}/PREP_OK'):
            if os.path.exists(f'{bd}/DISK_LOW'):
                raise v8.DiskLow(open(f'{bd}/DISK_LOW').read())
            if os.path.exists(f'{bd}/PREP_FAILED') or time.monotonic() - t0 > 12 * 3600:
                raise run_v7.StepFailed('prep failed or PREP_OK deadline passed')
            time.sleep(10)
        X = f'{HERE}/v8c_extract_sw.py'; rt = ['--root', self.root]
        if not vc.validate_output(f'{bd}/feat/alias45.json'):   # raw files are deleted by rule D once the slot is written
            for c in CEILS:
                self.step(f'occ_{c}', f'{bd}/occ/occ_{c}.json', [X, bd, '--train-only', '--ceil', str(c), '--out', f'{bd}/occ/occ_{c}.json'] + rt + frz
                          + (['--occ-subset', '8'] if self.dry else []),
                          False, 3600, log)
            self.step('choose', f'{bd}/occ/clite_choice.json', [X, '--choose', f'{bd}/occ'] + rt + frz, False, 600, log)
            self.step('features', f'{bd}/feat/f_clite_raw.npz', [X, bd, '--clite', f'{bd}/occ/clite_choice.json', '--out', f'{bd}/feat/f_clite_raw.npz'] + rt + frz,
                      False, 4 * 3600, log)
            self.step('continuous', f'{bd}/feat/c_cont_raw.npz', [f'{HERE}/v8c_launch.py', '--root', self.root, f'{EXP}/extract_continuous_v7.py', bd,
                                                                 '--out', f'{bd}/feat/c_cont_raw.npz'] + frz, False, 4 * 3600, log)
        fx = os.path.exists(f'{bd}/FX_ASSEMBLED')                  # fallback F-X: features from the chip
        self.step('alias45', f'{bd}/feat/alias45.json', [f'{HERE}/v8c_alias45.py', bd] + frz
                  + (['--backend', 'chip (fallback)'] if fx else []), False, 1800, log)
        self.step('export', f'{self.root}/board_in/{bb}/READY', [f'{HERE}/v8c_export_board.py', bd, '--out', f'{self.root}/board_in']
                  + (['--dry'] if self.dry else []) + (['--fx'] if fx else []) + frz, False, 3600, log)
        feat = f'{bd}/feat/f_clite.npz'; H = f'{HERE}/v8c_host.py'; A_ = f'{HERE}/v8c_arms.py'
        rep = ['--repeats', str(self.R)]
        self.step('host_tune', f'{bd}/host/host_tuning.json', [H, feat, '--out-dir', f'{bd}/host', '--tune'] + rt + frz, False, 4 * 3600, log)
        fsep = v8.cfg()['F_sep']['status'] == 'specified'
        if fsep:                                                # P3-1 selection on this backbone's base data
            self.step('fsep_select', f'{bd}/fsep/select.json', [f'{HERE}/v8c_fsep.py', 'select', bd] + frz, False, 4 * 3600, log)
        arms = list(v8.cfg()['host_arms']) + (['F_sep_sw'] if fsep else [])
        for arm in arms:
            self.step(arm, f'{bd}/arms/{arm}.json', [A_, feat, '--arm', arm, '--out-dir', f'{bd}/arms'] + rep + frz + (['--dry'] if self.dry else []), False, 4 * 3600, log)
        self.step('host_aug', f'{bd}/host/host_aug.json', [H, feat, '--out-dir', f'{bd}/host', '--aug-shots', '--cases', v8.cfg()['cases'],
                                                           '--threads', '8'] + rep + rt + frz, False, 8 * 3600, log)
        if fsep:                                                # H7 comparator: binary prototype with the F_sep W
            self.step('fsep_samew', f'{bd}/arms/binproto_sameW.json', [f'{HERE}/v8c_fsep.py', 'samew', bd, '--repeats', str(self.R)] + frz,
                      False, 4 * 3600, log)
        if self.dry:                                            # mechanics only: chip arm in software, bit check in software mode
            self.step('F_dry_sw', f'{bd}/arms/F.json', [A_, feat, '--arm', 'F', '--out-dir', f'{bd}/arms', '--dry-hw-as-sw'] + rep, False, 3600, log)
            bi = f'{self.root}/board_in/{bb}'
            if not fx and not os.path.exists(f'{bi}/bitcheck_result.json'):
                subprocess.run([sys.executable, f'{HERE}/board/v8c_board_bitcheck.py', bi, '--software'], check=True,
                               stdout=open(log, 'a'), stderr=subprocess.STDOUT)
            os.makedirs(f'{self.root}/board_out/{bb}', exist_ok=True)
            if not fx:
                shutil.copy2(f'{bi}/bitcheck_result.json', f'{self.root}/board_out/{bb}/bitcheck_result.json')
        self.cleanup(f, k)

    def cleanup(self, f, k):
        """Rule D: delete what the assembled, validated outputs make redundant (SHA-256 of raw files kept in alias45.json)."""
        bd = f'{self.root}/{v8.bb_name(f, k)}'
        for p in (f'{bd}/host/ckpt', f'{bd}/arms/ckpt'):
            outs_ok = all(vc.validate_output(x) for x in glob.glob(f'{os.path.dirname(p)}/*.json'))
            if os.path.isdir(p) and outs_ok:
                shutil.rmtree(p)
        if vc.validate_output(f'{bd}/feat/alias45.json'):
            for n in ('f_clite_raw.npz', 'c_cont_raw.npz'):
                if os.path.exists(f'{bd}/feat/{n}'):
                    os.unlink(f'{bd}/feat/{n}')
            for n in glob.glob(f'{bd}/feat/.part_*.npz'):
                os.unlink(n)
        fold_bbs = [f'{self.root}/board_in/{v8.bb_name(f, kk)}/READY' for kk in self.backbones]
        if all(os.path.exists(x) for x in fold_bbs):                # arrays are regenerable from the frozen manifest
            for kk in self.backbones:
                p = f'{self.root}/{v8.bb_name(f, kk)}/arrays.npz'
                if os.path.exists(p):
                    os.unlink(p)
            p = f'{self.root}/arrays/EOC_f{f}/arrays.npz'
            if os.path.exists(p):
                os.unlink(p)

    def backbone_worker(self):
        st = {}
        for f in self.folds:
            for k in self.backbones:
                bb = v8.bb_name(f, k)
                try:
                    self.backbone_steps(f, k); st[bb] = 'HOST_OK'
                    vc.atomic_json(f'{self.root}/{bb}/HOST_OK', dict(time=time.strftime('%F %T')))
                except v8.DiskLow as e:
                    st[bb] = 'DISK_LOW'; vc.atomic_json(f'{self.root}/{bb}/DISK_LOW', dict(reason=str(e), time=time.strftime('%F %T')))
                    run_v7.say(f'{bb}: DISK_LOW ({e}); free space and re-run prep'); return st
                except run_v7.StepFailed as e:
                    st[bb] = f'FAILED: {e}'; run_v7.say(f'{bb}: host steps FAILED ({e})')
                    self.abandon(bb, f'host step failed after its retries: {e}')
        return st

    # ------------------------------------------------------------ COLLECT
    def collect(self):
        st = {}
        for f in self.folds:
            for k in self.backbones:
                bb = v8.bb_name(f, k); bd = f'{self.root}/{bb}'; bo = f'{self.root}/board_out/{bb}'
                if os.path.exists(f'{bd}/DONE'):
                    st[bb] = 'DONE'; continue
                fx = os.path.exists(f'{bd}/FX_ASSEMBLED')
                gate = f'{bo}/fx_result.json' if fx else f'{bo}/bitcheck_result.json'
                sched_end = os.path.exists(f'{self.root}/board_out/SCHED_END') or os.path.exists(f'{self.root}/FX_DECLINED')
                ab = [p for p in (f'{self.root}/board_in/{bb}/ABANDONED', f'{self.root}/board_in/{bb}_fx/ABANDONED') if os.path.exists(p)]
                if ab:                                          # R2-B1: abandoned on the host -> incomplete, final
                    vc.atomic_json(f'{bd}/INCOMPLETE_FINAL', dict(reason='ABANDONED on the host', marker=ab[0], time=time.strftime('%F %T')))
                    st[bb] = 'INCOMPLETE_FINAL (abandoned)'; continue
                if not os.path.exists(gate) or not os.path.exists(f'{bo}/arms/F.json') and not self.dry:
                    if sched_end:                               # m-9: the board will not deliver more for this backbone
                        vc.atomic_json(f'{bd}/INCOMPLETE_FINAL', dict(reason='board scheduler ended without bit check/FX or F',
                                                                     time=time.strftime('%F %T')))
                        st[bb] = 'INCOMPLETE_FINAL'
                    else:
                        st[bb] = 'waiting for board'
                    continue
                fmeta = json.load(open(f'{bd}/feat/f_clite.json'))['sha']
                if os.path.exists(f'{bo}/arms/F.json') and json.load(open(f'{bo}/arms/F.json'))['config']['features_meta_sha'] != fmeta:
                    st[bb] = 'stale F (other features): refused'           # M-2: never copy F learned on other features
                    if sched_end:                                          # R2-m3: final
                        vc.atomic_json(f'{bd}/INCOMPLETE_FINAL', dict(reason='only a stale F (other features) after the board ended',
                                                                     time=time.strftime('%F %T')))
                        st[bb] = 'INCOMPLETE_FINAL (stale F)'
                    continue
                shutil.copy2(gate, f'{bd}/{os.path.basename(gate)}')
                for p in glob.glob(f'{bo}/arms/*'):
                    if os.path.isfile(p) and not os.path.exists(f'{bd}/arms/{os.path.basename(p)}'):
                        shutil.copy2(p, f'{bd}/arms/')
                cmd = [sys.executable, f'{HERE}/v8c_validate.py', bd] + (['--dry'] if self.dry else [])
                rc = subprocess.run(cmd, cwd=vc.REPO).returncode
                st[bb] = 'DONE' if rc == 0 else f'INVALID (rc {rc})'
                if rc != 0 and sched_end:
                    vc.atomic_json(f'{bd}/INCOMPLETE_FINAL', dict(reason=f'validation failed after the board scheduler ended (rc {rc})',
                                                                 time=time.strftime('%F %T')))
                if rc == 0 and self.real:
                    lines = [f'{vc.sha256_file(p)}  {os.path.relpath(p, vc.REPO)}' for sub in ('arms', 'host', 'feat')
                             for p in sorted(glob.glob(f'{bd}/{sub}/*')) if os.path.isfile(p)]
                    with open(self.gate_log, 'a') as g:
                        g.write(f'- {time.strftime("%-d %b %H:%M")} V8-C {bb} DONE; result-file SHA-256:\n' + ''.join(f'  - `{l}`\n' for l in lines))
        vc.atomic_json(f'{self.root}/collect_status.json', dict(time=time.strftime('%F %T'), status=st))
        return st


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('prep', 'collect', 'status', 'fx-export', 'fx-assemble', 'abandon', 'decline-fx'))
    ap.add_argument('--reason', help='abandon / decline-fx: the logged reason (required)')
    ap.add_argument('--root'); ap.add_argument('--folds'); ap.add_argument('--backbones'); ap.add_argument('--dry', action='store_true')
    A = ap.parse_args(argv); c = v8.cfg()
    root = os.path.abspath(A.root or v8.RUNS8)
    if A.dry:
        assert '/dry' in root, 'a dry root must contain /dry'
    elif root != os.path.abspath(v8.RUNS8):
        ap.error('real runs use runs_v8c/')
    v8.apply(root=root)
    real = not A.dry
    folds = [int(x) for x in (A.folds.split(',') if A.folds else (c['dry']['folds'] if A.dry else range(8)))]
    bbs = [int(x) for x in (A.backbones.split(',') if A.backbones else (c['dry']['backbones'] if A.dry else range(c['backbones_per_fold'])))]
    R = V8Runner(root, real, A.dry); R.folds, R.backbones = folds, bbs
    if real:
        v8.verify_freeze8(script=__file__)
        R.check_backbones()
        if A.cmd == 'prep':
            v8.require_disk(root, v8.DISK_START_GB)
    cpus = set()
    for part in C['CPU_AFFINITY'].split(','):
        a, _, b = part.partition('-'); cpus |= set(range(int(a), int(b or a) + 1))
    os.sched_setaffinity(0, cpus)
    if A.cmd == 'prep':                                     # m-12: a DISK_LOW status is cleared when prep restarts
        for f in folds:
            for k in bbs:
                p = f'{root}/{v8.bb_name(f, k)}/DISK_LOW'
                if os.path.exists(p):
                    os.replace(p, p + f'.cleared_{int(time.time())}')
        if real:                                            # M-3: the B0' package (V7-R2 replay) for the board
            try:
                R.step('b0prime_export', f'{root}/board_in/B0prime/READY', [f'{HERE}/v8c_b0prime_export.py', '--out', f'{root}/board_in'],
                       False, 1800, f'{R.logs}/b0prime.log')
            except (run_v7.StepFailed, v8.DiskLow) as e:     # R2-m8: logged; prep continues; no chip job runs without B0'
                run_v7.say(f"B0' export FAILED ({e}); see {R.logs}/b0prime.log")
                with open(R.gate_log, 'a') as g:
                    g.write(f'- {time.strftime("%-d %b %H:%M")} V8-C B0\' export FAILED on the host: {e}\n')
    if A.cmd == 'status':
        for f in folds:
            for k in bbs:
                bd = f'{root}/{v8.bb_name(f, k)}'
                print(v8.bb_name(f, k), [m for m in ('PREP_OK', 'PREP_FAILED', 'HOST_OK', 'DONE') if os.path.exists(f'{bd}/{m}')])
        return 0
    if A.cmd in ('abandon', 'decline-fx'):                  # R2-B1 (manual case, e.g. unrecoverable DISK_LOW), R2-m1
        if not A.reason:
            ap.error('--reason is required')
        if A.cmd == 'abandon':
            if A.folds is None or A.backbones is None:                  # R3-m1: never abandon all by default
                ap.error('abandon needs both --folds and --backbones')
            for f in folds:
                for k in bbs:
                    R.abandon(v8.bb_name(f, k), f'manual: {A.reason}')
        else:
            vc.atomic_json(f'{root}/FX_DECLINED', dict(reason=A.reason, time=time.strftime('%F %T')))
            if real:
                with open(R.gate_log, 'a') as g:
                    g.write(f'- {time.strftime("%-d %b %H:%M")} V8-C F-X DECLINED after HALT_F: {A.reason}\n')
            run_v7.say(f'F-X declined ({A.reason}); collect will mark every backbone without a result INCOMPLETE_FINAL')
        return 0
    if A.cmd in ('fx-export', 'fx-assemble'):                 # fallback F-X (ADDENDUM section 5.2)
        rc = 0
        for f in folds:
            for k in bbs:
                bb = v8.bb_name(f, k); bd = f'{root}/{bb}'; log = f'{R.logs}/{bb}_fx.log'
                try:
                    if A.cmd == 'fx-export':
                        if not os.path.exists(f'{bd}/arrays.npz'):
                            for p in (f'{root}/arrays/EOC_f{f}/arrays.npz',):
                                if os.path.exists(p):
                                    os.unlink(p)
                            for kk in bbs:
                                q = f'{root}/{v8.bb_name(f, kk)}/arrays.meta.json'
                                if os.path.exists(q) and not os.path.exists(q[:-10] + '.npz'):
                                    os.unlink(q)
                            R.step('arrays_fx', f'{root}/arrays/EOC_f{f}/arrays.npz', [f'{HERE}/v8c_arrays.py', str(f), '--root-out', root]
                                   + (['--dry'] if A.dry else []), False, 4 * 3600, log)
                        R.step('fx_export', f'{root}/board_in/{bb}_fx/READY_FX', [f'{HERE}/v8c_fx_export.py', bd, '--out', f'{root}/board_in']
                               + R.frz(), False, 4 * 3600, log)
                    else:
                        R.step('fx_assemble', f'{bd}/FX_ASSEMBLED', [f'{HERE}/v8c_fx_assemble.py', bd, '--fx-out', f'{root}/board_out/{bb}']
                               + R.frz(), False, 3600, log)
                except (run_v7.StepFailed, v8.DiskLow) as e:
                    rc = 1; run_v7.say(f'{bb}: {A.cmd} FAILED ({e})')
                    if isinstance(e, run_v7.StepFailed):
                        R.abandon(bb, f'{A.cmd} failed: {e}', fx=True)
        return rc
    if A.cmd == 'collect':
        st = R.collect(); run_v7.say(f'collect: {st}'); return 0 if all(v == 'DONE' for v in st.values()) else 1
    run_v7.say(f'V8-C prep root={root} folds={folds} backbones={bbs} dry={A.dry} free={v8.disk_free_gb(root):.1f} GB')
    tp = threading.Thread(target=R.prep_worker); tp.start()
    st = R.backbone_worker(); tp.join()
    vc.atomic_json(f'{root}/prep_status.json', dict(time=time.strftime('%F %T'), status=st))
    run_v7.say(f'prep finished: {st}')
    return 0 if all(v == 'HOST_OK' for v in st.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
