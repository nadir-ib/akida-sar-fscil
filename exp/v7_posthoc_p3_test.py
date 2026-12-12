"""ADDENDUM V7-P3: test-side runs (P3-1, P3-2c, P3-4a, P3-4b). RUN ONLY AFTER THE SPECIFICATION IS FROZEN.

Every task scores test_30 (K = 5 'step', acquisition shots, augmented presentation, 30 repeats x 8 folds) and stores
per-repeat readouts (v7_posthoc_p3_common.rep_metrics) in docs/paper/evidence/v7_posthoc_p3/runs/<task>/f<fold>.json;
the two P3-1 rule arms also store their score matrices (float16, keys r{rep}_K5_acq as V7) in .../scores/.
Tasks (ADDENDUM_V7_P3.md):
  ref_*          saved V7 matrices (binary NCM, binary prototype, continuous NCM, F_sw, chip F, every tuned head and its
                 literature default), read at the same targets, so every contrast is computed by one code path.
  F_sw_sep, F_sw_wn   P3-1: the rule at each fold's configuration chosen by pseudo-AUSUC / pseudo within-new
                 (select_rule.json), streams of F_sw.
  binproto_Wsep, binproto_Wwn   P3-1 comparator (VERIFY_prefreeze B-1): the binary prototype at the W of the fold's
                 selected configuration, W = rule_core.W_of(cfg, W_vendor); equals ref_binproto where W = W_vendor.
  <head>_sep     P3-1: host head at its pseudo-AUSUC choice on the V7 grid (select_host.json).
  F_sw_ep{2,3,5,10}, F_sw_npc{5,25}   P3-2c diagnostics: registered configuration; the identical item list presented n
                 times / 5 or 25 units per class.
  ap_{lo,c,hi}   P3-4a: binary NCM, binary prototype and F_sw on approximate host bits x > c/2 (feat/c_cont.npz) at the
                 fold's registered ceiling and its two CEIL_GRID neighbours, with continuous NCM; own 4-member common base.
  ap_chip        P3-4a reference: the same 4 learners on the chip bits (saved matrices), same target definition.
  <head>_ext_ha, <head>_ext_au   P3-4b: host head at its extended-grid choice by pseudo-HA / pseudo-AUSUC.
Common base ('new_common') = per repeat, the lowest default base accuracy among the 7 chain members of Table 4
(v7_posthoc.CHAIN), except for ap_* (own target, see above).
Reproduction checks (abort on failure, no accuracy is computed or printed): rule tasks re-run the registered F_sw for rep 0
of their fold and compare with the saved matrix bit for bit; host tasks recompute the head at its V7 value for rep 0 and
compare with host/host_aug_scores.npz; ap_* recompute continuous NCM for rep 0 and compare with the saved ncm_cont. Host
checks accept only last-bit BLAS differences (function repro: max |diff| <= 1e-6 x scale, no argmax-set change), recorded.
--dry: fold 0, rep 0; base-validation images (Fva) stand in for the queries, only shapes and finiteness are checked, and no
readout is computed (the code path to the scores is exercised; nothing on test_30 is read).
Freeze gate (M-1): a non-dry run first calls common.open_test_gate (verify_freeze on FREEZE_P3.sha256), in main and in
every worker; without the freeze file it raises before any test array or saved test matrix is read.
Every task file stores the SHA-256 of select_rule.json and select_host.json (m-9) and the environment (m-12).
Score matrices of F_sw_sep / F_sw_wn are written only with --save-scores (disk; they are deterministic and regenerable).
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_p3_test.py [--dry] [--only TASK,...] [--save-scores]"""
import os, sys, json, time, argparse, traceback
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_posthoc_p3_common as pc

rc, vc, vp, hb, vf = pc.rc, pc.vc, pc.vp, pc.hb, pc.vf
TUNED = ['teen', 'slda', 'fecam', 'ridge', 'logreg', 'fecam_cont']
REF_HOST = ['ncm', 'binproto', 'ncm_cont', 'multiproto10'] + TUNED + [h + '_default' for h in TUNED]
REF_ARMS = ['F_sw', 'F', 'F1_sw']
DIAG = {'F_sw_ep2': dict(epochs=2), 'F_sw_ep3': dict(epochs=3), 'F_sw_ep5': dict(epochs=5), 'F_sw_ep10': dict(epochs=10),
        'F_sw_npc5': dict(npc=5), 'F_sw_npc25': dict(npc=25)}
P34B = ['fecam', 'fecam_cont', 'slda', 'ridge', 'logreg']
WORKERS = 16
THREADS = 2                      # BLAS/OpenMP threads per worker (16 x 2 = 32 logical CPUs)
SAVE_SCORES = False


def task_list():
    t = [f'ref_{h}' for h in REF_HOST] + [f'ref_{a}' for a in REF_ARMS]
    t += ['F_sw_sep', 'F_sw_wn', 'binproto_Wsep', 'binproto_Wwn'] + [f'{h}_sep' for h in TUNED] + list(DIAG)
    t += ['ap_lo', 'ap_c', 'ap_hi', 'ap_chip'] + [f'{h}_ext_{c}' for h in P34B for c in ('ha', 'au')]
    return t


def out_path(task, f, dry):
    return f'{pc.DRY_OUT if dry else pc.OUT}/runs/{task}/f{f}.json'


def selected_rule(f, crit):
    return json.load(open(f'{pc.OUT}/select_rule.json'))['folds'][str(f)][crit]['chosen']


def selected_host(f, head, key):
    r = json.load(open(f'{pc.OUT}/select_host.json'))['folds'][str(f)]['heads'][head]
    v = r[key]; return (tuple(v) if head == 'teen' else float(v)), r


def repro(S, Ssaved, what):
    """Reproduction check of a saved V7 matrix: bit-identical expected. A host head may differ in the last bits when BLAS
    runs with another thread count; it is accepted only if max |diff| <= 1e-6 * max(1, max |saved|) and no row changes its
    argmax set. The measured difference is always recorded; anything larger aborts the task."""
    S = np.asarray(S, np.float64); Ss = np.asarray(Ssaved, np.float64); am = lambda X: X == X.max(1, keepdims=True)
    d = dict(bit_identical=bool(np.array_equal(S, Ss)), max_abs_diff=float(np.abs(S - Ss).max()),
             argmax_set_diff_rows=int((am(S) != am(Ss)).any(1).sum()))
    if not d['bit_identical'] and (d['max_abs_diff'] > 1e-6 * max(1.0, float(np.abs(Ss).max())) or d['argmax_set_diff_rows'] > 0):
        raise RuntimeError(f'{what} not reproduced: {d}')
    return d


def finite_shape(S):
    S = np.asarray(S); assert S.ndim == 2 and S.shape[1] == pc.NC and np.all(np.isfinite(S)), S.shape
    return list(S.shape)


# ------------------------------------------------------------------ task runners: return (per-rep records, extra)
def run_rule(task, f, Z, dry, tgt, reps):
    cfg = dict(rc.REGISTERED); opt = {}
    if task in ('F_sw_sep', 'F_sw_wn'):
        cfg = selected_rule(f, task.split('_')[-1]) if not dry else dict(rc.REGISTERED, lc=0.7, npc=1)
    else:
        opt = DIAG[task]
    extra = dict(cfg=cfg, options=opt)
    if not dry:                                   # reproduction of the registered F_sw, rep 0 (bit for bit)
        r0 = pc.rule_run(f, rc.REGISTERED, 0, Z)
        if not np.array_equal(r0['S'].astype(np.float16), pc.saved_scores(f, 'arm', 'F_sw', 0)):
            raise RuntimeError(f'fold {f}: registered F_sw not reproduced')
        extra['repro_F_sw_rep0'] = 'bit-identical'
    recs, scores = [], {}
    for rep in reps:
        r = pc.rule_run(f, cfg, rep, Z, **opt)
        if dry:
            recs.append(dict(rep=rep, shape=finite_shape(r['S']), W=r['W'], NPC=r['NPC'])); continue
        S16 = r['S'].astype(np.float16); assert np.array_equal(S16.astype(np.float32), r['S'])
        if task in ('F_sw_sep', 'F_sw_wn') and SAVE_SCORES:
            scores[vf.score_key(rep, pc.K, 'acq')] = S16
        recs.append(dict(rep=rep, W=r['W'], NPC=r['NPC'], trained_per_class=[int(x) for x in (r['TL'] > 0).reshape(pc.NC, r['NPC']).sum(1)],
                         final_weight_sha=vc.sha_array(r['Wt']), **pc.rep_metrics(S16, Z['yte'], tgt[rep])))
    if scores:
        os.makedirs(f'{pc.OUT}/scores', exist_ok=True); vc.atomic_npz(f'{pc.OUT}/scores/{task}_f{f}.npz', **scores)
    return recs, extra


def run_host(task, f, Z, dry, tgt, reps):
    head = task.rsplit('_', 1)[0] if task.endswith('_sep') else task.rsplit('_ext_', 1)[0]
    key = 'p31_au_choice' if task.endswith('_sep') else ('p34b_ha_choice' if task.endswith('_ha') else 'p34b_au_choice')
    cont = head == 'fecam_cont'
    if dry:
        val, v7val = {'fecam': 100.0, 'fecam_cont': 100.0, 'slda': 1e-4, 'ridge': 100.0, 'logreg': 0.1, 'teen': (0.5, 16.0)}[head], None
    else:
        val, sel = selected_host(f, head, key)
        fix = (lambda v: tuple(v)) if head == 'teen' else float
        v7val, v7def = fix(sel['v7_chosen']), fix(sel['v7_default'])
    ctx = pc.host_ctx(Z, f, cont)
    extra = dict(head=head, value=val, selection_key=key)
    if not dry:                                   # reproduction of the saved V7-tuned head, rep 0
        h7 = pc.make_head(head, ctx, v7val)
        S7 = h7.scores(pc.host_session(Z, f, 0, cont))['test30']
        extra['repro_v7_rep0'] = repro(S7, pc.saved_scores(f, 'host', head, 0), f'fold {f} {head} (V7-tuned, rep 0)')
        if val == v7val or val == v7def:            # unchanged: read the saved matrix (V7 key)
            src = head if val == v7val else head + '_default'
            extra['source'] = f'saved host_aug_scores.npz:{src}'
            return [dict(rep=rep, **pc.rep_metrics(pc.saved_scores(f, 'host', src, rep), Z['yte'], tgt[rep])) for rep in reps], extra
    h = pc.make_head(head, ctx, val); recs = []
    extra['source'] = 'recomputed'
    for rep in reps:
        if hasattr(h, 'reset'):
            h.reset()
        S = h.scores(pc.host_session(Z, f, rep, cont))['test30']
        recs.append(dict(rep=rep, shape=finite_shape(S)) if dry else dict(rep=rep, **pc.rep_metrics(S, Z['yte'], tgt[rep])))
    return recs, extra


def run_binproto_W(task, f, Z, dry, tgt, reps):
    """B-1: binary prototype (host_baselines_v7.BinProto) at the W of the fold's selected rule configuration."""
    crit = task.split('_W')[-1]; Wv = int(pc.meta(f)['W_vendor'])
    cfg = dict(rc.REGISTERED, wf=0.5) if dry else selected_rule(f, crit)
    W = rc.W_of(cfg, Wv); ctx = pc.host_ctx(Z, f)
    extra = dict(W=W, W_vendor=Wv, cfg=cfg)
    if not dry:                                   # reproduction of the saved binproto at W_vendor, rep 0
        extra['repro_binproto_rep0'] = repro(hb.BinProto(ctx, Wv).scores(pc.host_session(Z, f, 0))['test30'],
                                             pc.saved_scores(f, 'host', 'binproto', 0), f'fold {f} binproto (rep 0)')
        if W == Wv:
            extra['source'] = 'saved host_aug_scores.npz:binproto (W = W_vendor)'
            return [dict(rep=rep, **pc.rep_metrics(pc.saved_scores(f, 'host', 'binproto', rep), Z['yte'], tgt[rep])) for rep in reps], extra
    h = hb.BinProto(ctx, W); extra['source'] = 'recomputed'; recs = []
    for rep in reps:
        S = h.scores(pc.host_session(Z, f, rep))['test30']
        recs.append(dict(rep=rep, shape=finite_shape(S)) if dry else dict(rep=rep, **pc.rep_metrics(S, Z['yte'], tgt[rep])))
    return recs, extra


def run_ref(task, f, Z, dry, tgt, reps):
    name = task[4:]
    if dry:
        return [], dict(note='saved test matrices: skipped in --dry')
    kind = 'arm' if name in REF_ARMS else 'host'
    return [dict(rep=rep, **pc.rep_metrics(pc.saved_scores(f, kind, name, rep), Z['yte'], tgt[rep])) for rep in reps], dict(kind=kind)


def run_ap(task, f, Z, dry, reps):
    """P3-4a: four learners at one feature set, target = lowest default base among them in each repeat."""
    role = task[3:]; extra = dict(role=role)
    if role == 'chip':
        if dry:
            return [], dict(note='saved test matrices: skipped in --dry')
        S = {n: (lambda rep, n=n, k=k: pc.saved_scores(f, k, n, rep)) for n, k in
             (('ncm_cont', 'host'), ('ncm', 'host'), ('binproto', 'host'), ('F_sw', 'arm'))}
        extra['ceil'] = float(pc.meta(f)['ceil'])
    else:
        ceil = pc.ceilings(f)[role]; A = pc.approx_fold(Z, ceil)
        extra.update(ceil=ceil, W=int(A['W']), occupancy_train=float(A['Ftr'].mean()))
        if role == 'c':                            # agreement of approximate and chip bits at the registered ceiling
            extra['bit_agreement'] = {k: float((A[k] == Z[k]).mean()) for k in ('Ftr', 'Fva', 'Fnp', 'Fnp_aug') + (() if dry else ('Fte',))}
        ctxb = pc.host_ctx(A, f); ctxc = pc.host_ctx(Z, f, cont=True)
        ncm, bp, ncmc = hb.NCM(ctxb), hb.BinProto(ctxb, A['W']), hb.NCM(ctxc)
        if not dry and role == 'c':                # m-8: the approx code path on the CHIP bits reproduces the saved matrices
            Zc = dict(Z, W=int(pc.meta(f)['W_vendor'])); cb = pc.host_ctx(Zc, f); sb0 = pc.host_session(Zc, f, 0)
            extra['repro_chipbits_rep0'] = dict(
                ncm=repro(hb.NCM(cb).scores(sb0)['test30'], pc.saved_scores(f, 'host', 'ncm', 0), f'fold {f} ncm via ap path'),
                binproto=repro(hb.BinProto(cb, Zc['W']).scores(sb0)['test30'], pc.saved_scores(f, 'host', 'binproto', 0), f'fold {f} binproto via ap path'))
            Srule = pc.rule_run(f, rc.REGISTERED, 0, Zc, W=Zc['W'])['S'].astype(np.float16)
            if not np.array_equal(Srule, pc.saved_scores(f, 'arm', 'F_sw', 0)):
                raise RuntimeError(f'fold {f}: F_sw via the ap path not reproduced')
            extra['repro_chipbits_rep0']['F_sw'] = 'bit-identical'
            del cb
        if not dry:
            extra['repro_ncm_cont_rep0'] = repro(ncmc.scores(pc.host_session(Z, f, 0, True))['test30'],
                                                 pc.saved_scores(f, 'host', 'ncm_cont', 0), f'fold {f} continuous NCM (rep 0)')
        cache = {}

        def get(rep):
            if rep not in cache:
                sb = pc.host_session(A, f, rep)
                cache.clear()
                cache[rep] = dict(ncm_cont=ncmc.scores(pc.host_session(Z, f, rep, True))['test30'], ncm=ncm.scores(sb)['test30'],
                                  binproto=bp.scores(sb)['test30'], F_sw=pc.rule_run(f, rc.REGISTERED, rep, A, W=A['W'])['S'])
            return cache[rep]
        S = {n: (lambda rep, n=n: get(rep)[n]) for n in ('ncm_cont', 'ncm', 'binproto', 'F_sw')}
    recs = []
    for rep in reps:
        Ms = {n: np.asarray(fn(rep), np.float64) for n, fn in S.items()}
        if dry:
            recs.append(dict(rep=rep, shapes={n: finite_shape(M) for n, M in Ms.items()})); continue
        tgt = min(vp.default_point(M, Z['yte'])[0] for M in Ms.values())
        recs.append(dict(rep=rep, target=tgt, **{n: pc.rep_metrics(M, Z['yte'], tgt) for n, M in Ms.items()}))
    return recs, extra


def worker(args):
    task, f, dry, save_scores = args; t0 = time.perf_counter()
    global SAVE_SCORES; SAVE_SCORES = save_scores
    pc.limit_threads(THREADS)
    path = out_path(task, f, dry)
    if os.path.exists(path) and not dry:
        return task, f, 'exists', 0.0
    try:
        if not dry:
            pc.open_test_gate(os.path.abspath(__file__))
        Z = pc.load_fold(f, dry, cont=task.startswith('ap_') or 'fecam_cont' in task or task == 'ref_ncm_cont')
        if dry:                                   # base-validation images stand in for the queries; no readout is computed
            Z['Fte'] = Z['Fva']
            if 'Cva' in Z:
                Z['Cte'] = Z['Cva']
        reps = [0] if dry else list(range(pc.R))
        tgt = None if dry else pc.chain_target(f, Z)
        if task.startswith('ap_'):
            recs, extra = run_ap(task, f, Z, dry, reps)
        elif task.startswith('ref_'):
            recs, extra = run_ref(task, f, Z, dry, tgt, reps)
        elif task.startswith('F_sw'):
            recs, extra = run_rule(task, f, Z, dry, tgt, reps)
        elif task.startswith('binproto_W'):
            recs, extra = run_binproto_W(task, f, Z, dry, tgt, reps)
        else:
            recs, extra = run_host(task, f, Z, dry, tgt, reps)
        pc.write_json(path, dict(label=pc.LABEL + (' | DRY RUN (Fva stand-in, no readout)' if dry else ''), task=task, fold=f,
                                 chain_target=None if tgt is None else tgt.tolist(), extra=extra, reps=recs,
                                 selection_sha256=None if dry else {p: vc.sha256_file(f'{pc.OUT}/{p}') for p in ('select_rule.json', 'select_host.json')},
                                 env=pc.env_meta(),
                                 wall_s=time.perf_counter() - t0))
        return task, f, 'ok', time.perf_counter() - t0
    except Exception as e:
        return task, f, 'ERROR ' + repr(e) + '\n' + traceback.format_exc(), time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); ap.add_argument('--only', default=None)
    ap.add_argument('--workers', type=int, default=WORKERS)
    ap.add_argument('--save-scores', action='store_true', help='also write the F_sw_sep/F_sw_wn score matrices (~350 MB)')
    A = ap.parse_args(argv)
    if not A.dry:
        pc.open_test_gate(os.path.abspath(__file__))           # M-1: raises before the freeze
    tasks = task_list() if A.only is None else A.only.split(',')
    assert set(tasks) <= set(task_list()), set(tasks) - set(task_list())
    folds = [0] if A.dry else pc.FOLDS
    if not A.dry:
        for p in ('select_rule.json', 'select_host.json'):
            assert os.path.exists(f'{pc.OUT}/{p}'), f'{p} missing: run the selection scripts first'
    jobs = [(t, f, A.dry, A.save_scores) for t in tasks for f in folds]
    heavy = lambda j: (j[0].startswith('ap_') and j[0] != 'ap_chip', j[0].startswith('F_sw_npc') or j[0].startswith('F_sw_ep'))
    jobs.sort(key=heavy, reverse=True)
    t0 = time.perf_counter(); log = []
    with Pool(A.workers, maxtasksperchild=1) as p:
        for t, f, st, w in p.imap_unordered(worker, jobs):
            log.append(dict(task=t, fold=f, status=st, wall_s=w)); print(f'{t} f{f}: {st.splitlines()[0]} ({w:.0f} s)', flush=True)
    pc.write_json(f'{pc.DRY_OUT if A.dry else pc.OUT}/runs/_log_{int(time.time())}.json', dict(jobs=log, total_s=time.perf_counter() - t0))
    bad = [l for l in log if l['status'].startswith('ERROR')]
    for b in bad:
        print(b['status'])
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
