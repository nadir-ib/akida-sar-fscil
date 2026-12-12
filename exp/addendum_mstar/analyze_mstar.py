"""Addendum V7-M analysis (descriptive; no gate, no hypothesis, no region). Reads RUN/feat/f_clite.npz (yte, Fte),
RUN/arms/{F,F_sw,F_sw_alt}.json + _weights.npz + _timing.json, RUN/host/host_{aug,plain}.json + _scores.npz + _timing.json,
RUN/replay/replay_result.json (written by replay_check.py). Never opens the chip.
Readout: seen classes, exact tie credit (V7 D-17). Trial = unit (R = 10); every summary is mean and SD over trials;
paired differences also get a 95% t interval over trials, labelled "shot/initialisation sampling only" (the backbone
and the test set are fixed, so it is not an interval for a population of backbones or test sets).
Outputs:
 1. per-session table A1..A7 (Acc on seen classes), Avg Acc = mean(A1..A7), PD = A1 - A7, final base / new / HA for
    every learner (chip F, F_sw, F_sw_alt; host heads aug and plain);
 2. final session, chip F vs binary NCM(aug): exact offset frontier on the new-class columns (v7_posthoc.exact_frontier),
    AUSUC, new-class accuracy at matched base accuracy in both directions (exact frontier), the V7 registered 81-point
    bias sweep (v7_aggregate.bias_curve / new_at_base), within-new 6-way accuracy, new-to-base confusion mass;
 3. hardware - software: F - F_sw (paired: same shots, same initial weights) against F_sw - F_sw_alt (init-to-init);
    identical final-session predictions and weight-bit agreement;
 4. learning times (on-chip fit per session; software fit; host per trial);
 5. placement next to FCPC Table 5 on the argmax readout (top-1, first index on ties, as published) with the tie-credit
    values alongside (argmax breaks chip ties toward base ids); descriptive, comparability caveat;
 6. integrity: chip-check rows and predict_classes agreement in every session, replay byte identity, score recomputation
    checks; SHA-256 of every result file (no logs, no checkpoints) appended to the hash log. Metrics with NaN trials are
    summarised over the finite trials with their NaN count.
Run: python exp/addendum_mstar/analyze_mstar.py --require-freeze [--run-dir D --out F --hash-log F]"""
import os, sys, json, math, time, argparse, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy import stats
import mstar_common as mc
import v7_common as vc
import v7_aggregate as va
import v7_posthoc as ph

NB, NN, NC = mc.NB, mc.NN, mc.NC
LABEL = 'ADDENDUM V7-M: descriptive pinned replication on MSTAR-FSCIL; no gate, no hypothesis; not blind (V6 15 deg results known)'
HOST_TABLE = ('ncm', 'ncm_cont', 'cl2n', 'teen', 'fecam', 'logreg', 'binproto', 'teen_default', 'fecam_default', 'logreg_default')
ORDER_FREE = HOST_TABLE                       # final 5q == 6-way step asserted for all of them (SLDA is not order-free)
ARGMAX_NOTE = ('Placement uses argmax (top-1, first index on ties) as the published top-1 accuracy. Argmax breaks ties toward '
               'the base ids 0-3; the chip integer group-max scores tie often, so argmax penalises the chip new-class '
               'accuracy more than the host float scores; tie-credit values (*_tie) are reported alongside.')


def summ(x):
    """Mean, SD, range over the FINITE trials; n_nan counts the others (pre-freeze verification MINOR-5)."""
    x = np.asarray(x, float); fin = x[np.isfinite(x)]; n = len(fin)
    if n == 0:
        return dict(mean=None, sd=None, n=0, n_nan=int(len(x)), min=None, max=None)
    return dict(mean=float(fin.mean()), sd=float(fin.std(ddof=1)) if n > 1 else None, n=n, n_nan=int(len(x) - n),
                min=float(fin.min()), max=float(fin.max()))


def paired(d):
    """Paired differences over the FINITE trials, 95% t interval; n_nan counts the dropped trials."""
    d = np.asarray(d, float); fin = d[np.isfinite(d)]; n = len(fin)
    if n < 2:
        return dict(mean=float(fin.mean()) if n else None, sd=None, n=n, n_nan=int(len(d) - n), ci95_trials=None,
                    note='fewer than 2 finite trials')
    m = float(fin.mean()); sd = float(fin.std(ddof=1)); h = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
    return dict(mean=m, sd=sd, n=n, n_nan=int(len(d) - n), ci95_trials=[m - h, m + h],
                note='95% t interval over trials; shot/initialisation sampling only')


def curve_rows(rows, get):
    """Per trial: A (7 points), final base / new / HA (points), argmax variant of A."""
    out = []
    for r in rows:
        s = r['sessions']; assert len(s) == NN + 1
        assert s[0]['seen'] == list(range(NB)) and [x['seen'][-1] for x in s[1:]] == mc.NEW_IDS
        ev = [get(x) for x in s]
        fin = ev[-1]
        out.append(dict(A=[100 * e['all']['exp'] for e in ev], A_argmax=[100 * e['all']['argmax'] for e in ev],
                        base=100 * fin['base']['exp'], new=100 * fin['new']['exp'], HA=100 * fin['HA']['exp'],
                        within_new=100 * fin['within_new_exp'], new_to_base_mass=100 * fin['new_to_base_mass']))
    return out


def table(per):
    """Tie-credit summaries (V7 D-17) and the argmax (top-1, first index) summaries used for the FCPC placement."""
    A = np.array([p['A'] for p in per]); Aam = np.array([p['A_argmax'] for p in per])
    return dict(A_mean=A.mean(0).tolist(), A_sd=A.std(0, ddof=1).tolist(),
                A_argmax_mean=Aam.mean(0).tolist(), A_argmax_sd=Aam.std(0, ddof=1).tolist(),
                avg_acc_argmax=summ(Aam.mean(1)), pd_argmax=summ(Aam[:, 0] - Aam[:, -1]),
                avg_acc=summ(A.mean(1)), pd=summ(A[:, 0] - A[:, -1]),
                final_base=summ([p['base'] for p in per]), final_new=summ([p['new'] for p in per]),
                final_HA=summ([p['HA'] for p in per]), within_new=summ([p['within_new'] for p in per]),
                new_to_base_mass=summ([p['new_to_base_mass'] for p in per]), n_trials=len(per))


def chip_final_scores(zw, rep, Fte, U, NPC):
    k = f'r{rep}_K5_seq_s{NN}'
    W = vc.unpack_weights(zw[k], (Fte.shape[1], U)); TL = np.asarray(zw[k + '_TL'])
    return vc.group_scores(vc.potentials(Fte, W), NC, NPC, range(NC)), W, TL


def frontier_stats(Sc, Sh, y):
    """Final session: chip vs NCM(aug), exact frontier (posthoc) and registered 81-point sweep (aggregate)."""
    out = {}
    fr = {}
    for nm, S in (('chip', Sc), ('ncm', Sh)):
        beta, B, N, Q = ph.exact_frontier(S, y, nb=NB)
        b0, n0 = ph.default_point(S, y, nb=NB)
        fr[nm] = dict(lev=ph.levels(B, N), b0=b0, n0=n0, ausuc=ph.ausuc(B, N))
        j = int(np.searchsorted(beta, 0.0))                   # the default operating point lies on the exact frontier
        i = j if (j < len(beta) and beta[j] == 0.0) else (j if j % 2 == 0 else j - 1)
        assert abs(B[i] - b0) < 1e-9 and abs(N[i] - n0) < 1e-9, (nm, B[i], b0, N[i], n0)
    out['ausuc_chip'] = fr['chip']['ausuc']; out['ausuc_ncm'] = fr['ncm']['ausuc']
    out['chip_new_at_ncm_base_minus_ncm_new'] = float(ph.new_at_exact(fr['chip']['lev'], fr['ncm']['b0'])[0] - fr['ncm']['n0'])
    out['chip_new_minus_ncm_new_at_chip_base'] = float(fr['chip']['n0'] - ph.new_at_exact(fr['ncm']['lev'], fr['chip']['b0'])[0])
    out['default'] = {k: [fr[k]['b0'], fr[k]['n0']] for k in fr}
    cur = {}
    for nm, S in (('c', Sc), ('h', Sh)):                          # v7_aggregate.score_analyses rule, verbatim
        fin = S[np.isfinite(S)]; span = float(fin.max() - fin.min()) if fin.size else 1.0
        cur[nm] = va.bias_curve(S, y, NB, np.linspace(-span, span, 81))
    i0 = 40
    out['grid81_chip_new_at_ncm_base_minus_ncm_new'] = 100 * (va.new_at_base(*cur['c'], cur['h'][0][i0]) - cur['h'][1][i0])
    out['grid81_chip_new_minus_ncm_new_at_chip_base'] = 100 * (cur['c'][1][i0] - va.new_at_base(*cur['h'], cur['c'][0][i0]))
    return out


def analyze(run, replay_json=None):
    t0 = time.time(); read = []
    feat = f'{run}/feat/f_clite.npz'; Zf = np.load(feat); read.append(feat)
    meta = json.load(open(feat[:-4] + '.json')); mc.check_meta(meta)
    y = Zf['yte'].astype(int); Fte = Zf['Fte']
    res = dict(label=LABEL, protocol=mc.PROTOCOL_TAG, seed=meta['seed'], W_vendor=meta['W_vendor'], ceil=meta.get('ceil'),
               n_test=dict(base=int((y < NB).sum()), new=int((y >= NB).sum())), tables={}, checks={})
    # ---- learning arms
    arms, per_arm, scores_arm, Wfin = {}, {}, {}, {}
    for a in mc.ARMS_M:
        p = f'{run}/arms/{a}.json'; d = json.load(open(p)); read.append(p); arms[a] = d
        rows = sorted(d['runs'], key=lambda r: r['rep'])
        assert [r['rep'] for r in rows] == list(range(len(rows))) and all(r['K'] == 5 and r['mode'] == 'seq' for r in rows)
        per_arm[a] = curve_rows(rows, lambda s: s['test30']['seen'])
        res['tables'][a] = table(per_arm[a])
        zw = np.load(f'{run}/arms/{a}_weights.npz'); read.append(f'{run}/arms/{a}_weights.npz')
        NPC = rows[0]['NPC']; U = rows[0]['U']; scores_arm[a], Wfin[a] = [], []
        for r in rows:
            S, W, TL = chip_final_scores(zw, r['rep'], Fte, U, NPC)
            e = vc.evaluate(S, y, list(range(NC)), list(range(NB)), mc.NEW_IDS, per_class=False)
            assert abs(e['all']['exp'] - r['sessions'][-1]['test30']['seen']['all']['exp']) < 1e-12, 'recomputed score mismatch'
            assert vc.sha_array(W) == r['final_weight_sha']
            scores_arm[a].append(S); Wfin[a].append(W)
        if d['kind'] == 'chip_hw':
            res['checks'][f'{a}_chip_check_rows'] = [list(t) for t in sorted({tuple(r['chip_check_rows']) for r in rows})]
            res['checks'][f'{a}_predict_classes_agree_min'] = float(min(r['predict_classes_agree'] for r in rows))
            assert all(r['chip_check_rows'] == [vc.C['N_CHIP_CHECK']] * (NN + 1) for r in rows)
            assert all(r['predict_classes_agree'] == 1.0 for r in rows)
        res['checks'][f'{a}_trained_per_class_final_mean'] = np.mean([r['trained_per_class'] for r in rows], 0).tolist()
    # ---- host heads
    host_rows, host_scores = {}, {}
    for tag in ('host_aug', 'host_plain'):
        p = f'{run}/host/{tag}.json'; d = json.load(open(p)); read.append(p)
        zs = np.load(f'{run}/host/{tag}_scores.npz'); read.append(f'{run}/host/{tag}_scores.npz')
        seq = sorted([r for r in d['runs'] if r['mode'] == 'seq'], key=lambda r: r['rep'])
        step = {r['rep']: r for r in d['runs'] if r['mode'] == 'step'}
        host_rows[tag] = seq
        for h in HOST_TABLE:
            assert h in seq[0]['sessions'][1]['test30'], f'{tag}: head {h} missing'
            res['tables'][f'{tag}:{h}'] = table(curve_rows(seq, lambda s, h=h: s['test30'][h]))
            for r in seq:                                         # final 5q session == 6-way step (same shots), exact
                assert r['shots'] == step[r['rep']]['shots']
                if h in ORDER_FREE:
                    a_ = r['sessions'][-1]['test30'][h]['all']['exp']; b_ = step[r['rep']]['sessions'][-1]['test30'][h]['all']['exp']
                    assert a_ == b_, (tag, h, r['rep'], a_, b_)
        host_scores[tag] = [zs[f'ncm__r{r["rep"]}_K5_acq'].astype(np.float32) for r in seq]
        for r, S in zip(seq, host_scores[tag]):
            e = vc.evaluate(S, y, list(range(NC)), list(range(NB)), mc.NEW_IDS, per_class=False)
            assert e['all']['exp'] == r['sessions'][-1]['test30']['ncm']['all']['exp']
    res['checks']['final_5q_equals_step_order_independent_heads'] = True
    # ---- same shots across learners
    for a in mc.ARMS_M:
        for r, h in zip(sorted(arms[a]['runs'], key=lambda r: r['rep']), host_rows['host_aug']):
            assert r['shots'] == h['shots'], f'{a}: shots differ from host shots'
    res['checks']['same_shots_all_learners'] = True
    # ---- matched-base comparison, chip F vs binary NCM(aug), final session
    fs = [frontier_stats(Sc.astype(np.float64), Sh.astype(np.float64), y) for Sc, Sh in zip(scores_arm['F'], host_scores['host_aug'])]
    res['matched_base_F_vs_ncm_aug'] = {
        k: (paired([f[k] for f in fs]) if 'minus' in k else summ([f[k] for f in fs]))
        for k in ('ausuc_chip', 'ausuc_ncm', 'chip_new_at_ncm_base_minus_ncm_new', 'chip_new_minus_ncm_new_at_chip_base',
                  'grid81_chip_new_at_ncm_base_minus_ncm_new', 'grid81_chip_new_minus_ncm_new_at_chip_base')}
    res['matched_base_F_vs_ncm_aug']['ausuc_diff'] = paired([f['ausuc_chip'] - f['ausuc_ncm'] for f in fs])
    res['matched_base_F_vs_ncm_aug']['note'] = ('exact frontier of an additive offset on the 6 new-class columns (oracle '
                                                'operating points, swept on the test scores; descriptive); AUSUC as fraction')
    # ---- hardware - software
    pf = {a: per_arm[a] for a in mc.ARMS_M}
    hwsw = {}
    for k in ('A7', 'new', 'HA', 'avg'):
        g = (lambda p: p['A'][-1]) if k == 'A7' else ((lambda p: np.mean(p['A'])) if k == 'avg' else (lambda p, k=k: p[k]))
        hwsw[k] = dict(F_minus_F_sw=paired([g(a) - g(b) for a, b in zip(pf['F'], pf['F_sw'])]),
                       F_sw_minus_F_sw_alt=paired([g(a) - g(b) for a, b in zip(pf['F_sw'], pf['F_sw_alt'])]),
                       abs_F_minus_F_sw=summ([abs(g(a) - g(b)) for a, b in zip(pf['F'], pf['F_sw'])]),
                       abs_F_sw_minus_F_sw_alt=summ([abs(g(a) - g(b)) for a, b in zip(pf['F_sw'], pf['F_sw_alt'])]))
    agree = lambda A, B: [float((a.argmax(1) == b.argmax(1)).mean()) for a, b in zip(A, B)]
    bits = lambda A, B: [float((a == b).mean()) for a, b in zip(A, B)]
    hwsw['final_argmax_agreement'] = dict(F_vs_F_sw=summ(agree(scores_arm['F'], scores_arm['F_sw'])),
                                          F_sw_vs_F_sw_alt=summ(agree(scores_arm['F_sw'], scores_arm['F_sw_alt'])))
    hwsw['final_weight_bit_agreement'] = dict(F_vs_F_sw=summ(bits(Wfin['F'], Wfin['F_sw'])),
                                              F_sw_vs_F_sw_alt=summ(bits(Wfin['F_sw'], Wfin['F_sw_alt'])))
    res['hw_minus_sw'] = hwsw
    # ---- learning times
    tim = {}
    for a in mc.ARMS_M:
        T = json.load(open(f'{run}/arms/{a}_timing.json')); read.append(f'{run}/arms/{a}_timing.json')
        fit = np.array([t['fit_s'] for t in sorted(T, key=lambda t: t['rep'])])
        tim[a] = dict(base_fit_s=summ(fit[:, 0]), incremental_session_fit_s=summ(fit[:, 1:].ravel()),
                      per_session_mean_s=fit.mean(0).tolist(), n_base_samples=None)
    for tag in ('host_aug', 'host_plain'):
        T = json.load(open(f'{run}/host/{tag}_timing.json')); read.append(f'{run}/host/{tag}_timing.json')
        tim[tag] = dict(per_trial_s=summ([t['rep_s'] for t in T['reps']]),
                        per_head_s={h: summ([t.get(h, 0.0) for t in T['reps']]) for h in HOST_TABLE if h in T['reps'][0]},
                        note='host seconds per trial cover both cases (5q and 6-way step); CPU, 8 threads')
    res['learning_times'] = tim
    # ---- placement next to FCPC Table 5 (descriptive)
    ours = {'F (chip)': 'F', 'F_sw': 'F_sw', 'NCM(aug)': 'host_aug:ncm', 'continuous NCM(aug)': 'host_aug:ncm_cont',
            'CL2N(aug)': 'host_aug:cl2n', 'TEEN(aug)': 'host_aug:teen', 'FeCAM(aug)': 'host_aug:fecam',
            'logistic regression(aug)': 'host_aug:logreg', 'binary prototype(aug)': 'host_aug:binproto'}
    place = [dict(method=k, source='FCPC Table 5', readout='published top-1', A=v[:7], avg_acc=v[7], pd=v[8])
             for k, v in mc.FCPC_TABLE5.items()]
    assert all(t in res['tables'] for t in ours.values()), [t for t in ours.values() if t not in res['tables']]
    for k, t in ours.items():                                 # argmax (top-1) as published; tie credit alongside
        T = res['tables'][t]
        place.append(dict(method=k, source='this addendum', readout='argmax (top-1, first index on ties)',
                          A=T['A_argmax_mean'], avg_acc=T['avg_acc_argmax']['mean'], pd=T['pd_argmax']['mean'],
                          A_tie=T['A_mean'], avg_acc_tie=T['avg_acc']['mean'], pd_tie=T['pd']['mean']))
    res['placement_FCPC_table5'] = dict(rows=place, source=mc.FCPC_SOURCE, caveat=mc.COMPARABILITY, readout_note=ARGMAX_NOTE)
    # ---- replay
    if replay_json and os.path.exists(replay_json):
        rr = json.load(open(replay_json)); read.append(replay_json); res['checks']['replay'] = dict(verdict=rr['verdict'], n_keys=rr['n_keys'])
    else:
        res['checks']['replay'] = dict(verdict='NOT RUN')
    res['inputs'] = {os.path.relpath(p, vc.REPO): vc.sha256_file(p) for p in read}
    res['wall_s'] = round(time.time() - t0, 1)
    return res


def result_files(run):
    """Every file of the run tree except checkpoints, logs (hashed once at the end of run_real.sh), partial and temp files."""
    out = []
    for p in sorted(glob.glob(f'{run}/**/*', recursive=True)):
        rel = os.path.relpath(p, run)
        if (os.path.isfile(p) and '/ckpt/' not in f'/{rel}' and not f'/{rel}'.startswith('/logs/')
                and not os.path.basename(p).startswith(('.part_', '.tmp'))):
            out.append(p)
    return out


def append_hash_log(log, paths, header):
    lines = [f'# {header}'] + [f'{vc.sha256_file(p)}  {os.path.relpath(p, vc.REPO)}' for p in paths]
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, 'a') as fh:
        fh.write('\n'.join(lines) + '\n'); fh.flush(); os.fsync(fh.fileno())
    return len(paths)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--run-dir', default=mc.RUN); ap.add_argument('--out', default=mc.RESULT)
    ap.add_argument('--hash-log', default=mc.HASH_LOG); ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv)
    if A.require_freeze:
        mc.verify_freeze_m(script=__file__)
    res = analyze(A.run_dir, f'{A.run_dir}/replay/replay_result.json')
    res['addendum_freeze_sha256'] = mc.freeze_sha_m() if os.path.exists(mc.FREEZE_M) else None
    va.write_strict(A.out, res)
    n = append_hash_log(A.hash_log, result_files(A.run_dir) + [A.out], f'analysis {os.path.relpath(A.out, vc.REPO)}')
    print(f'result written: {A.out}; {n} files hashed into {A.hash_log}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
