"""V8-C F_sep (ADDENDUM_V8C.md section 7.4): the rule configuration selected for SEPARATION by the frozen ADDENDUM_V7_P3
P3-1 procedure, re-run on each V8-C backbone's base data, plus the same-W binary prototype that H7 compares it with.
Software only (no chip). Reuses the P3/review_pubscope code unchanged by import:
  exp/v7_posthoc_p3_tune_rule.py   grids LCS, NPCS, WFS, IPS, MPS, PDS, EDGE; pseudo_metrics; choose; s3_configs; job;
                                   init_worker (the S1 -> S2 -> S3 staging below is that script's main() for criterion
                                   'sep' only, without its V7-specific checks against rule_sweep_grid.json)
  rule_core.pseudo_split           the D-TUNE pseudo-incremental base split (host_baselines_v7.tune), read through
                                   host_baselines_v7.KeyGuard(TUNE_KEYS): no test, real-shot or pool array can be read
  pseudo_frontier_diag.pseudo_scores, v7_posthoc_p3_common.host_session, host_baselines_v7.BinProto / Ctx
In this process rule_core.feat_path / fold_meta and v7_posthoc_p3_common.meta are pointed at the V8-C backbone (the
P3 functions look them up at call time); Pool workers are forked and inherit this.
  select BACKBONE_DIR  -> BACKBONE_DIR/fsep/select.json (chosen {lc, npc, wf, ip, mp, pd}, W, pseudo metrics, stages)
  samew  BACKBONE_DIR  -> BACKBONE_DIR/arms/binproto_sameW_scores.npz: binary prototype with W = the F_sep W (W of the
                          selected configuration), K = 5 step acq aug, 30 repeats (keys r{rep}_K5_acq, float32), as
                          host_baselines_v7 builds and scores it; check: the same code at W_vendor reproduces the saved
                          host binproto scores of repeat 0 exactly (else abort).
Run: python exp/v8c/v8c_fsep.py select|samew BACKBONE_DIR [--repeats R] [--workers N] [--require-freeze]"""
import os, sys, json, time, itertools, argparse
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, EXP)
import numpy as np
import v8c_common as v8


def point_at(bd):
    vc = v8.apply(root=os.path.dirname(os.path.abspath(bd)))
    import v7_posthoc_p3_common as pc
    import v7_posthoc_p3_tune_rule as tr
    rc = pc.rc
    feat = f'{os.path.abspath(bd)}/feat/f_clite.npz'; meta = json.load(open(feat[:-4] + '.json'))
    f = int(meta['fold'])
    rc.feat_path = lambda ff: feat
    rc.fold_meta = lambda ff: meta
    pc.meta = lambda ff: meta
    rc._FEAT.clear()
    return vc, pc, tr, rc, f, feat, meta


def select(bd, workers):
    vc, pc, tr, rc, f, feat, meta = point_at(bd)
    t0 = time.perf_counter(); cache = {}

    def run(cfgs, pool):
        todo = [c for c in cfgs if tr.ckey(c) not in cache]
        todo.sort(key=lambda c: -c['npc'] * c['wf'])
        for ff, c, r in pool.imap_unordered(tr.job, [(f, c) for c in todo], chunksize=1):
            cache[tr.ckey(c)] = dict(fold=ff, cfg=c, key=tr.ckey(c), **r)
        return [cache[tr.ckey(c)] for c in cfgs]
    s1 = [dict(lc=lc, npc=n, wf=w, ip=1.0, mp=0.1, pd=0.25) for lc, n, w in itertools.product(tr.LCS, tr.NPCS, tr.WFS)]
    with Pool(workers, initializer=tr.init_worker) as pool:
        R1 = run(s1, pool); b1, _ = tr.choose(R1, 'sep')
        s2 = [dict(lc=b1['cfg']['lc'], npc=b1['cfg']['npc'], wf=b1['cfg']['wf'], ip=ip, mp=mp, pd=pd)
              for ip, mp, pd in itertools.product(tr.IPS, tr.MPS, tr.PDS) if mp <= ip]
        R2 = run(s2, pool); b2, _ = tr.choose(R2, 'sep')
        s3 = tr.s3_configs(b2['cfg']); R3 = run(s3, pool); b3, n3 = tr.choose(R2 + R3, 'sep')
    reg = cache.get(tr.ckey(rc.REGISTERED))
    out = dict(label='V8-C F_sep: P3-1 selection by pseudo-AUSUC (criterion sep) on this backbone\'s base data only',
               backbone=os.path.basename(os.path.abspath(bd)), fold=f, chosen=b3['cfg'], chosen_W=int(b3['W']),
               W_vendor=int(meta['W_vendor']), chosen_metrics={k: b3[k] for k in ('ausuc', 'wn', 'HA', 'base', 'new')},
               registered_metrics={k: reg[k] for k in ('ausuc', 'wn', 'HA', 'base', 'new')} if reg else None,
               s1_best=b1['cfg'], s2_best=b2['cfg'], s3_tried=s3, n_tied=n3, edges_remaining=tr.edges_of(b3['cfg']),
               hard_edges=tr.hard_edges_of(b3['cfg']), keys_read=b3['keys_read'],
               errors=[(r['key'], r['error']) for r in cache.values() if r['error']], n_configs=len(cache),
               features_sha256=vc.sha256_file(feat), wall_s=round(time.perf_counter() - t0, 1))
    assert set(out['keys_read']) <= set(pc.hb.TUNE_KEYS), out['keys_read']
    vc.atomic_json(f'{bd}/fsep/select.json', out)
    print(f'[{out["backbone"]}] F_sep selected: {b3["cfg"]} (W {b3["W"]}); {len(cache)} configurations, {len(out["errors"])} errors', flush=True)
    return 0


def samew(bd, R):
    vc, pc, tr, rc, f, feat, meta = point_at(bd)
    hb = pc.hb
    sel = json.load(open(f'{bd}/fsep/select.json')); W = int(sel['chosen_W'])
    Z = dict(np.load(feat)); NB, NC = 35, 40
    ctx = hb.Ctx(Z['Ftr'], Z['ytr'], list(range(NB)), NC, {'test30': Z['Fte']}, binary=True, seed=meta['seed'])
    saved = np.load(f'{bd}/host/host_aug_scores.npz')['binproto__r0_K5_acq']
    chk = hb.BinProto(ctx, int(meta['W_vendor'])).scores(pc.host_session(Z, f, 0))['test30']
    if not np.array_equal(np.asarray(chk, np.float32), np.asarray(saved, np.float32)):
        raise SystemExit('BinProto at W_vendor does not reproduce the saved host binproto scores (repeat 0); aborting')
    bp = hb.BinProto(ctx, W); out = {}
    for rep in range(R):
        out[f'r{rep}_K5_acq'] = np.asarray(bp.scores(pc.host_session(Z, f, rep))['test30'], np.float32)
    vc.atomic_npz(f'{bd}/arms/binproto_sameW_scores.npz', **out)
    vc.atomic_json(f'{bd}/arms/binproto_sameW.json', dict(W=W, W_vendor=int(meta['W_vendor']), repeats=R, K=5,
                                                          check_Wvendor_reproduces_saved_rep0=True, features_meta_sha=meta['sha']))
    print(f'[{os.path.basename(bd)}] same-W binary prototype (W {W}) scored for {R} repeats', flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('select', 'samew')); ap.add_argument('bd')
    ap.add_argument('--repeats', type=int, default=None); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv)
    if A.require_freeze:
        v8.apply(); v8.verify_freeze8(script=__file__)
    if A.cmd == 'select':
        return select(os.path.abspath(A.bd), A.workers)
    return samew(os.path.abspath(A.bd), A.repeats or v8.cfg()['repeats'])


if __name__ == '__main__':
    sys.exit(main())
