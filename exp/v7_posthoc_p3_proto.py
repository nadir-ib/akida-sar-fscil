"""ADDENDUM V7-P3, P3-3: the binary prototype as learning-layer weights (host side and akida software backend only).

(i) Constraint, every fold and repeat (training side only): every binary-prototype column (35 base classes from their
    training means, 5 new classes from shots + copies, host_baselines_v7.BinProto rule, W = W_vendor) has exactly W ones,
    i.e. it is a legal weight vector of an AkidaUnsupervised unit with num_weights = W.
(ii) Software backend, fold 0, repeats 0-29: the 40 prototype columns are written with set_variable('weights') into
    (a) the V7 learning layer at NPC = 1 (FullyConnected(40) compiled with AkidaUnsupervised(num_weights=W, num_classes=40,
        learning_competition=0.1)),
    (b) the same layer at NPC = 10 (each class's 10 units = its prototype; the V7 arm shape, U = 400),
    (c) a non-learning FullyConnected(40) (not compiled with an optimizer).
    For each: read-back weights equal the written ones; model.forward() potentials on test_30 equal host X@B exactly;
    the group-max class scores equal the saved binary-prototype scores host/host_aug_scores.npz:binproto bit for bit.
    Readouts: number of differing entries (potentials, class scores) and of rows whose argmax set differs. No accuracy.
Freeze gate (M-1): a non-dry run calls common.open_test_gate first and raises before the freeze.
--dry: fold 0, rep 0; base-validation images (Fva) replace test_30 and only the comparison with host X@B is made (the saved
    test matrices are not read). Output: docs/paper/evidence/v7_posthoc_p3/proto.json (--dry: dry/proto_dry.json)
A chip variant (the same three layers mapped to the AKD1500, on-chip forward of test_30 against host X@B) needs chip time
and is NOT implemented or run here (ADDENDUM_V7_P3.md, P3-3 chip, optional).
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_p3_proto.py [--dry]"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_posthoc_p3_common as pc

rc, vc, hb, vf = pc.rc, pc.vc, pc.hb, pc.vf


def protos(f, Z, rep, W):
    """(DIM, 40) uint8 prototype matrix exactly as host_baselines_v7.BinProto scores it (class means -> top-W)."""
    sess = pc.host_session(Z, f, rep)
    ctxm = {c: Z['Ftr'][Z['ytr'] == c].astype(np.float64).mean(0) for c in range(pc.NB)}
    m = {**ctxm, **{c: sess.new[c].mean(0) for c in sess.new}}
    bp = hb.BinProto(None, W)
    return np.stack([bp.proto(m[c]) for c in range(pc.NC)], 1)


def build(DIM, U, W, learn):
    import akida
    from akida import InputData, FullyConnected, AkidaUnsupervised
    mdl = akida.Model()
    mdl.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
    mdl.add(FullyConnected(units=U, activation=False, name='edge'))
    if learn:
        mdl.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=pc.NC, learning_competition=pc.C['LC']))
    return mdl


def check_layer(B, Q, NPC, W, learn, Ssaved=None):
    DIM = B.shape[0]; Bu = np.repeat(B, NPC, axis=1); U = Bu.shape[1]
    mdl = build(DIM, U, W, learn)
    try:
        mdl.layers[-1].set_variable('weights', Bu.reshape(1, 1, DIM, U).astype(np.int8))
    except Exception as e:
        return dict(accepted=False, error=repr(e))
    back = np.asarray(mdl.layers[-1].get_variable('weights')).reshape(DIM, U)
    assert mdl.device is None and str(mdl.sequences[0].backend).endswith('Software')
    Pm = np.concatenate([np.asarray(mdl.forward(rc.X4(Q[i:i + 2000], DIM))).reshape(-1, U) for i in range(0, len(Q), 2000)]).astype(np.int64)
    Ph = vc.potentials(Q, Bu).astype(np.int64)
    out = dict(accepted=True, readback_equal=bool(np.array_equal(back, Bu)), ones_per_unit=sorted(set(Bu.sum(0).tolist())),
               potentials_diff_entries=int((Pm != Ph).sum()), n_rows=int(len(Q)))
    if Ssaved is not None:
        S = vc.group_scores(Pm, pc.NC, NPC, range(pc.NC))
        Ss = np.asarray(Ssaved, np.float32); am = lambda X: X == X.max(1, keepdims=True)
        out.update(scores_diff_entries=int((S != Ss).sum()), argmax_set_diff_rows=int((am(S) != am(Ss)).any(1).sum()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); A = ap.parse_args(argv)
    if not A.dry:
        pc.open_test_gate(os.path.abspath(__file__))           # M-1: raises before the freeze
    t0 = time.perf_counter(); res = dict(label=pc.LABEL + ' | P3-3 binary prototype as learning-layer weights' + (' | DRY RUN' if A.dry else ''))
    # (i) constraint, training side
    viol, n = [], 0
    for f in ([0] if A.dry else pc.FOLDS):
        Z = pc.load_fold(f, dry=True); W = int(pc.meta(f)['W_vendor'])
        for rep in ([0] if A.dry else range(pc.R)):
            B = protos(f, Z, rep, W); n += B.shape[1]
            bad = np.where(B.sum(0) != W)[0]
            viol += [dict(fold=f, rep=rep, cls=int(c), ones=int(B[:, c].sum()), W=W) for c in bad]
    res['constraint'] = dict(n_columns=n, n_violations=len(viol), violations=viol[:20])
    # (ii) software backend, fold 0
    f = 0; W = int(pc.meta(f)['W_vendor'])
    Z = pc.load_fold(f, dry=A.dry)
    Q = Z['Fva'] if A.dry else Z['Fte']
    layers = {'learning_npc1': (1, True), 'learning_npc10': (10, True), 'nonlearning_npc1': (1, False)}
    rows = []
    for rep in ([0] if A.dry else range(pc.R)):
        B = protos(f, Z, rep, W)
        Ss = None if A.dry else pc.saved_scores(f, 'host', 'binproto', rep)
        rows.append(dict(rep=rep, **{nm: check_layer(B, Q, npc, W, learn, Ss) for nm, (npc, learn) in layers.items()}))
    res['software_fold0'] = dict(queries='Fva (dry stand-in)' if A.dry else 'test_30', W=W, reps=rows)
    keys = ('potentials_diff_entries', 'scores_diff_entries', 'argmax_set_diff_rows')
    res['software_fold0_totals'] = {nm: {k: int(sum(r[nm][k] for r in rows)) for k in keys if all(k in r[nm] for r in rows)} |
                                    dict(all_accepted=all(r[nm]['accepted'] for r in rows),
                                         all_readback_equal=all(r[nm].get('readback_equal', False) for r in rows)) for nm in layers}
    t = res['software_fold0_totals']
    ok = all(v['all_accepted'] and v['all_readback_equal'] and all(v.get(k, 0) == 0 for k in keys) for v in t.values())
    res['wording'] = ('In the software backend, the host-computed binary prototype could be written into the learning layer, and '
                      'into a non-learning layer, and reproduced the host\'s prototype scores exactly.' if ok and not A.dry else
                      ('not applicable (dry run)' if A.dry else 'LIMITATION: ' + json.dumps({k: v for k, v in t.items()})))
    res['constraint_wording'] = ('every prototype column had exactly W ones' if not viol else f'{len(viol)} prototype columns did not have W ones')
    res['env'] = pc.env_meta()
    res['wall_s'] = time.perf_counter() - t0
    pc.write_json(f'{pc.DRY_OUT}/proto_dry.json' if A.dry else f'{pc.OUT}/proto.json', res)
    print(json.dumps(res['constraint'] | {'totals': res['software_fold0_totals']}, indent=0)[:1500])
    return 0


if __name__ == '__main__':
    sys.exit(main())
