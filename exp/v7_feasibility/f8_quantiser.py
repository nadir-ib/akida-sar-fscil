"""V7 feasibility F8 (c1 PLAN §4.6, §5 G2; R24). SYNTHETIC data only. Identifies the 1-bit spike-generator quantiser rule:
the continuous input x of spike_generator/relu (keras host forward, extract_continuous_v7.forward) is binarised with candidate
rules and compared with the chip bits (extract_features_v7.Chip, under v7_common.chip_lock()) on 500 synthetic images, for every
C-lite grid ceiling and two trunks (vendor model cut at spike_generator/relu; a 1-epoch synthetic fine-tune from S-2 if present).
Candidates: x > c/2 (cnn2snn QuantizedReLU: ceil_through((x - step/2)/step), clip [0, 1]), x >= c/2, x > c, x >= c; also the
keras quantised layer output and the float16-stored x. Rule: agreement >= 0.999 -> 'exact', else 'approximate'.
Output: docs/paper/evidence/v7_feasibility/F8.json. Run: python exp/v7_feasibility/f8_quantiser.py"""
import os, sys, json, time, subprocess
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, EXP)
import numpy as np
import v7_common as vc
import v7_data as vd

OUT = f'{vc.REPO}/docs/paper/evidence/v7_feasibility/F8.json'
VENDOR = f'{vc.RUNS}/tmp/f8/vendor_trunk'; S2 = f'{vc.RUNS}/tmp/s2/a/B1ft'


def vendor_trunk():
    if not os.path.exists(f'{VENDOR}/model_quant_trunk.h5'):
        p = vd.run_signal_retry([vd.PY, '-c', f'''import sys, os; sys.path.insert(0, {EXP!r})
import pt_finetune_v7 as pf
q, m, trunk = pf.build(35, 0); os.makedirs({VENDOR!r}, exist_ok=True); trunk.save({VENDOR!r} + "/model_quant_trunk.h5")'''],
                           env=vd.env(), capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-1500:]
    return VENDOR


def main():
    from tensorflow import keras
    import extract_features_v7 as ef
    t0 = time.time()
    X = np.random.default_rng(88).integers(0, 256, (500, 128, 128, 1), dtype=np.uint8)
    trunks = {'vendor_cut': vendor_trunk()}
    if os.path.exists(f'{S2}/model_quant_trunk.h5'):
        trunks['synthetic_finetune_1epoch'] = S2
    lock = vc.chip_lock(); res = dict(check='F8', synthetic=True, n_images=500, trunks={}, loadavg_start=os.getloadavg())
    for tn, md in trunks.items():
        res['trunks'][tn] = {}
        for c in vc.C['CEIL_GRID']:
            q, L, _ = vd.load_trunk(md, c)
            x = np.concatenate([keras.Model(q.input, L.input).predict(vd.prep_uint8(X[i:i + 100]), verbose=0).reshape(100, -1)
                                   for i in range(0, 500, 100)]).astype(np.float32)
            kq = np.concatenate([keras.Model(q.input, L.output).predict(vd.prep_uint8(X[i:i + 100]), verbose=0).reshape(100, -1)
                                 for i in range(0, 500, 100)])
            chip = ef.Chip(md, c); B = chip(X).astype(bool)
            rules = {'x>c/2': x > c / 2, 'x>=c/2': x >= c / 2, 'x>c': x > c, 'x>=c': x >= c,
                     'keras_layer_output>0': kq > 0, 'float16(x)>c/2': x.astype(np.float16).astype(np.float32) > c / 2}
            ag = {k: float((v == B).mean()) for k, v in rules.items()}
            best = max(ag, key=ag.get); mis = rules['x>c/2'] != B
            d = np.abs(x[mis] - c / 2)
            res['trunks'][tn][str(c)] = dict(agreement=ag, best_rule=best, chip_occupancy=float(B.mean()), passes=chip.passes,
                                             n_bits=int(B.size), n_mismatch_gt_half=int(mis.sum()),
                                             mismatch_dist_to_threshold=dict(max=float(d.max()) if d.size else 0.0,
                                                                             median=float(np.median(d)) if d.size else 0.0,
                                                                             rel_step_max=float(d.max() / c) if d.size else 0.0),
                                             x_range=[float(x.min()), float(x.max())])
            chip.close(); del chip
            print(f'F8 {tn} ceil {c}: best {best}', flush=True)
    allag = [v['agreement']['x>c/2'] for t in res['trunks'].values() for v in t.values()]
    f16 = [v['agreement']['float16(x)>c/2'] for t in res['trunks'].values() for v in t.values()]
    res['rule'] = 'bit = x > ceil/2 (x = input of spike_generator/relu)'
    res['min_agreement'] = float(min(allag)); res['min_agreement_float16'] = float(min(f16))
    res['label'] = 'exact' if min(allag) >= 0.999 else 'approximate'
    res['label_float16_storage'] = 'exact' if min(f16) >= 0.999 else 'approximate'
    res['loadavg_end'] = os.getloadavg()
    vc.atomic_json(OUT, res); vc.write_meta(OUT, __file__, sys.argv, time.time() - t0)
    lock.close()                                               # every Chip was closed above
    print(f"F8 label {res['label']} (float16 storage: {res['label_float16_storage']})", flush=True)


if __name__ == '__main__':
    main()
