"""V8-C binary features in the akida SOFTWARE backend (ADDENDUM_V8C.md section 5): the unchanged exp/extract_features_v7.py
(occupancy grid, C-lite choice, full extraction, checkpoints, meta), with its Chip class replaced in this process by SwChip:
the same vd.load_trunk(model, ceil) -> cnn2snn.convert -> akida forward of vd.prep_uint8 inputs in chunks of 128, but the
converted model is NOT mapped to a device, so akida runs it in its software backend. The device lock is not taken (no
device is opened). Bit identity with the AKD1500 is checked separately: on the host against the saved V7 chip features
(v8c_p0_swcheck.py, pre-freeze) and on the board for every V8-C backbone (board/v8c_board_bitcheck.py).
Arguments are those of extract_features_v7.py. The full extraction must write feat/f_clite_raw.npz (v8c_alias45.py then
adds the 45-degree schema slot).
Run: python exp/v8c/v8c_extract_sw.py RUN_DIR (--train-only --ceil C | --choose DIR | --clite F) --out OUT [--require-freeze]"""
import os, sys, time
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8


class _NoLock:
    def close(self):
        pass


def make_swchip(vd):
    class SwChip:
        """Interface of extract_features_v7.Chip; software backend (no map)."""
        backend = 'akida software (no device mapped)'

        def __init__(self, model_dir, ceil):
            from cnn2snn import convert, set_akida_version, AkidaVersion
            self.q, self.L, self.ceil = vd.load_trunk(model_dir, ceil)
            with set_akida_version(AkidaVersion.v1):
                self.ak = convert(self.q)
            assert self.ak.device is None
            self.passes = ['sw'] + [len(s.passes) for s in self.ak.sequences]
            self.n = 0; self.t = 0.0

        def __call__(self, X):
            t0 = time.perf_counter()
            Z = np.concatenate([self.ak.forward(vd.prep_uint8(X[i:i + 128])) for i in range(0, len(X), 128)]).reshape(len(X), -1)
            assert set(np.unique(Z).tolist()) <= {0, 1}, 'spike-generator output not binary'
            self.t += time.perf_counter() - t0; self.n += len(X)
            return Z.astype(np.uint8)

        def close(self):
            import gc
            self.ak = None; gc.collect()
    return SwChip


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = None
    if '--root' in argv:
        i = argv.index('--root'); root = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    vc = v8.apply(root=root)
    import v7_data as vd
    import extract_features_v7 as efv
    efv.Chip = make_swchip(vd)
    vc.chip_lock = lambda *a, **k: _NoLock()            # no device is opened in this process
    if '--out' in argv and '--train-only' not in argv and '--choose' not in argv:
        out = argv[argv.index('--out') + 1]
        assert out.endswith('f_clite_raw.npz'), 'V8-C full extraction writes feat/f_clite_raw.npz'
    return efv.main(argv)


if __name__ == '__main__':
    sys.exit(main())
