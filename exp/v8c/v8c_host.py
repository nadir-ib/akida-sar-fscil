"""V8-C host heads (ADDENDUM_V8C.md section 5, disk rule D1): the unchanged exp/host_baselines_v7.py (tuning, every head,
every readout written to host_aug.json), with ONE change made in this process: the per-repeat score matrices that it saves
(ckpt/*_s.npz and host_aug_scores.npz) are restricted to the heads the registered V8-C readouts use:
  ncm (binary NCM, aug), ncm_cont (continuous NCM), binproto (binary prototype), multiproto10 (chain member that can set
  the common base). All heads are still computed and evaluated; their default-point readouts stay in host_aug.json.
V7 saved 20 heads (2.5 GB per fold); four heads at the V8-C test size take about 0.25 GB per backbone (float32, unchanged).
Run: python exp/v8c/v8c_host.py FEAT --out-dir D [host_baselines_v7.py args]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import v8c_common as v8

KEEP_HEADS = ('ncm', 'ncm_cont', 'binproto', 'multiproto10')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = None
    if '--root' in argv:
        i = argv.index('--root'); root = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    v8.apply(root=root)
    import host_baselines_v7 as hb
    orig = hb.run_rep

    def run_rep_kept(*a, **k):
        rows, scores, timing = orig(*a, **k)
        kept = {key: v for key, v in scores.items() if key.split('__')[0] in KEEP_HEADS}
        assert len({key.split('__')[0] for key in kept}) == len(KEEP_HEADS), sorted({key.split('__')[0] for key in scores})
        return rows, kept, timing
    hb.run_rep = run_rep_kept
    return hb.main(argv)


if __name__ == '__main__':
    sys.exit(main())
