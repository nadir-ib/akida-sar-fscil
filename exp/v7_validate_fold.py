"""V7 fold validator (c1 PLAN §4.13: DONE only after every expected file, key, shape and repeat count is checked).
Checks one fold directory against exp/V7_SCHEMA.md and FINAL_PLAN A1/A5/A16 (arms, repeats, cases, readouts, heads,
saved scores and weights, features), then writes EOC_f{f}/DONE (JSON: time, SHA-256 of every result file) or
EOC_f{f}/FAILED (JSON: list of reasons). A previous DONE/FAILED that disagrees is renamed, never deleted.
Reasons name files and keys only; no value of any accuracy is ever written or printed. Prints the marker path only.

The SPEC block below is the single machine-readable statement of what a complete fold contains. Items that V7_SCHEMA.md
leaves implicit are marked 'SPEC choice' and are reported to the parent for the schema.

Usage: v7_validate_fold.py --fold f [--root DIR]                       (real run: root = v7_common.RUNS)
       v7_validate_fold.py --fold f --root DIR --synthetic [--dims JSON] (tests only; root must not be the real RUNS)"""
import os, sys, json, time, argparse, zipfile, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc

C = vc.C
# ------------------------------------------------------------------ SPEC (shared by synth_tree.py and v7_aggregate.py)
CASES = [(1, 'step'), (5, 'step'), (10, 'step'), (5, 'seq')]
SCORE_KS = (5, 10)                                     # A16: final step-session test_30 scores for K5 and K10
CHIP_ARMS = {                                          # name: (kind, R, shot_mode, NPC rule)
    'F': ('chip_hw', C['R_PRIMARY'], 'acq', 'npc10'),
    'F_sw': ('chip_sw', C['R_PRIMARY'], 'acq', 'npc10'),
    'F_sw_alt': ('chip_sw', C['R_PRIMARY'], 'acq', 'npc10'),
    'F_sw_eps': ('chip_sw', C['R_PRIMARY'], 'acq', 'npc10'),
    'F1': ('chip_hw', C['R_PRIMARY'], 'acq', 'npc1'),
    'F1_sw': ('chip_sw', C['R_PRIMARY'], 'acq', 'npc1'),
    'C10': ('chip_hw', C['R_OTHER'], 'acq', 'npc10'),
    'C10_sw': ('chip_sw', C['R_OTHER'], 'acq', 'npc10'),
    'CR': ('chip_hw', C['R_OTHER'], 'acq', 'cr'),
    'F_file': ('chip_hw', C['R_OTHER'], 'file', 'npc10'),   # SPEC choice: file-shot variant of F in its own file
}
HOST_FILES = {'host_plain': (C['R_PRIMARY'], 'acq'), 'host_aug': (C['R_PRIMARY'], 'acq'),
              'host_plain_file': (C['R_OTHER'], 'file'), 'host_aug_file': (C['R_OTHER'], 'file')}
CHIP_READOUTS = ('seen', 'all', 'masked')
HOST_HEADS = ('ncm', 'cl2n', 'teen', 'binproto', 'slda', 'slda_frozen', 'fecam', 'ridge', 'ranpac', 'multiproto10',
              'logreg', 'nn1', 'ncm_cont', 'fecam_cont')    # '*_default' variants are allowed in addition
TESTS = ('test30', 'test45')
FEAT_KEYS = ('Ftr', 'ytr', 'tr_az', 'Fva', 'yva', 'va_az', 'Fnp', 'ynp', 'pool_az', 'Fnp_aug', 'Fte', 'yte', 'Fte45', 'yte45')
CONT_KEYS = ('Ctr', 'Cva', 'Cnp', 'Cnp_aug', 'Cte', 'Cte45')
ARRAY_KEYS = ('Xtr', 'ytr', 'tr_az', 'Xva', 'yva', 'va_az', 'Xnp', 'ynp', 'pool_az', 'Xte', 'yte', 'Xte45', 'yte45')
REAL_DIMS = dict(n_base=C['N_BASE'], n_new=C['N_NEW'], n_train=C['N_TRAIN'], n_val=C['N_VAL'], n_pool=C['N_POOL'],
                 n_test=C['N_TEST30'], n_test45=C['N_TEST45'], dim=C['MAX_SCORE'], img=128, n_copies=C['N_COPIES'],
                 n_chip_check=C['N_CHIP_CHECK'])


def npc(rule, K):
    return {'npc10': C['NPC_F'], 'npc1': 1}.get(rule) or max(1, K // 2)


def n_sessions(mode, n_new):
    return 2 if mode == 'step' else 1 + n_new


def score_key(rep, K, shot_mode, head=None):
    """Chip: r{rep}_K{K}_{shot_mode} (V7_SCHEMA). Host: {head}__r{rep}_K{K}_{shot_mode} (as host_baselines_v7.py writes it;
    the double underscore keeps heads such as slda_frozen unambiguous)."""
    k = f'r{rep}_K{K}_{shot_mode}'
    return f'{head}__{k}' if head else k


def weight_key(rep, K, mode, sess):
    return f'r{rep}_K{K}_{mode}_s{sess}'               # threshold_learning: same key + '_TL' (SPEC choice: per session)


def fold_dir(root, f):
    return f'{root}/EOC_f{f}'


def npz_headers(path):
    """{key: (shape, dtype)} of an .npz without decompressing the arrays (reads the .npy headers only)."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as fh:
                ver = np.lib.format.read_magic(fh)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0(fh) if ver == (1, 0)
                                         else np.lib.format.read_array_header_2_0(fh))
            out[name[:-4] if name.endswith('.npy') else name] = (tuple(shape), np.dtype(dtype))
    return out


# ------------------------------------------------------------------ checks
class Fold:
    def __init__(self, root, f, dims):
        self.root, self.f, self.d = root, f, dims; self.dir = fold_dir(root, f); self.errs = []
        self.nb, self.nn = dims['n_base'], dims['n_new']; self.nc = self.nb + self.nn
        self.base = list(range(self.nb)); self.new = list(range(self.nb, self.nc))
        self.ynp = self.pool_az = None

    def err(self, msg):
        self.errs.append(msg)

    def need(self, rel):
        p = f'{self.dir}/{rel}'
        if not os.path.exists(p):
            self.err(f'missing {rel}'); return None
        return p

    # ---- preparation and features
    def check_prep(self):
        if self.d.get('skip_prep'):                 # synthetic runner smoke (--dims only with --synthetic): features given
            p = self.need('host/host_tuning.json')
            if p and not vc.validate_output(p):
                self.err('unreadable host/host_tuning.json')
            return
        for rel in ('PREP_OK', 'B1ft/model_quant_trunk.h5', 'B1ft/manifest.json', 'host/host_tuning.json'):
            p = self.need(rel)
            if p and rel.endswith('.json') and not vc.validate_output(p):
                self.err(f'unreadable {rel}')
        if not any(vc.validate_output(f'{self.dir}/{r}') for r in ('occ/clite_choice.json', 'clite_choice.json')):
            self.err('missing or unreadable clite_choice.json (occ/ or fold root)')   # V7_SCHEMA leaves the folder open
        for c in C['CEIL_GRID']:
            self.need(f'occ/occ_{c}.json')
        if not os.path.exists(f'{self.root}/manifests/EOC_f{self.f}.json'):
            self.err(f'missing manifests/EOC_f{self.f}.json')

    def check_arrays(self):
        d = self.d; n = dict(tr=self.nb * d['n_train'], va=self.nb * d['n_val'], np=self.nn * d['n_pool'],
                             te=self.nc * d['n_test'], te45=self.nc * d['n_test45'])
        if self.d.get('skip_prep'):                     # audit A-m5: shot checks still need the pool labels and azimuths
            p = self.need('feat/f_clite.npz')
            if p:
                try:
                    z = np.load(p); self.ynp, self.pool_az, self.yte = np.asarray(z['ynp']), np.asarray(z['pool_az']), np.asarray(z['yte'])
                except Exception:
                    self.err('unreadable f_clite.npz (ynp / pool_az)')
            return
        p = self.need('arrays.npz')
        if p:
            try:
                h = npz_headers(p)
            except Exception:
                self.err('unreadable arrays.npz'); h = {}
            want = dict(Xtr=(n['tr'], d['img'], d['img'], 1), Xva=(n['va'], d['img'], d['img'], 1), Xnp=(n['np'], d['img'], d['img'], 1),
                        Xte=(n['te'], d['img'], d['img'], 1), Xte45=(n['te45'], d['img'], d['img'], 1),
                        ytr=(n['tr'],), tr_az=(n['tr'],), yva=(n['va'],), va_az=(n['va'],), ynp=(n['np'],), pool_az=(n['np'],),
                        yte=(n['te'],), yte45=(n['te45'],))
            for k in ARRAY_KEYS:
                if k not in h:
                    self.err(f'arrays.npz: missing key {k}')
                elif h[k][0] != want[k]:
                    self.err(f'arrays.npz: {k} shape {h[k][0]} != {want[k]}')
                elif k.startswith('X') and h[k][1] != np.uint8:
                    self.err(f'arrays.npz: {k} dtype {h[k][1]} != uint8')
        p = self.need('feat/f_clite.npz'); self.need('feat/f_clite.json')
        if p:
            try:
                z = np.load(p)
                miss = [k for k in FEAT_KEYS if k not in z.files]
                for k in miss:
                    self.err(f'f_clite.npz: missing key {k}')
                if not miss:
                    D = d['dim']
                    want = dict(Ftr=(n['tr'], D), Fva=(n['va'], D), Fnp=(n['np'], D), Fnp_aug=(n['np'], d['n_copies'], D),
                                Fte=(n['te'], D), Fte45=(n['te45'], D), ytr=(n['tr'],), tr_az=(n['tr'],), yva=(n['va'],),
                                va_az=(n['va'],), ynp=(n['np'],), pool_az=(n['np'],), yte=(n['te'],), yte45=(n['te45'],))
                    for k in FEAT_KEYS:
                        a = z[k]
                        if a.shape != want[k]:
                            self.err(f'f_clite.npz: {k} shape {a.shape} != {want[k]}'); continue
                        if k.startswith('F'):
                            if a.dtype != np.uint8 or (a.size and a.max() > 1):
                                self.err(f'f_clite.npz: {k} is not uint8 {{0,1}}')
                    lab = dict(ytr=(self.base, d['n_train']), yva=(self.base, d['n_val']), yte=(self.base + self.new, d['n_test']),
                               yte45=(self.base + self.new, d['n_test45']), ynp=(list(range(self.nn)), d['n_pool']))
                    for k, (cls, per) in lab.items():
                        u, cnt = np.unique(z[k], return_counts=True)
                        if u.tolist() != cls or not np.all(cnt == per):
                            self.err(f'f_clite.npz: {k} labels/counts differ from {len(cls)} classes x {per}')
                    self.ynp, self.pool_az = np.asarray(z['ynp']), np.asarray(z['pool_az'])
                    self.yte = np.asarray(z['yte'])
            except Exception as e:
                self.err(f'unreadable f_clite.npz ({type(e).__name__})')
        p = self.need('feat/c_cont.npz')
        if p:
            try:
                h = npz_headers(p)
                rows = dict(Ctr=n['tr'], Cva=n['va'], Cnp=n['np'], Cnp_aug=n['np'], Cte=n['te'], Cte45=n['te45'])
                for k in CONT_KEYS:
                    if k not in h:
                        self.err(f'c_cont.npz: missing key {k}')
                    elif h[k][0][0] != rows[k] or h[k][1] != np.float16:
                        self.err(f'c_cont.npz: {k} shape/dtype wrong')
            except Exception:
                self.err('unreadable c_cont.npz')

    # ---- result JSONs
    def check_eval(self, where, e, seen, chip_seen):
        if not isinstance(e, dict):
            self.err(f'{where}: not an evaluate dict'); return
        nb_seen = [c for c in seen if c < self.nb]; nn_seen = [c for c in seen if c >= self.nb]
        per = self.d['n_test45'] if '.test45.' in where else self.d['n_test']
        parts = [('base', len(nb_seen)), ('all', len(seen))] + ([('new', len(nn_seen))] if nn_seen else [])
        for part, ncls in parts:
            x = e.get(part)
            if not isinstance(x, dict):
                self.err(f'{where}: missing {part}'); continue
            for k in ('exp', 'argmax') + (('device',) if chip_seen else ()):
                v = x.get(k)
                if not isinstance(v, (int, float)) or not np.isfinite(v) or not 0 <= v <= 1:
                    self.err(f'{where}: {part}.{k} missing or out of [0,1]')
            if x.get('n') != ncls * per:
                self.err(f'{where}: {part}.n wrong')
        if nn_seen:
            ha = e.get('HA')
            if not isinstance(ha, dict) or not isinstance(ha.get('exp'), (int, float)) or not np.isfinite(ha['exp']):
                self.err(f'{where}: missing HA.exp')
            for k in ('within_new_exp', 'new_to_base_mass'):
                if not isinstance(e.get(k), (int, float)) or not np.isfinite(e[k]):
                    self.err(f'{where}: missing {k}')
        if not isinstance(e.get('n_all_neginf_rows'), int):
            self.err(f'{where}: missing n_all_neginf_rows')
        pc = e.get('per_class')
        if not isinstance(pc, dict) or sorted(int(k) for k in pc) != sorted(seen):
            self.err(f'{where}: per_class keys differ from the seen classes')

    def check_shots(self, where, shots, K, shot_mode):
        if not isinstance(shots, dict) or sorted(int(k) for k in shots) != self.new:
            self.err(f'{where}: shots keys differ from the new classes'); return
        if self.ynp is None:
            return
        for k, ix in shots.items():
            c = int(k) - self.nb
            if len(ix) != K or len(set(ix)) != K or not all(0 <= i < len(self.ynp) and self.ynp[i] == c for i in ix):
                self.err(f'{where}: shots of class {k} wrong (count, duplicates or pool class)'); continue
            if shot_mode == 'acq':
                az = [int(self.pool_az[i]) for i in ix]
                if any(vc.circ(a, b) < C['SHOT_MIN_GAP_DEG'] for a, b in itertools.combinations(az, 2)):
                    self.err(f'{where}: acquisition shots of class {k} closer than {C["SHOT_MIN_GAP_DEG"]} deg')

    def check_runs(self, rel, d, R, shot_mode, readouts, chip_seen_readout, kind):
        if not isinstance(d, dict):
            self.err(f'{rel}: not a JSON object'); return
        name = os.path.basename(rel)[:-5]
        if d.get('arm') != name or d.get('fold') != self.f or d.get('kind') != kind or not isinstance(d.get('config'), dict):
            self.err(f'{rel}: arm/fold/kind/config header wrong')
        cfg = d.get('config') or {}
        if kind != 'host':                              # A5 / audit A-m4: F_sw_eps is told apart per row, not by name
            if cfg.get('eps') is not (name == 'F_sw_eps'):
                self.err(f'{rel}: config.eps flag wrong for this arm')
            want = 0.1 if name == 'F_sw_eps' else C['OPT_DEFAULTS']['min_plasticity']
            bad = [r.get('rep') for r in (d.get('runs') or [])
                   if not isinstance(r.get('optimizer'), dict) or r['optimizer'].get('min_plasticity') != want]
            if bad:
                self.err(f'{rel}: runs[*].optimizer.min_plasticity missing or not the registered value ({len(bad)} rows)')
        runs = d.get('runs')
        if not isinstance(runs, list):
            self.err(f'{rel}: no runs'); return
        seen_keys = {}
        for r in runs:
            key = (r.get('rep'), r.get('K'), r.get('mode'), r.get('shot_mode'))
            if key in seen_keys:
                self.err(f'{rel}: duplicate run {key}')
            seen_keys[key] = r
        want = {(rep, K, mode, shot_mode) for rep in range(R) for K, mode in CASES}
        for k in sorted(want - set(seen_keys), key=str):
            self.err(f'{rel}: missing run rep={k[0]} K={k[1]} {k[2]} {k[3]}')
        for k in sorted(set(seen_keys) - want, key=str):
            self.err(f'{rel}: unexpected run {k}')
        for (rep, K, mode, sm), r in sorted(((k, v) for k, v in seen_keys.items() if k in want), key=lambda kv: str(kv[0])):
            w = f'{rel}[rep={rep},K={K},{mode}]'
            self.check_shots(w, r.get('shots'), K, sm)
            order = r.get('order')
            if mode == 'step' and order is not None:
                self.err(f'{w}: order must be null in step mode')
            if mode == 'seq' and (not isinstance(order, list) or sorted(order) != self.new):
                self.err(f'{w}: order is not a permutation of the new classes')
            ss = r.get('sessions')
            if not isinstance(ss, list) or len(ss) != n_sessions(mode, self.nn):
                self.err(f'{w}: wrong number of sessions'); continue
            for s, sess in enumerate(ss):
                if mode == 'step':
                    want_seen = self.base if s == 0 else self.base + self.new
                else:
                    want_seen = self.base + sorted(order[:s]) if isinstance(order, list) else None
                if want_seen is not None and sorted(sess.get('seen', [])) != want_seen:
                    self.err(f'{w}.s{s}: seen classes wrong')
                for t in TESTS:
                    td = sess.get(t)
                    if not isinstance(td, dict):
                        self.err(f'{w}.s{s}: missing {t}'); continue
                    for ro in readouts:
                        if ro not in td:
                            self.err(f'{w}.s{s}.{t}: missing readout {ro}'); continue
                        self.check_eval(f'{w}.s{s}.{t}.{ro}', td[ro], want_seen or sess.get('seen', []), chip_seen_readout and ro == 'seen')
            if kind == 'chip_hw':                       # fscil_chip_v7.py: rows compared on chip per session (aborts on a difference)
                cc = r.get('chip_check_rows')
                if not isinstance(cc, list) or len(cc) != len(ss) or any(x != self.d['n_chip_check'] for x in cc):
                    self.err(f'{w}: chip_check_rows missing or incomplete')
                if r.get('predict_classes_agree') != 1.0:        # REAUDIT m11: enforced by the producer, required here
                    self.err(f'{w}: predict_classes_agree missing or != 1.0')

    def check_scores(self, rel, R, shot_mode, heads, chip):
        p = self.need(rel)
        if not p:
            return
        try:
            h = npz_headers(p)
        except Exception:
            self.err(f'unreadable {rel}'); return
        rows = self.nc * self.d['n_test']
        for rep in range(R):
            for K in SCORE_KS:
                for hd in heads:
                    k = score_key(rep, K, shot_mode, hd)
                    if k not in h:
                        self.err(f'{rel}: missing key {k}')
                    elif h[k][0] != (rows, self.nc) or h[k][1] != (np.float16 if chip else np.float32):
                        self.err(f'{rel}: {k} shape/dtype wrong')
        if chip and not self.errs_in(rel):
            z = np.load(p)
            for k in z.files:
                a = z[k].astype(np.float32)
                if not np.all(np.isfinite(a)) or not np.all(a == np.rint(a)) or a.max() > C['MAX_SCORE'] or a.min() < 0:
                    self.err(f'{rel}: {k} not finite non-negative integers <= {C["MAX_SCORE"]}'); break

    def errs_in(self, rel):
        return any(e.startswith(rel) for e in self.errs)

    def check_weights(self, rel, R, rule):
        p = self.need(rel)
        if not p:
            return
        try:
            h = npz_headers(p)
        except Exception:
            self.err(f'unreadable {rel}'); return
        rows = -(-self.d['dim'] // 8)
        for rep in range(R):
            for K, mode in CASES:
                U = self.nc * npc(rule, K)
                for s in range(n_sessions(mode, self.nn)):
                    k = weight_key(rep, K, mode, s)
                    if k not in h or h[k][0] != (rows, U) or h[k][1] != np.uint8:
                        self.err(f'{rel}: {k} missing or not packed ({rows}, {U}) uint8')
                    if k + '_TL' not in h or h[k + '_TL'][0] != (U,):
                        self.err(f'{rel}: {k}_TL missing or shape wrong')

    def run(self):
        self.check_prep(); self.check_arrays()
        if self.f == 0 and not vc.validate_output(f'{self.dir}/arms/F_fit_timing.json'):
            self.err('missing arms/F_fit_timing.json (fold 0, D-EFF)')
        for arm, (kind, R, sm, rule) in CHIP_ARMS.items():
            rel = f'arms/{arm}.json'; p = self.need(rel)
            if p:
                try:
                    d = json.load(open(p))
                except Exception:
                    self.err(f'unreadable {rel}'); d = None
                if d is not None:
                    self.check_runs(rel, d, R, sm, CHIP_READOUTS, True, kind)
            self.check_scores(f'arms/{arm}_scores.npz', R, sm, (None,), True)
            self.check_weights(f'arms/{arm}_weights.npz', R, rule)
        for hf, (R, sm) in HOST_FILES.items():
            rel = f'host/{hf}.json'; p = self.need(rel)
            if p:
                try:
                    d = json.load(open(p))
                except Exception:
                    self.err(f'unreadable {rel}'); d = None
                if d is not None:
                    self.check_runs(rel, d, R, sm, HOST_HEADS, False, 'host')
            self.check_scores(f'host/{hf}_scores.npz', R, sm, HOST_HEADS, False)
        return self.errs


def result_files(fdir):
    out = []
    for sub in ('arms', 'host', 'feat'):
        if os.path.isdir(f'{fdir}/{sub}'):
            out += [f'{sub}/{n}' for n in sorted(os.listdir(f'{fdir}/{sub}')) if n.endswith(('.json', '.npz'))]
    return out


def validate(root, f, dims=None):
    """Returns (ok, reasons). Writes DONE or FAILED atomically; an existing marker of the other kind is renamed."""
    dims = dims or REAL_DIMS
    fd = fold_dir(root, f)
    if not os.path.isdir(fd):
        errs = [f'missing fold directory EOC_f{f}']
    else:
        errs = Fold(root, f, dims).run()
    ts = time.strftime('%Y-%m-%dT%H:%M:%S')
    os.makedirs(fd, exist_ok=True)
    keep, drop = ('DONE', 'FAILED') if not errs else ('FAILED', 'DONE')
    if os.path.exists(f'{fd}/{drop}'):
        os.replace(f'{fd}/{drop}', f'{fd}/{drop}.superseded_{ts.replace(":", "")}')
    if errs:
        vc.atomic_json(f'{fd}/FAILED', dict(fold=f, time=ts, by='v7_validate_fold.py', n_reasons=len(errs), reasons=errs[:500]))
    else:
        shas = {rel: vc.sha256_file(f'{fd}/{rel}') for rel in result_files(fd)}
        vc.atomic_json(f'{fd}/DONE', dict(fold=f, time=ts, by='v7_validate_fold.py', sha256=shas))
    return not errs, errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fold', type=int, required=True); ap.add_argument('--root', default=vc.RUNS)
    ap.add_argument('--synthetic', action='store_true'); ap.add_argument('--dims', default=None)
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    if a.synthetic and root == os.path.abspath(vc.RUNS):
        ap.error('--synthetic must not point at the real runs_v7 root')
    if (a.dims or root != os.path.abspath(vc.RUNS)) and not a.synthetic:
        ap.error('--dims and a non-default --root are for synthetic tests only (--synthetic)')
    if not a.synthetic:
        vc.verify_freeze(script=__file__)                    # REAUDIT m1: DONE is written only by frozen code
    dims = dict(REAL_DIMS, **json.loads(a.dims)) if a.dims else REAL_DIMS
    ok, _ = validate(root, a.fold, dims)
    print(f'{fold_dir(root, a.fold)}/{"DONE" if ok else "FAILED"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
