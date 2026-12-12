"""Addendum (b), CHIP_BEFORE_MOVE: per-fold G_f slice of the JOINT (40-type, oracle) backbone features, written in exactly
the V7 feature schema that exp/fscil_chip_v7.py and exp/host_baselines_v7.py read (keys and meta of
exp/extract_features_v7.py; base classes 0..34 in sorted name order, new classes 35..39 in G_f order, V7_SCHEMA).
Label: "oracle feature, not FSCIL, exploratory". Nothing here prints an accuracy.

Sources (all verified, never assumed):
  * Ftr/ytr/tr_az, Fva/yva/va_az: rows of the 35 base types taken from runs_v7/JOINT/feat/f_clite.npz, re-ordered into
    the fold's class-id order and relabelled. Checked: JOINT and fold manifests list the same train/val files per type in
    the same order; JOINT feature labels == JOINT arrays labels == labels/azimuths parsed from the JOINT manifest; and
    the fold's own Xtr/Xva pixel rows equal the selected JOINT Xtr/Xva pixel rows (15 deg training images only).
  * Fte/yte: JOINT Fte permuted into the fold's test_30 order (same files per type, by manifest) and relabelled; the
    resulting yte must equal the fold's frozen yte. No test pixel is read here.
  * Fte45/yte45: test_45 is NOT evaluated in this addendum. A 40-row all-zero placeholder (one row per class label
    0..39) keeps both scripts running at negligible cost; meta test45 = "not evaluated". Any test45 number in the
    outputs is meaningless by construction and must not be reported.
  * Fnp/ynp/pool_az/Fnp_aug: the fold's pool (runs_v7/EOC_f{f}/arrays.npz Xnp, manifest order) minus every file that
    is in JOINT train or JOINT val of that type (addendum rule), order preserved. Checked by name AND by pixel hash
    (no kept pool image is pixel-identical to any JOINT train/val image of the 5 new types; every dropped one is).
    --extract: on the chip through the JOINT trunk at the JOINT C-lite ceiling with the frozen code path
    (extract_features_v7.Chip / .part, v7_data.np_copies with the FOLD seed on the FULL pool, then filtered), under chip.lock.
    --standin (dry runs only): the fold-backbone features of the kept files (runs_v7/EOC_f{f}/feat/f_clite.npz rows),
    clearly labelled, written only under runs_v7_addendum/joint/dryrun/.
    No flag: plan only (checks, filtered counts, shot check) -> runs_v7_addendum/joint/plan/EOC_f{f}.json.
  * Meta: seed = vc.fold_seed(f) (shot/session/init streams follow V7), n_base 35, n_new 5,
    W_vendor = vc.vendor_w(slice Ftr) (the frozen extractor's rule, applied to this slice's Ftr).
Run: python exp/addendum_joint/build_slice.py --fold F [--extract | --standin] [--require-freeze]"""
import os, sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import extract_features_v7 as xf          # sets TF env exactly as the frozen extractor (before any TF import)
import numpy as np
import v7_common as vc
import v7_data as vd

C = vc.C
RUNS = vc.RUNS
JOINT = f'{RUNS}/JOINT'
OUT_ROOT = f'{vc.REPO}/runs_v7_addendum/joint'
DRY_ROOT = f'{OUT_ROOT}/dryrun'
PLAN_ROOT = f'{OUT_ROOT}/plan'
N_T45 = C['N_TYPES']                       # placeholder rows (one per class label)
KMAX = 10
SHOT_REPS = 30


def sha(a):
    return vc.sha_array(a)


def role_rows(m, role):
    """[(type name, file name, class id)] in the arrays.npz row order of exp/v7_data.load_roles."""
    out = []
    for c, e in vd.class_order(m):
        if role in e:
            out += [(c, n, e['id']) for n in e[role]]
    return out


def check_arrays_vs_manifest(m, z, meta_a, roles, tag, checks):
    """Labels and azimuths in arrays.npz == manifest rows (load_roles order); label/az shas == arrays.meta."""
    for role in roles:
        kx, ky, kaz = vd.ROLE_KEYS[role]
        rows = role_rows(m, role)
        y = np.array([cid - C['N_BASE'] if role == 'pool' else cid for _, _, cid in rows], np.int32)
        assert np.array_equal(z[ky], y), f'{tag} {ky} != manifest'
        assert sha(z[ky]) == meta_a['sha'][ky], f'{tag} {ky} sha != arrays.meta'
        if kaz:
            az = np.array([vc.parse_name(n)[3] for _, n, _ in rows], np.int32)
            assert np.array_equal(z[kaz], az), f'{tag} {kaz} != manifest names'
            assert sha(z[kaz]) == meta_a['sha'][kaz], f'{tag} {kaz} sha != arrays.meta'
        checks.append(f'{tag}: {ky}{"/" + kaz if kaz else ""} == manifest {role} rows ({len(rows)}) and arrays.meta sha')


def pixel_hashes(X):
    return [hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest() for x in X]


def shot_check(ynp, pool_az, seed):
    """D-13 acq sampler after filtering: distinct azimuths per class, the greedy guarantee ceil(n/3) (5 deg grid: an
    accepted azimuth blocks at most its two +-5 deg neighbours), and vc.shots_acq actually run for reps 0..29, K 1..10."""
    per = {}
    for c in sorted(set(ynp.tolist())):
        az = sorted(set(pool_az[ynp == c].tolist()))
        assert all(a % C['AZ_GRID'] == 0 for a in az), 'pool azimuth off the 5 deg grid'
        per[str(c)] = dict(n_files=int((ynp == c).sum()), n_distinct_az=len(az), greedy_guarantee=-(-len(az) // 3))
    fails = []
    for K in range(1, KMAX + 1):
        for rep in range(SHOT_REPS):
            try:
                sh = vc.shots(ynp, pool_az, seed, rep, K, 'acq')
                for c, v in sh.items():
                    a = pool_az[v]
                    assert len(v) == K and len(set(a.tolist())) == K and all(ynp[v] == c)
                    assert all(vc.circ(x, y) >= C['SHOT_MIN_GAP_DEG'] for i, x in enumerate(a) for y in a[i + 1:])
            except RuntimeError as e:
                fails.append(dict(K=K, rep=rep, err=str(e)))
    return dict(per_class=per, min_distinct_az=min(p['n_distinct_az'] for p in per.values()),
                min_greedy_guarantee=min(p['greedy_guarantee'] for p in per.values()),
                sampler_runs=f'vc.shots(acq) reps 0..{SHOT_REPS - 1} x K 1..{KMAX}', sampler_failures=fails)


def build(f, mode, require_freeze=False):
    t_wall = time.time(); checks = []
    if require_freeze:
        vc.verify_freeze(); checks.append('verify_freeze(): every frozen file (incl. extractor, v7_data, v7_common) unchanged')
    fd = f'{RUNS}/EOC_f{f}'
    mf_path, mj_path = f'{RUNS}/manifests/EOC_f{f}.json', f'{RUNS}/manifests/JOINT.json'
    mf, mj = vd.load_manifest(mf_path), vd.load_manifest(mj_path)
    ma_f, ma_j = json.load(open(f'{fd}/arrays.meta.json')), json.load(open(f'{JOINT}/arrays.meta.json'))
    fj = json.load(open(f'{JOINT}/feat/f_clite.json'))
    seed = vc.fold_seed(f)
    assert int(mf['seed']) == seed == int(ma_f['seed']) and ma_f['fold'] == f
    assert vc.sha256_file(mf_path) == ma_f['manifest_sha256'] and vc.sha256_file(mj_path) == ma_j['manifest_sha256'] \
        == fj['manifest_sha256']
    assert fj['arrays_sha256'] == ma_j['npz_sha256'] == vc.sha256_file(f'{JOINT}/arrays.npz')
    assert ma_f['npz_sha256'] == vc.sha256_file(f'{fd}/arrays.npz')
    checks.append('manifest sha == arrays.meta (fold, JOINT); JOINT feat arrays_sha256 == sha256(JOINT/arrays.npz); '
                  'fold arrays.npz sha == arrays.meta')
    cl_f = vd.class_order(mf); names = [c for c, _ in cl_f]
    base, new = names[:C['N_BASE']], names[C['N_BASE']:]
    assert base == sorted(base) == ma_f['base_types'] and new == mf['new_types'] == ma_f['new_types'] \
        == mj['fold_slices'][str(f)]['new_types'] and len(new) == C['N_NEW']
    jid = {c: e['id'] for c, e in mj['classes'].items()}
    assert [c for c, _ in vd.class_order(mj)] == sorted(jid) == fj['base_types']
    assert [jid[c] for c in new] == mj['fold_slices'][str(f)]['new_ids']
    checks.append('class order: base 0..34 sorted names, new 35..39 = G_f order (fold manifest, arrays.meta, JOINT fold_slices)')
    j2f = np.full(C['N_TYPES'], -1, np.int32)
    for i, c in enumerate(names):
        j2f[jid[c]] = i

    zj, zf = np.load(f'{JOINT}/arrays.npz'), np.load(f'{fd}/arrays.npz')
    Zj = dict(np.load(f'{JOINT}/feat/f_clite.npz'))
    check_arrays_vs_manifest(mj, zj, ma_j, ('train', 'val'), 'JOINT arrays', checks)
    check_arrays_vs_manifest(mf, zf, ma_f, ('train', 'val', 'pool'), f'fold {f} arrays', checks)
    for k in ('ytr', 'tr_az', 'yva', 'va_az', 'yte'):
        assert np.array_equal(Zj[k], zj[k]) and fj['sha'][k] == ma_j['sha'][k] == sha(Zj[k]), k
    for k in ('Ftr', 'Fva', 'Fte'):
        assert fj['sha'][k] == sha(Zj[k]) and Zj[k].dtype == np.uint8 and Zj[k].max() <= 1, k
    checks.append('JOINT feat labels/az == JOINT arrays (extractor maps rows 1:1); JOINT feat shas == its meta')

    out, info = {}, {}
    # ---- base train / val: JOINT rows of the 35 base types, fold class-id order, relabelled; pixel-verified
    for role, kx, kf, ky, kaz in (('train', 'Xtr', 'Ftr', 'ytr', 'tr_az'), ('val', 'Xva', 'Fva', 'yva', 'va_az')):
        for c in base:
            assert mj['classes'][c][role] == mf['classes'][c][role], f'{role} files of {c} differ'
        jrows = {(c, n): i for i, (c, n, _) in enumerate(role_rows(mj, role))}
        idx = np.array([jrows[(c, n)] for c, n, _ in role_rows(mf, role)])
        assert np.array_equal(j2f[Zj[ky][idx]], zf[ky]) and np.array_equal(Zj[kaz][idx], zf[kaz])
        Xj, Xf = zj[kx], zf[kx]
        assert np.array_equal(Xj[idx], Xf), f'{kx}: fold pixels != selected JOINT pixels'
        del Xj, Xf
        info.setdefault('row_maps', {})[f'{kf}_joint_rows_sha'] = sha(idx)
        out[kf] = Zj[kf][idx]; out[ky] = zf[ky].astype(np.int32); out[kaz] = zf[kaz].astype(np.int32)
        checks.append(f'{kf}: {len(idx)} JOINT rows; same files/order as fold manifest; fold {kx} pixels == JOINT {kx}[rows]')
    # ---- test_30: JOINT Fte permuted into the fold's order (manifest names), relabelled; no pixel read
    for c in names:
        assert mj['classes'][c]['test30'] == mf['classes'][c]['test30'], f'test30 files of {c} differ'
    jt = {(c, n): i for i, (c, n) in enumerate((c, n) for c, e in vd.class_order(mj) for n in e['test30'])}
    tidx = np.array([jt[(c, n)] for c, e in cl_f for n in e['test30']])
    out['Fte'] = Zj['Fte'][tidx]; out['yte'] = j2f[Zj['yte'][tidx]].astype(np.int32)
    yte_f = np.load(f'{fd}/feat/f_clite.npz')['yte']
    assert np.array_equal(out['yte'], yte_f) and sha(out['yte']) == ma_f['sha']['yte']
    checks.append('Fte: JOINT Fte permuted to the fold test_30 order (identical file lists per type); yte == fold frozen yte')
    # ---- test_45 placeholder (not evaluated)
    out['Fte45'] = np.zeros((N_T45, out['Ftr'].shape[1]), np.uint8); out['yte45'] = np.arange(N_T45, dtype=np.int32)
    # ---- new-type pool, filtered
    prow = role_rows(mf, 'pool')
    drop = np.array([n in set(mj['classes'][c]['train']) | set(mj['classes'][c]['val']) for c, n, _ in prow])
    keep = np.where(~drop)[0]
    Xnp = zf['Xnp']
    hj = {}; Xjt, Xjv = zj['Xtr'], zj['Xva']; rjt, rjv = role_rows(mj, 'train'), role_rows(mj, 'val')
    for c in new:
        lo = [i for i, (cc, _, _) in enumerate(rjt) if cc == c]
        lv = [i for i, (cc, _, _) in enumerate(rjv) if cc == c]
        hj[c] = set(pixel_hashes(Xjt[lo])) | set(pixel_hashes(Xjv[lv]))
    del Xjt, Xjv
    hp = pixel_hashes(Xnp)
    pix_in = np.array([hp[i] in hj[c] for i, (c, _, _) in enumerate(prow)])
    assert np.array_equal(pix_in, drop), 'name rule and pixel rule disagree on the pool filter'
    checks.append('pool filter: name rule == pixel-hash rule (dropped files are pixel-identical to JOINT train/val; kept are not)')
    Xn = np.ascontiguousarray(Xnp[keep]); ynp = zf['ynp'][keep].astype(np.int32); pool_az = zf['pool_az'][keep].astype(np.int32)
    in_tr = np.array([n in set(mj['classes'][c]['train']) for c, n, _ in prow])
    info['pool_filter'] = dict(rule='drop pool files in JOINT train or JOINT val of the same type; order preserved',
                               n_pool=int(len(prow)), n_dropped=int(drop.sum()), n_dropped_train=int(in_tr.sum()),
                               n_dropped_val=int((drop & ~in_tr).sum()), n_kept=int(len(keep)),
                               per_class={new[c]: dict(local=c, id=C['N_BASE'] + c, kept=int((ynp == c).sum()),
                                                       dropped=int((zf['ynp'][drop] == c).sum())) for c in range(C['N_NEW'])},
                               kept_idx_sha=sha(keep), Xnp_filtered_sha=sha(Xn))
    info['shot_check'] = shot_check(ynp, pool_az, seed)
    assert not info['shot_check']['sampler_failures'], info['shot_check']['sampler_failures']
    model = f'{JOINT}/B1ft'; model_sha = vc.sha256_file(f'{model}/model_quant_trunk.h5')
    ch = json.load(open(f'{JOINT}/occ/clite_choice.json'))
    assert ch['model_sha256'] == model_sha == fj['model_sha256'] and float(ch['chosen_ceil']) == float(fj['ceil'])
    ceil = float(ch['chosen_ceil'])
    common = dict(fold=f, seed=seed, base_types=base, new_types=new)

    if mode == 'plan':
        os.makedirs(PLAN_ROOT, exist_ok=True); p = f'{PLAN_ROOT}/EOC_f{f}.json'
        vc.atomic_json(p, dict(**common, kind='joint_slice_plan', checks=checks, W_vendor_slice=vc.vendor_w(out['Ftr']),
                               ceil=ceil, n_chip_images=int(len(keep) * (1 + C['N_COPIES'])), **info))
        vc.write_meta(p, __file__, sys.argv, time.time() - t_wall); print(f'plan written: {p}', flush=True); return p

    root = DRY_ROOT if mode == 'standin' else OUT_ROOT
    out_dir = f'{root}/EOC_f{f}/feat'; os.makedirs(out_dir, exist_ok=True); outp = f'{out_dir}/f_clite.npz'
    chipinfo = dict(passes=None, ms_per_img=None, n_chip_images=0, akida=None)
    if mode == 'standin':
        zs = np.load(f'{fd}/feat/f_clite.npz')
        assert np.array_equal(zs['ynp'], zf['ynp']) and np.array_equal(zs['pool_az'], zf['pool_az'])
        Fnp, Fnp_aug = zs['Fnp'][keep], zs['Fnp_aug'][keep]
        standin = (f'STAND-IN, NOT JOINT: Fnp/Fnp_aug are the fold-{f} backbone features of the kept pool files '
                   f'(runs_v7/EOC_f{f}/feat/f_clite.npz rows kept_idx; copies drawn over the unfiltered pool). '
                   'The filtered files have no JOINT features (they were never in JOINT train/val). Dry run only.')
    else:
        lock = vc.chip_lock()                       # released only after the device
        chip = None
        try:
            chip = xf.Chip(model, ceil)
            k1 = hashlib.sha256(f'{model_sha}|{chip.ceil}|{sha(Xn)}|Fnp'.encode()).hexdigest()
            Fnp = xf.part(out_dir, 'Fnp', k1, lambda: chip(Xn))
            # copies drawn over the FULL fold pool (frozen V7 shifts), then filtered: each kept image gets the V7 fold's shifts
            Xc = np.ascontiguousarray(vd.np_copies(Xnp, seed)[keep])
            k2 = hashlib.sha256(f'{model_sha}|{chip.ceil}|{sha(Xn)}|Fnp_aug_fullpool|{seed}'.encode()).hexdigest()
            Fnp_aug = xf.part(out_dir, 'Fnp_aug', k2, lambda: chip(Xc.reshape(-1, *Xn.shape[1:])))\
                .reshape(len(Xn), C['N_COPIES'], -1)
            chipinfo = dict(passes=chip.passes, ms_per_img=round(1000 * chip.t / max(chip.n, 1), 2), n_chip_images=chip.n,
                            akida=__import__('akida').__version__)
        finally:
            if chip is not None:
                chip.close()
            lock.close()
        standin = None
    assert Fnp.shape == (len(keep), out['Ftr'].shape[1]) and Fnp_aug.shape == (len(keep), C['N_COPIES'], out['Ftr'].shape[1])
    assert Fnp.dtype == np.uint8 and Fnp_aug.dtype == np.uint8 and Fnp.max() <= 1 and Fnp_aug.max() <= 1
    res = {}                                   # extractor key order: features, then Fnp_aug, then labels
    for k in ('Ftr', 'Fva'):
        res[k] = out[k]
    res['Fnp'] = Fnp; res['Fte'] = out['Fte']; res['Fte45'] = out['Fte45']; res['Fnp_aug'] = Fnp_aug
    for k in ('ytr', 'tr_az', 'yva', 'va_az'):
        res[k] = out[k]
    res['ynp'] = ynp; res['pool_az'] = pool_az; res['yte'] = out['yte']; res['yte45'] = out['yte45']
    vc.atomic_npz(outp, **res)
    W = vc.vendor_w(res['Ftr'])
    meta = dict(fold=f, kind='joint_slice' if mode == 'extract' else 'joint_slice_STANDIN', seed=seed,
                n_base=C['N_BASE'], n_new=C['N_NEW'], dim=int(res['Ftr'].shape[1]), ceil=ceil, W_vendor=W,
                base_types=base, new_types=new, passes=chipinfo['passes'], sha={k: sha(v) for k, v in res.items()},
                occupancy_train=float(res['Ftr'].mean()), model=model, model_sha256=model_sha,
                clite=f'{JOINT}/occ/clite_choice.json', arrays_sha256=ma_f['npz_sha256'], manifest=mf_path,
                manifest_files_sha=mf['files_sha'], manifest_sha256=ma_f['manifest_sha256'], clite_chosen_ceil=ceil,
                freeze_sha256=vc.sha256_file(vc.FREEZE_FILE) if require_freeze else None,
                ms_per_img=chipinfo['ms_per_img'], n_chip_images=chipinfo['n_chip_images'], akida=chipinfo['akida'],
                label='oracle feature, not FSCIL, exploratory (addendum b, CHIP_BEFORE_MOVE)',
                standin=standin, test45='not evaluated',
                test45_placeholder=f'Fte45 = {N_T45} all-zero rows, yte45 = 0..{N_T45 - 1}; any test45 output is meaningless',
                W_rule='vc.vendor_w(Ftr) = floor(1.2 * median active bits per row) on THIS slice\'s 35-type Ftr '
                       '(frozen extractor rule; the JOINT file\'s own W_vendor is over 40 types and is not used)',
                W_vendor_joint_40=int(fj['W_vendor']), W_vendor_fold_frozen=int(json.load(open(f'{fd}/feat/f_clite.json'))['W_vendor']),
                joint_features=dict(path=f'{JOINT}/feat/f_clite.npz', sha=fj['sha'], arrays_sha256=fj['arrays_sha256'],
                                    manifest_sha256=fj['manifest_sha256']),
                row_maps={**info.pop('row_maps'), 'Fte_joint_rows_sha': sha(tidx)},
                checks=checks, **info)
    vc.atomic_json(outp[:-4] + '.json', meta)
    vc.write_meta(outp, __file__, sys.argv, time.time() - t_wall)
    for k in ('Fnp', 'Fnp_aug'):
        p = f'{out_dir}/.part_{k}.npz'
        if os.path.exists(p):
            os.unlink(p)
    print(f'slice written: {outp} ({mode})', flush=True)
    return outp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, required=True, choices=range(C['N_FOLDS']))
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--extract', action='store_true', help='chip extraction of the filtered pool (real run)')
    g.add_argument('--standin', action='store_true', help='dry run: fold-backbone pool features, under dryrun/ only')
    ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv)
    build(A.fold, 'extract' if A.extract else ('standin' if A.standin else 'plan'), A.require_freeze)
    return 0


if __name__ == '__main__':
    sys.exit(main())
