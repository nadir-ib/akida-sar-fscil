"""V8-C backbone validation (ADDENDUM_V8C.md section 10, V-checks). Writes <backbone>/DONE (real) or DRY_DONE (dry) only if
every check passes; otherwise <backbone>/INVALID.json with the failed checks. Prints no accuracy.
Checks: features (keys, dtypes, binary, shapes, yte counts = manifest, alias slot = copy, meta sha consistent, backend
software, chosen ceiling in grid); bit check PASS on the AKD1500 (dry: software mode); every arm and the host run have
30 repeats x cases 5s,10s, saved score matrices for K5 and K10 of every repeat with shape (n_test, 40), finite (host:
the 4 kept heads); every arm and host run used these features (features_meta_sha); chip arm F: on-chip check rows = 1,000
on every session of every repeat, predict_classes agreement 1.0, kind chip_hw (dry: chip_sw allowed); fine-tune seed and
fold seed as registered.
Run: python exp/v8c/v8c_validate.py BACKBONE_DIR [--dry]"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8
import v7_common as vc

HEADS = ('ncm', 'ncm_cont', 'binproto', 'multiproto10')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('bd'); ap.add_argument('--dry', action='store_true')
    A = ap.parse_args(argv); bd = os.path.abspath(A.bd); v8.apply(root=os.path.dirname(bd))
    if not A.dry:
        v8.verify_freeze8(script=__file__)                     # m-9: DONE is written only by frozen code
    c = v8.cfg(); R = c['dry']['repeats'] if A.dry else c['repeats']; Ks = (5, 10)
    bb = os.path.basename(bd); f, k = int(bb.split('_f')[1].split('_s')[0]), int(bb.split('_s')[1])
    fails = []

    def chk(name, ok):
        if not ok:
            fails.append(name)
        return ok
    Z = np.load(f'{bd}/feat/f_clite.npz'); meta = json.load(open(f'{bd}/feat/f_clite.json'))
    man = json.load(open(f'{os.path.dirname(bd)}/manifests/EOC_f{f}.json'))
    chk('fold seed', meta['seed'] == vc.fold_seed(f) == man['seed'])
    chk('ft seed', json.load(open(f'{bd}/B1ft/manifest.json'))['seed'] == v8.ft_seed(f, k))
    for key in ('Ftr', 'Fva', 'Fnp', 'Fnp_aug', 'Fte', 'Fte45'):
        chk(f'{key} binary uint8', Z[key].dtype == np.uint8 and Z[key].max() <= 1 and Z[key].shape[-1] == meta['dim'])
    chk('alias slot is a copy', np.array_equal(Z['Fte'], Z['Fte45']) and np.array_equal(Z['yte'], Z['yte45']))
    cnt = {cl: int((Z['yte'] == e['id']).sum()) for cl, e in man['classes'].items()}
    chk('test counts = manifest', all(cnt[cl] == len(e['test30']) for cl, e in man['classes'].items()))
    chk('backend software', meta.get('v8c_backend') == 'software' or meta.get('v8c_backend') == 'chip (fallback)')
    chk('ceil in grid', meta['ceil'] in vc.C['CEIL_GRID'])
    if meta.get('v8c_backend') == 'chip (fallback)':          # F-X: features extracted on the chip
        fr = json.load(open(f'{bd}/fx_result.json'))
        chk('F-X extraction complete on chip', fr['complete'] and (A.dry or fr['backend'].startswith('AKD1500')))
        chk('F-X assembled', os.path.exists(f'{bd}/FX_ASSEMBLED'))
    else:
        br = json.load(open(f'{bd}/bitcheck_result.json')) if os.path.exists(f'{bd}/bitcheck_result.json') else \
            json.load(open(f'{os.path.dirname(bd)}/board_out/{bb}/bitcheck_result.json'))
        chk('bitcheck PASS', br['PASS'] and (A.dry or br['backend'].startswith('AKD1500')))
    n_te = len(Z['yte'])
    fsep = c['F_sep']['status'] == 'specified'
    arms = ['F'] + list(c['host_arms']) + ((['F_sep_sw'] + (['F_sep'] if c['F_sep'].get('chip') else [])) if fsep else [])
    if fsep:
        sel = json.load(open(f'{bd}/fsep/select.json')); bs = json.load(open(f'{bd}/arms/binproto_sameW.json'))
        chk('F_sep selection on base data only', set(sel['keys_read']) <= {'Ftr', 'ytr', 'tr_az', 'Fva', 'yva', 'va_az'} and not sel['errors'])
        chk('same-W prototype W = F_sep W', bs['W'] == sel['chosen_W'] and bs['check_Wvendor_reproduces_saved_rep0'] and bs['features_meta_sha'] == meta['sha'])
        Sb = np.load(f'{bd}/arms/binproto_sameW_scores.npz')
        chk('same-W prototype scores', all(f'r{r}_K5_acq' in Sb.files and Sb[f'r{r}_K5_acq'].shape == (len(Z['yte']), 40) for r in range(R)))
        jf = json.load(open(f'{bd}/arms/F_sep_sw.json'))
        chk('F_sep_sw used the selected configuration', all(r['NPC'] == sel['chosen']['npc'] and r['W'] == sel['chosen_W'] and
            abs(r['optimizer']['learning_competition'] - sel['chosen']['lc']) < 1e-6 for r in jf['runs']))
    for arm in arms:
        j = json.load(open(f'{bd}/arms/{arm}.json')); S = np.load(f'{bd}/arms/{arm}_scores.npz')
        chk(f'{arm} features', j['config']['features_meta_sha'] == meta['sha'])
        reps = sorted({r['rep'] for r in j['runs']}); chk(f'{arm} repeats', reps == list(range(R)))
        chk(f'{arm} cases', sorted({(r['K'], r['mode']) for r in j['runs']}) == [(5, 'step'), (10, 'step')])
        for r in range(R):
            for K in Ks:
                key = f'r{r}_K{K}_acq'
                ok = key in S.files and S[key].shape == (n_te, 40) and np.all(np.isfinite(S[key]))
                if not chk(f'{arm} scores {key}', ok):
                    break
        if arm in ('F', 'F_sep'):
            hw = j['kind'] == 'chip_hw'
            chk(f'{arm} on chip', hw or A.dry)
            if hw:
                chk(f'{arm} D-19 check rows', all(r['chip_check_rows'] == [vc.C['N_CHIP_CHECK']] * len(r['sessions']) for r in j['runs']))
                chk(f'{arm} predict_classes', all(r.get('predict_classes_agree') == 1.0 for r in j['runs']))
    h = json.load(open(f'{bd}/host/host_aug.json')); S = np.load(f'{bd}/host/host_aug_scores.npz')
    chk('host features', h['config']['features_meta_sha'] == meta['sha'])
    chk('host repeats', sorted({r['rep'] for r in h['runs']}) == list(range(R)))
    for hd in HEADS:
        for r in range(R):
            for K in Ks:
                key = f'{hd}__r{r}_K{K}_acq'
                if not chk(f'host scores {key}', key in S.files and S[key].shape == (n_te, 40) and np.all(np.isfinite(S[key]))):
                    break
    if fails:
        vc.atomic_json(f'{bd}/INVALID.json', dict(failed=fails)); print(f'{bb}: INVALID ({len(fails)} checks): {fails[:5]}'); return 1
    vc.atomic_json(f'{bd}/{"DRY_DONE" if A.dry else "DONE"}', dict(checks='all passed', n_test=n_te, repeats=R))
    print(f'{bb}: valid'); return 0


if __name__ == '__main__':
    sys.exit(main())
