"""V8-C prep, exposure audit, step 3 (names + saved hashes/thumbnails only; no image, model, score or prediction read).
Inputs:
  work/universe_hashes.npz  (hash_universe.py: every civilian ATRNet-STAR image; sha1 of uint8 pixels, 32x32 thumbnails)
  work/name_lists.json      (scan_name_lists.py: every repo artefact that lists image names)
  exp/novel_data.py rule    (V5 new-class pools are not saved anywhere; re-derived from names with the V5 rng, EOC and SOC)
Outputs: docs/paper/evidence/v8c_prep/exposure_audit.json
Tiers of exposure (an image is 'exposed' in a tier if it is in any listed source of that tier):
  RUN   = images actually loaded by a run (run manifests of V4/V5/V6/V7, the V6 B2 pretraining manifests, V7 addenda
          manifests, re-derived V5 pools). This is the tier that matters for 'never read'.
  LIST  = RUN plus any artefact that merely lists names (evidence JSONs, logs, name-only feasibility/census scripts).
Run: python3 -P exposure_audit.py"""
import os, re, json, sys, collections, time
import numpy as np

R = '/home/umut/DEV/Radar-Classification'
ROOT = f'{R}/data_atrnet/extracted'
OUT = f'{R}/docs/paper/evidence/v8c_prep'
W = f'{OUT}/work'


# ------------------------------------------------------------------ sources
def classify(p):
    """Family label for a scanned artefact path; second item True if the artefact is a record of images a run loaded."""
    rules = [
        (r'^runs_v7/manifests/EOC_f\d\.json$', 'V7 fold manifests', True),
        (r'^runs_v7/manifests/JOINT\.json$', 'V7 JOINT manifest', True),
        (r'^runs_v7/EOC_f\d/.*manifest.*\.json$', 'V7 per-fold run records', True),
        (r'^runs_v7/JOINT/', 'V7 JOINT run records', True),
        (r'^runs_v7/tmp/', 'V7 tmp (tests / g1 stats copies)', True),
        (r'^runs_v7/', 'V7 other run files', True),
        (r'^runs_v7_addendum/joint/', 'V7-J joint addendum', True),
        (r'^runs_v7_addendum/replay/', 'V7 replay addendum', True),
        (r'^runs_v7_addendum', 'V7 other addenda', True),
        (r'^runs_v6/atr/EOC_f\d/', 'V6 EOC folds', True),
        (r'^runs_v6/atr/SOC_f\d/', 'V6 SOC folds', True),
        (r'^runs_v6/B2', 'V6 B2 pretraining (atrnet_pretrain.py)', True),
        (r'^runs_v6/', 'V6 other', True),
        (r'^runs_atrnet/ATR_EOC_s\d/', 'V4 EOC', True),
        (r'^runs_atrnet/ATR_SOC_s\d/', 'V4 SOC', True),
        (r'^runs_atrnet/', 'V4 other', True),
        (r'^runs_reanalysis_A/', 'reanalysis A (V6 arrays)', True),
        (r'^runs', 'other runs*', True),
        (r'^exp/runs_v7/', 'exp/runs_v7 tmp', True),
        (r'^docs/paper/evidence/', 'evidence files (listing)', False),
        (r'^exp/', 'exp scripts/files (listing)', False),
        (r'^docs/', 'docs (listing)', False),
    ]
    for rx, lab, run in rules:
        if re.search(rx, p):
            return lab, run
    return 'other (listing)', False


def v5_pools():
    """exp/novel_data.load_atrnet re-derived by name for both settings (V5 ran EOC s1..5 and SOC s1..5, see
    docs/paper/evidence/atrnet_novel). Same class order, same rng [0, 5005, split, setting], same draw order."""
    lst = lambda d: sorted(os.listdir(d))
    soc = set(lst(f'{ROOT}/SOC_40classes/train')) & set(lst(f'{ROOT}/SOC_40classes/test'))
    eoc = set(lst(f'{ROOT}/EOC_depression/train')) & set(lst(f'{ROOT}/EOC_depression/test_30'))
    cls = sorted(soc & eoc); perm = np.random.default_rng(2026).permutation(len(cls)); cls = [cls[i] for i in perm]
    out = {}
    for setting, (sub, trd, ted) in {'EOC': ('EOC_depression', 'train', 'test_30'), 'SOC': ('SOC_40classes', 'train', 'test')}.items():
        S = set()
        for s in range(1, 6):
            known = json.load(open(f'{R}/runs_atrnet/ATR_{setting}_s{s}/manifest.json'))['config']['known']
            assert cls[s * 5:(s + 1) * 5] == known, (setting, s)
            UN = cls[30:35] if s % 2 == 1 else cls[35:40]
            rng = np.random.default_rng([0, 5005, s, 0 if setting == 'EOC' else 1])
            for c in UN:
                for d, n in ((trd, 200), (ted, 400)):
                    f = sorted(x for x in os.listdir(f'{ROOT}/{sub}/{d}/{c}') if x.endswith('.tif'))
                    S |= {f[j] for j in rng.choice(len(f), min(n, len(f)), replace=False)}
        out[f'V5 {setting} (re-derived)'] = S
    return out


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    U = np.load(f'{W}/universe_hashes.npz')
    names = U['names']; cls = U['cls']; dep = U['dep'].astype(int)
    N = len(names); idx = {n: i for i, n in enumerate(names)}
    types = sorted(set(cls.tolist()))
    az = np.array([int(n.split('_')[3]) for n in names]); bp = np.array(['_'.join(n.split('_')[:2]) for n in names])
    # exact duplicates in the whole universe
    hcount = collections.Counter(U['sha1_px'].tolist())
    n_dup_groups = sum(1 for v in hcount.values() if v > 1)

    L = json.load(open(f'{W}/name_lists.json'))
    fam_names = collections.defaultdict(set); fam_run = {}; fam_files = collections.defaultdict(list); unknown = set()
    synthetic = []
    for p, nm in L.items():
        if p.startswith('docs/paper/evidence/v8c_prep'):
            continue
        lab, run = classify(p)
        good = {n for n in nm if n in idx}
        if len(good) < 0.5 * len(nm):
            # synthetic test trees (exp/v7_tests/synth_atr.py) use random 6-digit ids in the real name format; an
            # artefact whose names are mostly not real is synthetic, and its few chance collisions are not exposure
            synthetic.append(dict(path=p, n_names=len(nm), n_real_collisions=len(good))); continue
        unknown |= set(nm) - good
        fam_names[lab] |= good; fam_run[lab] = run; fam_files[lab].append(p)
    for lab, S in v5_pools().items():
        fam_names[lab] |= S; fam_run[lab] = True; fam_files[lab].append('re-derived from exp/novel_data.py')

    def mask(S):
        m = np.zeros(N, bool); m[[idx[n] for n in S]] = True; return m

    run_mask = np.zeros(N, bool); list_mask = np.zeros(N, bool); fam_masks = {}
    for lab, S in fam_names.items():
        m = mask(S); fam_masks[lab] = m; list_mask |= m
        if fam_run[lab]:
            run_mask |= m
    # V7 alone, V7 test30 alone
    v7 = {}
    for f in range(8):
        m = json.load(open(f'{R}/runs_v7/manifests/EOC_f{f}.json'))
        for c, e in m['classes'].items():
            for r in ('train', 'val', 'pool', 'test30', 'test45'):
                v7.setdefault(r, set()).update(e.get(r, []))
    v7m = {r: mask(S) for r, S in v7.items()}
    v7_any = np.any(np.stack(list(v7m.values())), 0)
    prior_run = np.zeros(N, bool)
    for lab, m in fam_masks.items():
        if fam_run[lab] and not lab.startswith('V7'):
            prior_run |= m

    fam_summary = {lab: dict(run_record=fam_run[lab], n_artefacts=len(fam_files[lab]), artefacts=sorted(fam_files[lab])[:12],
                             n_names=int(fam_masks[lab].sum()),
                             by_dep={str(d): int((fam_masks[lab] & (dep == d)).sum()) for d in (15, 30, 45, 60)})
                   for lab in sorted(fam_names)}

    # ---------------------------------------------- near-duplicate screen (thumbnail Pearson r, within type, all deps)
    T = U['thumb'].astype(np.float32).reshape(N, -1)
    T = (T - T.mean(1, keepdims=True)); T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-6)
    maxr_exp30 = np.full(N, np.nan, np.float32); maxr_exp15 = np.full(N, np.nan, np.float32)
    maxr_exp_samekey = np.full(N, np.nan, np.float32)
    ref_maxr = []                         # reference: max r of each exposed 30-deg image vs the other exposed 30-deg images
    for c in types:
        ii = np.where(cls == c)[0]
        Tc = T[ii]; G = Tc @ Tc.T; np.fill_diagonal(G, -2)
        e30 = run_mask[ii] & (dep[ii] == 30); e15 = run_mask[ii] & (dep[ii] == 15)
        cand = ~run_mask[ii] & (dep[ii] == 30)
        for j in np.where(cand)[0]:
            maxr_exp30[ii[j]] = G[j, e30].max() if e30.any() else np.nan
            maxr_exp15[ii[j]] = G[j, e15].max() if e15.any() else np.nan
            sk = e30 & (az[ii] == az[ii[j]])
            maxr_exp_samekey[ii[j]] = G[j, sk].max() if sk.any() else np.nan
        for j in np.where(e30)[0][:400]:
            o = e30.copy(); o[j] = False
            ref_maxr.append(G[j, o].max())
    ref_maxr = np.array(ref_maxr)

    # ---------------------------------------------- per-type counts
    rows = {}
    for c in types:
        t = cls == c
        d30 = t & (dep == 30); d15 = t & (dep == 15)
        f30 = d30 & ~run_mask; f30L = d30 & ~list_mask; f15 = d15 & ~run_mask; f15L = d15 & ~list_mask
        exp_keys30 = {(a, b) for a, b in zip(az[d30 & run_mask], bp[d30 & run_mask])}
        exp_az30 = set(az[d30 & run_mask].tolist())
        fresh_az30 = set(az[f30].tolist())
        f30_newaz = f30 & ~np.isin(az, list(exp_az30))
        rows[c] = dict(
            n30=int(d30.sum()), v7_test30=int((d30 & v7m['test30']).sum()),
            exposed30_run=int((d30 & run_mask).sum()), exposed30_run_prior_to_v7=int((d30 & prior_run).sum()),
            fresh30_run=int(f30.sum()), fresh30_list=int(f30L.sum()),
            fresh30_unread_by_v7_only=int((d30 & ~v7_any).sum()),
            fresh30_n_az=len(fresh_az30), fresh30_az_not_in_exposed30=int(f30_newaz.sum()),
            fresh30_maxr_exp30_ge_0p95=int(np.sum(maxr_exp30[f30] >= 0.95)),
            fresh30_maxr_exp30_ge_0p90=int(np.sum(maxr_exp30[f30] >= 0.90)),
            fresh30_maxr_exp15_ge_0p95=int(np.sum(maxr_exp15[f30] >= 0.95)),
            fresh30_maxr_exp30_median=float(np.nanmedian(maxr_exp30[f30])) if f30.any() else None,
            n15=int(d15.sum()), v7_15_used=int((d15 & (v7m['train'] | v7m['val'] | v7m['pool'])).sum()),
            exposed15_run=int((d15 & run_mask).sum()), fresh15_run=int(f15.sum()), fresh15_list=int(f15L.sum()),
            fresh15_unread_by_v7_only=int((d15 & ~v7_any).sum()),
            fresh15_n_az=len(set(az[f15].tolist())))
    tot = {k: int(sum(r[k] for r in rows.values())) for k in rows[types[0]] if isinstance(rows[types[0]][k], int)}
    mins = {k: int(min(r[k] for r in rows.values())) for k in tot}
    meds = {k: float(np.median([r[k] for r in rows.values()])) for k in tot}

    # whole-universe exposure by depression
    by_dep = {str(d): dict(n=int((dep == d).sum()), exposed_run=int((run_mask & (dep == d)).sum()),
                           exposed_list=int((list_mask & (dep == d)).sum()), exposed_v7=int((v7_any & (dep == d)).sum()),
                           exposed_prior_run=int((prior_run & (dep == d)).sum()))
              for d in (15, 30, 45, 60)}
    # test_60 / test_45 provenance (EOC_depression test_60 never in pretraining?)
    t60_fams = {lab: int((m & (dep == 60)).sum()) for lab, m in fam_masks.items() if (m & (dep == 60)).any()}
    t45_fams = {lab: int((m & (dep == 45)).sum()) for lab, m in fam_masks.items() if (m & (dep == 45)).any()}

    nd = dict(method='32x32 BOX thumbnails of the uint8 image, z-scored; Pearson r within type; candidates = 30-deg images '
                     'not in tier RUN; compared with every RUN-exposed 30-deg image and 15-deg image of the same type',
              reference_maxr_exposed30_vs_exposed30=dict(n=int(len(ref_maxr)), median=float(np.median(ref_maxr)),
                                                         p95=float(np.percentile(ref_maxr, 95)), p99=float(np.percentile(ref_maxr, 99)),
                                                         max=float(ref_maxr.max())),
              fresh30_maxr_exp30=dict(median=float(np.nanmedian(maxr_exp30[~run_mask & (dep == 30)])),
                                      p95=float(np.nanpercentile(maxr_exp30[~run_mask & (dep == 30)], 95)),
                                      p99=float(np.nanpercentile(maxr_exp30[~run_mask & (dep == 30)], 99)),
                                      max=float(np.nanmax(maxr_exp30[~run_mask & (dep == 30)]))),
              fresh30_maxr_exp30_same_azimuth=dict(median=float(np.nanmedian(maxr_exp_samekey[~run_mask & (dep == 30)])),
                                                   n_with_same_az_exposed=int(np.sum(~np.isnan(maxr_exp_samekey[~run_mask & (dep == 30)])))),
              fresh30_maxr_exp15=dict(median=float(np.nanmedian(maxr_exp15[~run_mask & (dep == 30)])),
                                      p99=float(np.nanpercentile(maxr_exp15[~run_mask & (dep == 30)], 99)),
                                      max=float(np.nanmax(maxr_exp15[~run_mask & (dep == 30)]))))

    # ---------------------------------------------- tier V7U: 30-deg images never read by V7 (incl. JOINT, addenda)
    v7_all = np.zeros(N, bool)
    for lab, m in fam_masks.items():
        if fam_run[lab] and lab.startswith('V7'):
            v7_all |= m
    v7_15 = v7_all & (dep == 15); v7_30 = v7_all & (dep == 30)
    cand_u = ~v7_all & (dep == 30)
    who = {}
    for lab, m in sorted(fam_masks.items()):
        if fam_run[lab] and not lab.startswith('V7'):
            who[lab] = int((m & cand_u).sum())
    # role of the earlier read: EOC-family runs read 30-deg images only as test; SOC-family runs drew from SOC_40 train
    # (training) and SOC_40 test (test), both of which contain 30-deg images
    soc_tr = set(); soc_te = set(); eoc_te = set()
    for p_, nm in L.items():
        lab, run = classify(p_)
        if not run:
            continue
        if lab in ('V4 SOC', 'V6 SOC folds') and p_.endswith('manifest.json'):
            for c_, u in json.load(open(f'{R}/{p_}'))['files'].items():
                for role in ('train', 'val', 'pool'):
                    soc_tr |= set(u.get(role, []))
                soc_te |= set(u['test'])
        if lab in ('V4 EOC', 'V6 EOC folds') and p_.endswith('manifest.json'):
            for c_, u in json.load(open(f'{R}/{p_}'))['files'].items():
                eoc_te |= set(u['test'])
    m_soc_tr = mask(soc_tr & set(idx)); m_soc_te = mask(soc_te & set(idx)); m_eoc_te = mask(eoc_te & set(idx))
    m_v5e = fam_masks['V5 EOC (re-derived)']; m_v5s = fam_masks['V5 SOC (re-derived)']
    role_u = dict(n=int(cand_u.sum()),
                  read_as_EOC_test_V4_V6=int((cand_u & m_eoc_te).sum()), read_as_EOC_new_class_test_V5=int((cand_u & m_v5e).sum()),
                  read_in_SOC_training_roles_V4_V6=int((cand_u & m_soc_tr).sum()), read_as_SOC_test_V4_V6=int((cand_u & m_soc_te).sum()),
                  read_in_V5_SOC=int((cand_u & m_v5s).sum()),
                  not_in_V4_V6_SOC_training_roles_nor_V5_SOC=int((cand_u & ~m_soc_tr & ~m_v5s).sum()),
                  never_read_by_any_run=int((cand_u & ~run_mask).sum()))
    # near duplicates of V7-unread 30-deg candidates vs V7-read 30-deg test images and vs ALL 15-deg images (a V8-C
    # fine-tune may draw any 15-deg image), same type; and acquisition siblings (same type, azimuth, band, pol in V7 test30)
    mu30 = np.full(N, np.nan, np.float32); mu15 = np.full(N, np.nan, np.float32); ref_u = []
    key = np.array([f'{c_}|{a_}|{b_}' for c_, a_, b_ in zip(cls, az, bp)])
    v7keys = set(key[v7_30].tolist()); v7az = set(zip(cls[v7_30].tolist(), az[v7_30].tolist()))
    for c in types:
        ii = np.where(cls == c)[0]; Tc = T[ii]; G = Tc @ Tc.T; np.fill_diagonal(G, -2)
        e30 = v7_30[ii]; a15 = dep[ii] == 15; cu = cand_u[ii]
        if cu.any():
            mu30[ii[cu]] = G[np.ix_(cu, e30)].max(1); mu15[ii[cu]] = G[np.ix_(cu, a15)].max(1)
        e = np.where(e30)[0]
        Ge = G[np.ix_(e, e)]; ref_u += Ge.max(1).tolist()
    ref_u = np.array(ref_u)
    sib_same_key = np.array([k in v7keys for k in key]) & cand_u
    sib_same_az = np.array([(c_, a_) in v7az for c_, a_ in zip(cls.tolist(), az.tolist())]) & cand_u
    q = lambda a: dict(median=float(np.nanmedian(a)), p95=float(np.nanpercentile(a, 95)), p99=float(np.nanpercentile(a, 99)),
                       max=float(np.nanmax(a)))
    thr = float(np.percentile(ref_u, 99))
    tier_u = dict(
        definition='30-deg EOC_depression images never listed by any V7 run artefact (fold manifests, JOINT, tmp copies, addenda)',
        earlier_reads=who, earlier_roles=role_u,
        near_dup=dict(reference_maxr_v7test30_vs_v7test30=q(ref_u), cand_maxr_vs_v7test30=q(mu30[cand_u]),
                      cand_maxr_vs_all15=q(mu15[cand_u]),
                      n_cand_above_ref_p99=int(np.sum(mu30[cand_u] > thr)), ref_p99=thr,
                      n_cand_maxr_ge_0p95=int(np.sum(mu30[cand_u] >= 0.95)), n_cand_maxr15_ge_0p95=int(np.sum(mu15[cand_u] >= 0.95))),
        siblings=dict(n_cand_with_same_type_az_band_pol_in_v7test30=int(sib_same_key.sum()),
                      n_cand_with_same_type_az_in_v7test30=int(sib_same_az.sum()), n_cand=int(cand_u.sum())),
        per_type={c: dict(n=int((cand_u & (cls == c)).sum()),
                          no_sibling_key=int((cand_u & (cls == c) & ~sib_same_key).sum()),
                          az_not_in_v7test30=int((cand_u & (cls == c) & ~sib_same_az).sum()))
                  for c in types})
    # other depressions, per type (alternative test pools)
    other_dep = {}
    for d_ in (45, 60):
        other_dep[str(d_)] = {c: dict(n=int(((cls == c) & (dep == d_)).sum()),
                                      never_read_by_any_run=int(((cls == c) & (dep == d_) & ~run_mask).sum()),
                                      unread_by_v7=int(((cls == c) & (dep == d_) & ~v7_all).sum())) for c in types}
        tot_ = {k: int(sum(v[k] for v in other_dep[str(d_)].values())) for k in ('n', 'never_read_by_any_run', 'unread_by_v7')}
        mn_ = {k: int(min(v[k] for v in other_dep[str(d_)].values())) for k in ('n', 'never_read_by_any_run', 'unread_by_v7')}
        other_dep[str(d_)] = dict(totals=tot_, min_over_types=mn_, per_type=other_dep[str(d_)])

    res = dict(
        label='V8-C prep exposure audit (read-only; names, pixel hashes and thumbnails; no model, score or prediction read)',
        universe=dict(n_images=N, n_types=len(types), by_dep={str(d): int((dep == d).sum()) for d in (15, 30, 45, 60)},
                      exact_pixel_duplicate_groups=n_dup_groups,
                      other_splits=json.load(open(f'{W}/othersplit_check.json'))['other_splits']),
        names_in_artefacts_not_in_universe=sorted(unknown)[:50], n_names_not_in_universe=len(unknown),
        synthetic_artefacts_skipped=dict(n=len(synthetic), n_real_collisions_total=sum(s['n_real_collisions'] for s in synthetic),
                                         examples=synthetic[:10]),
        sources=fam_summary, exposure_by_dep=by_dep, test60_listed_by=t60_fams, test45_listed_by=t45_fams,
        near_duplicates=nd, tier_v7_unread_30=tier_u, other_depressions=other_dep, per_type=rows, totals=tot, min_over_types=mins, median_over_types=meds,
        wall_s=round(time.time() - t0, 1))
    # compact candidate lists (names only) and a repo-sized hash table
    nd_flag = (mu30 > thr) & cand_u
    cl = dict(note='Names only. 30-deg tier V7U = never read by V7; flags: never_read_by_any_run, near_dup (max thumbnail r with a '
                   'V7 test30 image of the same type above the V7 test30 self-reference p99 = %.4f), sibling (same type, azimuth, '
                   'band and polarisation as a V7 test30 image).' % thr, per_type={})
    for c in types:
        t = cls == c
        cl['per_type'][c] = dict(
            test30_v7_unread=[dict(name=str(names[i]), never_read_by_any_run=bool(~run_mask[i]), near_dup=bool(nd_flag[i]),
                                   sibling=bool(sib_same_key[i])) for i in np.where(t & cand_u)[0]],
            shots15_v7_unread=sorted(names[t & (dep == 15) & ~v7_all].tolist()),
            shots15_never_read_by_any_run=sorted(names[t & (dep == 15) & ~run_mask].tolist()),
            test60_never_read_by_any_run=sorted(names[t & (dep == 60) & ~run_mask].tolist()),
            test45_never_read_by_any_run=sorted(names[t & (dep == 45) & ~run_mask].tolist()))
    json.dump(cl, open(f'{OUT}/candidate_lists.json', 'w'))
    res['tier_v7_unread_30']['n_near_dup_flagged'] = int(nd_flag.sum())
    res['tier_v7_unread_30']['per_type_after_near_dup_exclusion'] = {c: int((cand_u & ~nd_flag & (cls == c)).sum()) for c in types}
    np.savez_compressed(f'{OUT}/universe_sha1.npz', names=names, cls=cls, dep=dep, sha1_px=U['sha1_px'])
    json.dump(res, open(f'{OUT}/exposure_audit.json', 'w'), indent=1)
    np.savez_compressed(f'{W}/fresh_masks.npz', names=names, run_mask=run_mask, list_mask=list_mask, v7_any=v7_any,
                        prior_run=prior_run, maxr_exp30=maxr_exp30, maxr_exp15=maxr_exp15)
    print(json.dumps(dict(by_dep=by_dep, totals=tot, mins=mins), indent=1))


if __name__ == '__main__':
    main()
