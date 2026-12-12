"""V8-C confirmatory analysis (ADDENDUM_V8C.md sections 6-8). Host only; reads saved score matrices and labels only.
Unit = fold (n = 8); fold value = mean over its valid backbones (2 fine-tune seeds) of the mean over 30 repeats.
Test images are weighted equally per type within the base group and within the new group (w = 1/n_type); every frontier
readout uses wfrontier(), the weighted generalisation of v7_posthoc.exact_frontier (identical for equal weights; checked
by v8c_selftest.py). AUSUC = v7_posthoc.ausuc (x100), levels/new_at_exact = v7_posthoc (unchanged).
Registered readouts (K = 5, step, acquisition shots, augmented presentation, final session):
  H6            chip F new-class accuracy at its own default base minus binary NCM's on its exact frontier at that base.
  H1            AUSUC(chip F) - AUSUC(binary NCM).
  H3            new-class accuracy at the common base (lowest default base among the 7 chain members, per repeat):
                F_sw minus binary prototype.
  H7            AUSUC(F_sep_sw) - AUSUC(binary prototype with the same W) (branch B; F_sep re-selected per backbone by
                the P3-1 procedure, software only); descriptive (repeats H3's comparison; config F_sep.in_family = false).
  Holm family {H6, H1, H3}: one-sided corrected t (rho0 = 0.125, df = n - 1), familywise alpha = 0.025.
Descriptive: H2 (AUSUC binary - continuous NCM, TOST +-0.5), H4 (AUSUC chip - F_sw, TOST +-0.3), H5 (K = 10 gate and
theta_new region with the V7 map), chip - NCM and F_sw - NCM and prototype - NCM at the common base, within-new, the
81-point grid version of H6, image-weighted (unweighted) versions of H1/H3/H6, per-seed values, rho grid.
Run: python exp/v8c/v8c_analysis.py [--root R] [--dry] --out JSON"""
import os, sys, json, math, argparse, warnings, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy import stats
import v8c_common as v8
vc = v8.apply()
import v7_posthoc as vp
import v7_aggregate as va

NB = 35; CH = 2.5
FAMILY_ALPHA = 0.025
CHAIN = [('cont_ncm', 'host', 'ncm_cont'), ('ncm', 'host', 'ncm'), ('binproto', 'host', 'binproto'),
         ('multiproto10', 'host', 'multiproto10'), ('F1_sw', 'arms', 'F1_sw'), ('F_sw', 'arms', 'F_sw'), ('F', 'arms', 'F')]


def wfrontier(S, y, w, nb=NB):
    """Weighted exact frontier: v7_posthoc.exact_frontier with every row's credit multiplied by w and the group totals
    normalised by the group's weight sum. Returns (beta, base %, new %)."""
    S = np.asarray(S, np.float64); y = np.asarray(y); w = np.asarray(w, float); n = len(y); idx = np.arange(n); isb = y < nb
    Sb, Sn = S[:, :nb], S[:, nb:]; mb, mn = Sb.max(1), Sn.max(1)
    kb = (Sb == mb[:, None]).sum(1); kn = (Sn == mn[:, None]).sum(1); sy = S[idx, y]
    okb = isb & (sy == mb); okn = (~isb) & (sy == mn)
    cb_open = np.where(okb, w / kb, 0.0); cb_tie = np.where(okb, w / (kb + kn), 0.0)
    cn_open = np.where(okn, w / kn, 0.0); cn_tie = np.where(okn, w / (kb + kn), 0.0)
    t = mb - mn; T, inv = np.unique(t, return_inverse=True); m = len(T)
    gbo = np.bincount(inv, cb_open, m); gbt = np.bincount(inv, cb_tie, m)
    gno = np.bincount(inv, cn_open, m); gnt = np.bincount(inv, cn_tie, m)
    tot_b = gbo.sum(); cbo = np.concatenate([[0.0], np.cumsum(gbo)]); cno = np.concatenate([[0.0], np.cumsum(gno)])
    beta = np.empty(2 * m + 1); B = np.empty(2 * m + 1); N = np.empty(2 * m + 1)
    beta[0] = T[0] - 1; B[0] = tot_b; N[0] = 0.0
    beta[1::2] = T; B[1::2] = (tot_b - cbo[1:]) + gbt; N[1::2] = cno[:-1] + gnt
    beta[2::2] = np.concatenate([(T[:-1] + T[1:]) / 2, [T[-1] + 1]]); B[2::2] = tot_b - cbo[1:]; N[2::2] = cno[1:]
    return beta, 100 * B / w[isb].sum(), 100 * N / w[~isb].sum()


def wdefault(S, y, w, nb=NB):
    cr = va.tie_credit(np.asarray(S, np.float64), y); isb = y < nb
    return 100 * np.sum(cr[isb] * w[isb]) / w[isb].sum(), 100 * np.sum(cr[~isb] * w[~isb]) / w[~isb].sum()


def wwithin_new(S, y, w, nb=NB):
    isn = y >= nb; cr = va.tie_credit(np.asarray(S, np.float64)[isn][:, nb:], y[isn] - nb)
    return 100 * np.sum(cr * w[isn]) / w[isn].sum()


def wgrid81_new_at(Sc, Sh, y, w):
    """V7 registered 81-point bias path (v7_aggregate.score_analyses arithmetic), weighted: chip new at its default base
    minus host new where the host's path crosses that base."""
    def curve(S):
        fin = S[np.isfinite(S)]; span = float(fin.max() - fin.min()) if fin.size else 1.0
        b, n = [], []
        for be in np.linspace(-span, span, 81):
            S2 = S.astype(np.float32).copy(); S2[:, NB:] += np.float32(be); bb, nn = wdefault(S2, y, w); b.append(bb); n.append(nn)
        return np.array(b), np.array(n)
    cc, ch = curve(Sc), curve(Sh)
    return cc[1][40] - va.new_at_base(ch[0], ch[1], cc[0][40])


def load_backbone(bd, have_fsep):
    Z = np.load(f'{bd}/feat/f_clite.npz'); y = Z['yte'].astype(np.int64)
    files = {'host': np.load(f'{bd}/host/host_aug_scores.npz')}
    arms = ['F', 'F_sw', 'F1_sw'] + (['F_sep_sw'] if have_fsep else [])
    for a in arms:
        files[a] = np.load(f'{bd}/arms/{a}_scores.npz')
    if have_fsep:
        files['binproto_sameW'] = np.load(f'{bd}/arms/binproto_sameW_scores.npz')
    return y, files


def S_of(files, src, name, r, K):
    return (files['host'][f'{name}__r{r}_K{K}_acq'] if src == 'host' else files[name][f'r{r}_K{K}_acq']).astype(np.float64)


def backbone_values(bd, R, have_fsep):
    warnings.filterwarnings('ignore', 'Mean of empty slice')
    y, files = load_backbone(bd, have_fsep)
    wt = v8.type_weights(y); w1 = np.ones(len(y))
    acc = {k: [] for k in ('H6', 'H1', 'H3', 'H2', 'H4', 'chip_ncm_common', 'Fsw_ncm_common', 'proto_ncm_common', 'chip_ncm_wn',
                           'H6_grid81', 'H6_unw', 'H1_unw', 'H3_unw', 'common_target', 'K10_ncm_new', 'K10_chip_new',
                           'K10_ncm_ha', 'K10_chip_ha', 'H7_ausuc', 'H7_chipbase', 'H7_sw_ausuc', 'ausuc_F', 'ausuc_ncm')}
    for r in range(R):
        for wl, w in (('', wt), ('_unw', w1)):
            d0, lev, au = {}, {}, {}
            for nm, src, name in CHAIN + ([('F_sep_sw', 'arms', 'F_sep_sw'), ('binproto_sameW', 'arms', 'binproto_sameW')] if have_fsep else []):
                S = S_of(files, src, name, r, 5)
                _, B, N = wfrontier(S, y, w); lev[nm] = vp.levels(B, N); au[nm] = 100 * vp.ausuc(B, N); d0[nm] = wdefault(S, y, w)
            tgt = min(d0[nm][0] for nm, _, _ in CHAIN)
            at = lambda nm, b: float(vp.new_at_exact(lev[nm], b)[0])
            h6 = d0['F'][1] - at('ncm', d0['F'][0]); h1 = au['F'] - au['ncm']; h3 = at('F_sw', tgt) - at('binproto', tgt)
            if wl:
                acc['H6_unw'].append(h6); acc['H1_unw'].append(h1); acc['H3_unw'].append(h3); continue
            acc['H6'].append(h6); acc['H1'].append(h1); acc['H3'].append(h3); acc['common_target'].append(tgt)
            acc['ausuc_F'].append(au['F']); acc['ausuc_ncm'].append(au['ncm'])
            acc['H2'].append(au['ncm'] - au['cont_ncm']); acc['H4'].append(au['F'] - au['F_sw'])
            acc['chip_ncm_common'].append(at('F', tgt) - at('ncm', tgt)); acc['Fsw_ncm_common'].append(at('F_sw', tgt) - at('ncm', tgt))
            acc['proto_ncm_common'].append(at('binproto', tgt) - at('ncm', tgt))
            acc['chip_ncm_wn'].append(wwithin_new(S_of(files, 'arms', 'F', r, 5), y, w) - wwithin_new(S_of(files, 'host', 'ncm', r, 5), y, w))
            acc['H6_grid81'].append(wgrid81_new_at(S_of(files, 'arms', 'F', r, 5), S_of(files, 'host', 'ncm', r, 5), y, w))
            if have_fsep:
                acc['H7_ausuc'].append(au['F_sep_sw'] - au['binproto_sameW']); acc['H7_sw_ausuc'].append(au['F_sep_sw'] - au['ncm'])
                acc['H7_chipbase'].append(au['F_sep_sw'] - au['F_sw'])
        Sn10, Sc10 = S_of(files, 'host', 'ncm', r, 10), S_of(files, 'arms', 'F', r, 10)
        bn, nn = wdefault(Sn10, y, wt); bc, nc = wdefault(Sc10, y, wt)
        acc['K10_ncm_new'].append(nn); acc['K10_chip_new'].append(nc)
        acc['K10_ncm_ha'].append(float(vp.ha(bn, nn))); acc['K10_chip_ha'].append(float(vp.ha(bc, nc)))
    out = {}
    for k, v in acc.items():
        a = np.asarray(v, float)
        out[k] = dict(mean=float(np.nanmean(a)) if a.size and np.isfinite(a).any() else math.nan, nan=int(np.isnan(a).sum()), n=int(a.size))
    return out


def one_sided(d, direction='less', rho0=None, min_folds=2, ids=None):
    """Corrected one-sided t over the FINITE fold values (m-10: a fold whose value is NaN for every repeat of every
    backbone is dropped for that hypothesis and counted, as v7_posthoc.summarize did)."""
    d = np.asarray(d, float); ok = np.isfinite(d); dd = d[ok]
    ids = list(range(len(d))) if ids is None else list(ids)                 # R2-m4: report fold ids, not positions
    out = dict(direction=direction, n_folds=int(ok.sum()), folds_dropped_nan=[int(ids[i]) for i in np.where(~ok)[0]],
               per_fold=[float(x) for x in d], n_neg=int((dd < 0).sum()))
    if len(dd) < min_folds:
        return dict(out, mean=math.nan, ci95=[math.nan, math.nan], p_one_sided=math.nan)
    t = vc.corrected_t(dd, rho0)
    p = float(stats.t.cdf(t['t'], t['df'])) if direction == 'less' else t['p_greater']
    ci = va.corrected_ci(dd, rho0)
    return dict(out, mean=t['mean'], ci95=[ci['lo'], ci['hi']], p_one_sided=p)


def tost(d, delta, rho0=None):
    d = np.asarray(d, float); lo = vc.corrected_t(d + delta, rho0)['p_greater']; hi = float(stats.t.cdf(vc.corrected_t(d - delta, rho0)['t'], len(d) - 1))
    ci90 = va.corrected_ci(d, rho0, level=0.90)
    return dict(mean=float(d.mean()), ci90=[ci90['lo'], ci90['hi']], ci95=[va.corrected_ci(d, rho0)['lo'], va.corrected_ci(d, rho0)['hi']],
                p_tost=max(lo, hi), equivalent_at_0025=bool(max(lo, hi) <= 0.025), delta=delta, per_fold=d.tolist())


# Binding sentences (ADDENDUM_V8C.md section 7.3 reproduces them verbatim). Numbers: X = |difference| (points), d = signed
# difference (V8-C minus comparator), a to b = 95% corrected interval of d. "Holm-confirmed" = rejected in the family.
WORDING = {
    'H6': ("At its own default base accuracy, the chip learning rule's new-class accuracy was {X:.2f} points below binary NCM's "
           "(difference {d:.2f}, 95% interval {a:.2f} to {b:.2f}; Holm-confirmed).",
           "At its own default base accuracy, the chip learning rule's new-class accuracy differed from binary NCM's by {d:.2f} "
           "points (95% interval {a:.2f} to {b:.2f}); this deficit was not confirmed."),
    'H1': ("Its area under the base-new curve (AUSUC) was {X:.2f} points below binary NCM's (difference {d:.2f}, 95% interval "
           "{a:.2f} to {b:.2f}; Holm-confirmed).",
           "Its AUSUC differed from binary NCM's by {d:.2f} points (95% interval {a:.2f} to {b:.2f}); the AUSUC deficit was not "
           "confirmed."),
    'H3': ("At the common base accuracy, the learning rule in software (NPC 10, learning competition 0.1) reached {X:.2f} points "
           "lower new-class accuracy than a binary prototype with the same W-ones constraint (difference {d:.2f}, 95% interval "
           "{a:.2f} to {b:.2f}; Holm-confirmed): the loss lies in the learning rule and its configuration, not in the W-ones "
           "constraint.",
           "At the common base accuracy, the learning rule in software differed from the binary prototype with the same W-ones "
           "constraint by {d:.2f} points (95% interval {a:.2f} to {b:.2f}); the loss against the prototype was not confirmed."),
    'H7': ("With a configuration selected for separation on base data (re-selected per backbone), the rule's AUSUC was still "
           "{X:.2f} points below that of a binary prototype with the same W (difference {d:.2f}, 95% interval {a:.2f} to {b:.2f}; "
           "descriptive): tuning the rule for separation did not remove the loss against the prototype.",
           "For the rule selected for separation, the AUSUC difference from the same-W binary prototype was {d:.2f} points "
           "(95% interval {a:.2f} to {b:.2f}; descriptive); a deficit was not shown."),
}
NOT_COMPLETED = ("The confirmatory analysis of the addendum was not completed (fewer than 6 valid folds); all addendum results "
                 "are descriptive.")
HYP_NOT_COMPLETED = "{h} was not tested: fewer than 6 folds had a defined value (folds dropped: {drop})."
H5_WORDING = {
    'NL': "At ten shots, the class mean did not reach the learnable regime in the addendum (gate lower bound {lb:.2f} points, required 7.5).",
    'BCD': "At ten shots, the deficit was also detected (descriptive): the retention ratio was {est:.2f} (95% set {LB:.2f} to {UB:.2f}).",
    'E': "At ten shots, the retention ratio was {est:.2f} (95% set {LB} to {UB}); the data neither show a deficit nor exclude one larger than 1 minus the lower bound (descriptive).",
    'SA': "At ten shots, no deficit was detected: the retention ratio was {est:.2f}, bounded below by {LB:.2f} (descriptive).",
}


def fill(h, v, rejected):
    return WORDING[h][0 if rejected else 1].format(X=abs(v['mean']), d=v['mean'], a=v['ci95'][0], b=v['ci95'][1])


def abstract_sentence(fam):
    """M-1: H6 never without H1. One sentence; numbers as WORDING."""
    h6, h1, h3 = fam['H6'], fam['H1'], fam['H3']
    c6, c1, c3 = h6['holm_rejected'], h1['holm_rejected'], h3['holm_rejected']
    v6 = f"{abs(h6['mean']):.2f} points, {h6['ci95'][0]:.2f} to {h6['ci95'][1]:.2f}"
    v1 = f"{abs(h1['mean']):.2f} points, {h1['ci95'][0]:.2f} to {h1['ci95'][1]:.2f}"
    s6 = f"{h6['mean']:.2f} points, {h6['ci95'][0]:.2f} to {h6['ci95'][1]:.2f}"
    s1 = f"{h1['mean']:.2f} points, {h1['ci95'][0]:.2f} to {h1['ci95'][1]:.2f}"
    head = ("A pre-registered confirmatory addendum on 6,347 test images not read by the main study, with new folds and "
            "backbone seeds, ")
    if c6 and c1:
        core = f"confirmed a lower new-class accuracy at the chip's own base accuracy ({v6}) and a lower AUSUC ({v1})"
    elif c6:
        core = f"confirmed a lower new-class accuracy at the chip's own base accuracy ({v6}); the AUSUC difference ({s1}) was not confirmed"
    elif c1:
        core = f"confirmed a lower AUSUC ({v1}); the difference at the chip's own base accuracy ({s6}) was not confirmed"
    else:
        core = f"confirmed neither the difference at the chip's own base accuracy ({s6}) nor the AUSUC difference ({s1})"
    joint = ", and" if (c6 and c1) else ("; it did confirm" if not (c6 or c1) else "; it also confirmed")
    tail = (f"{joint} a loss against a binary prototype with the same W-ones constraint ({abs(h3['mean']):.2f} points, "
            f"{h3['ci95'][0]:.2f} to {h3['ci95'][1]:.2f})." if c3 else
            f"; the loss against the same-constraint binary prototype ({h3['mean']:.2f} points, {h3['ci95'][0]:.2f} to "
            f"{h3['ci95'][1]:.2f}) was not confirmed.")
    return head + core + tail


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root'); ap.add_argument('--dry', action='store_true'); ap.add_argument('--out', required=True)
    A = ap.parse_args(argv); c = v8.cfg(); root = os.path.abspath(A.root or v8.RUNS8)
    R = c['dry']['repeats'] if A.dry else c['repeats']; have_fsep = c['F_sep']['status'] == 'specified'
    folds = c['dry']['folds'] if A.dry else list(range(8)); bbs = c['dry']['backbones'] if A.dry else list(range(c['backbones_per_fold']))
    mark = 'DRY_DONE' if A.dry else 'DONE'
    if not A.dry:                                          # m-9: frozen code, and only once every backbone is final
        v8.verify_freeze8(script=__file__)
        open_ = [v8.bb_name(f, k) for f in folds for k in bbs
                 if not (os.path.exists(f'{root}/{v8.bb_name(f, k)}/DONE') or os.path.exists(f'{root}/{v8.bb_name(f, k)}/INCOMPLETE_FINAL'))]
        if open_:
            raise SystemExit(f'refusing: backbones not final (no DONE or INCOMPLETE_FINAL): {open_}')
    per_bb, fold_vals = {}, {}
    for f in folds:
        vals = []
        for k in bbs:
            bd = f'{root}/{v8.bb_name(f, k)}'
            if os.path.exists(f'{bd}/{mark}'):
                per_bb[v8.bb_name(f, k)] = backbone_values(bd, R, have_fsep); vals.append(per_bb[v8.bb_name(f, k)])
        if vals:
            fold_vals[f] = {key: float(np.nanmean([v[key]['mean'] for v in vals])) for key in vals[0]}
    n = len(fold_vals); used = sorted(fold_vals)
    res = dict(label='V8-C ' + ('DRY RUN: pseudo-test of 15-degree images, 1-epoch backbone; numbers are meaningless' if A.dry else 'confirmatory analysis'),
               folds_used=used, n_folds=n, per_backbone=per_bb, weighting='equal per type', rho0=vc.C['RHO0'])
    if n < 2:
        res['status'] = 'no statistic computable (fewer than 2 folds)'; vc.atomic_json(A.out, res); print(res['status']); return 1
    col = lambda key: np.array([fold_vals[f][key] for f in used])
    res['status'] = 'confirmatory' if n >= 6 else 'confirmatory analysis not completed (fewer than 6 folds): descriptive only'
    fam = {h: one_sided(col(h), ids=used) for h in ('H6', 'H1', 'H3')}
    desc_h7 = None
    if have_fsep:
        h7 = one_sided(col('H7_ausuc'), 'less', ids=used)                # branch B: below the same-W binary prototype
        if c['F_sep'].get('in_family'):
            fam['H7'] = h7
        else:
            desc_h7 = h7
    tested = {h: v['n_folds'] >= 6 for h, v in fam.items()}   # m-10: a hypothesis with < 6 defined folds is not tested
    rej = vc.holm({h: (v['p_one_sided'] if tested[h] else math.nan) for h, v in fam.items()}, alpha=FAMILY_ALPHA) \
        if n >= 6 else {h: False for h in fam}
    for h, v in fam.items():
        v['holm_rejected'] = bool(rej[h]); v['tested'] = bool(tested[h] and n >= 6)
        if n < 6:
            v['sentence'] = NOT_COMPLETED                       # m-5
        elif not tested[h]:
            v['sentence'] = HYP_NOT_COMPLETED.format(h=h, drop=v['folds_dropped_nan'])
        else:
            v['sentence'] = fill(h, v, rej[h])
    res['family'] = dict(alpha_one_sided=FAMILY_ALPHA, method='Holm', primary=None,
                         reporting_rule='H6 (own-base reading) is never reported without H1 (reading-point-free)', tests=fam,
                         sentence_H6_with_H1=(fam['H6']['sentence'] + ' ' + fam['H1']['sentence']) if n >= 6 else NOT_COMPLETED,
                         abstract_sentence=abstract_sentence(fam) if n >= 6 and all(tested.values()) else None)
    res['descriptive'] = dict(
        H2_binary_minus_continuous_ncm_ausuc=tost(col('H2'), 0.5), H4_chip_minus_sw_ausuc=tost(col('H4'), 0.3),
        chip_minus_ncm_common_base=one_sided(col('chip_ncm_common')), Fsw_minus_ncm_common_base=one_sided(col('Fsw_ncm_common')),
        proto_minus_ncm_common_base=one_sided(col('proto_ncm_common')), chip_minus_ncm_within_new=one_sided(col('chip_ncm_wn')),
        H6_grid81=one_sided(col('H6_grid81')), H6_image_weighted=one_sided(col('H6_unw')), H1_image_weighted=one_sided(col('H1_unw')),
        H3_image_weighted=one_sided(col('H3_unw')), common_target_mean=float(col('common_target').mean()),
        ausuc_levels=dict(F=float(col('ausuc_F').mean()), ncm=float(col('ausuc_ncm').mean())),
        rho_grid={str(rho): {h: one_sided(col(h), rho0=rho)['p_one_sided'] for h in ('H6', 'H1', 'H3')} for rho in vc.C['RHO_GRID']})
    if have_fsep:
        res['descriptive']['Fsep_sw_minus_ncm_ausuc'] = one_sided(col('H7_sw_ausuc'))
        res['descriptive']['Fsep_sw_minus_Fsw_ausuc'] = one_sided(col('H7_chipbase'))
        if desc_h7 is not None:
            desc_h7['sentence'] = fill('H7', desc_h7, bool(desc_h7['ci95'][1] < 0))
            res['descriptive']['H7_descriptive_Fsep_sw_minus_sameW_proto_ausuc'] = desc_h7
    ncm10, chip10 = col('K10_ncm_new'), col('K10_chip_new')
    s5 = vc.s5a(ncm10 - CH)
    tn = vc.fieller(chip10 - CH, ncm10 - CH); th = vc.fieller(col('K10_chip_ha') - CH, col('K10_ncm_ha') - CH)
    reg = vc.region(tn, th, s5['holds'])
    key = 'NL' if reg == 'NL' else 'BCD' if reg in 'BCD' else 'SA' if reg in ('S', 'A') else 'E'
    fmt = lambda x: f'{x:.2f}' if np.isfinite(x) else ('-inf' if x < 0 else 'inf')
    s5s = H5_WORDING[key].format(lb=s5['LB'], est=tn['est'], LB=fmt(tn['LB']) if key == 'E' else tn['LB'], UB=fmt(tn['UB']) if key == 'E' else tn['UB'])
    res['descriptive']['H5_K10'] = dict(gate=s5, theta_new=tn, theta_HA=th, region=reg, sentence=s5s)
    vc.atomic_json(A.out, res)
    if not A.dry:                                          # m-9: every invocation logged
        with open(f'{vc.REPO}/docs/paper/manuscript/GATE_LOG.md', 'a') as g:
            g.write(f'- {time.strftime("%-d %b %H:%M")} V8-C analysis run: `{vc.sha256_file(A.out)}  {os.path.relpath(A.out, vc.REPO)}`\n')
    for h, v in fam.items():
        print(f"{h}: mean {v['mean']:.3f} CI [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] p {v['p_one_sided']:.4g} Holm {v['holm_rejected']}")
    print(f'written {A.out} ({res["status"]})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
