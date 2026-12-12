"""ADDENDUM V7-P3: statistics and pre-registered wordings for P3-1 .. P3-4. RUN ONLY AFTER THE SPECIFICATION IS FROZEN
and after v7_posthoc_p3_{tune_rule,tune_host,test,mech,proto}.py have finished.

Reads docs/paper/evidence/v7_posthoc_p3/{select_rule.json, select_host.json, runs/*/f*.json, mech/f*.npz, proto.json} and,
for the P3-2(a) per-type deficits, the saved V7 score matrices arms/F_sw_scores.npz and host/host_aug_scores.npz
(binproto). Fold = unit (value = mean over the defined repeats), n = 8, Nadeau-Bengio corrected 95% interval
(rho0 = 0.125, df = 7) through v7_posthoc.summarize, sign counts n_neg / n_pos. Points; AUSUC in percent of the unit
square. The pre-registered wordings (P3-1 3 x 3 table and retained case, P3-1 host, P3-2(a) lead relation, P3-2(b) law
classes, P3-2(c), P3-3 (in proto.json), P3-4a per ceiling and across ceilings, P3-4b) are chosen mechanically here.
Freeze gate (M-1): main() calls common.open_test_gate first; v7_posthoc_p3_synthcheck.py uses the synthetic gate only.
Output: docs/paper/evidence/v7_posthoc_p3/p3.json
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_p3_analyze.py"""
import os, sys, json, glob, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import v7_posthoc_p3_common as pc

vp, vc = pc.vp, pc.vc
METRICS = ('ausuc', 'new_common', 'wn')
TUNED = ['teen', 'slda', 'fecam', 'ridge', 'logreg', 'fecam_cont']
P34B = ['fecam', 'fecam_cont', 'slda', 'ridge', 'logreg']


def load_task(task):
    out = {}
    for f in pc.FOLDS:
        p = f'{pc.OUT}/runs/{task}/f{f}.json'
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        d = json.load(open(p)); assert [r['rep'] for r in d['reps']] == list(range(pc.R)), (task, f)
        out[f] = d
    return out


def arr(task_d, key, sub=None):
    """(8, 30) array of a per-repeat readout (sub = learner name inside ap_* records)."""
    return np.array([[(r[sub] if sub else r)[key] for r in task_d[f]['reps']] for f in pc.FOLDS], float)


def contrasts(T, a, b, metrics=METRICS, sub_a=None, sub_b=None):
    return {m: pc.summarize_diff(arr(T[a], m, sub_a), arr(T[b], m, sub_b)) for m in metrics}


def spearman_cluster(x, y, folds, B=10000):
    """Spearman rho over cells and a percentile fold-cluster bootstrap interval (folds resampled with replacement)."""
    x, y, folds = map(np.asarray, (x, y, folds)); rho = stats.spearmanr(x, y).statistic
    g = np.random.default_rng(pc.BOOT_SEED); u = np.unique(folds); bs = []
    for _ in range(B):
        sel = np.concatenate([np.where(folds == k)[0] for k in g.choice(u, len(u), replace=True)])
        if np.unique(x[sel]).size > 1 and np.unique(y[sel]).size > 1:
            bs.append(stats.spearmanr(x[sel], y[sel]).statistic)
    return dict(rho=float(rho), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_cells=int(len(x)), B=len(bs))


def cls(s):
    """Interval class: 'above' (lower limit > 0), 'below' (upper limit < 0), 'null' (includes 0), or 'n/e'."""
    if s is None or s.get('ci95') is None:
        return 'n/e'
    lo, hi = s['ci95']
    return 'above' if lo > 0 else ('below' if hi < 0 else 'null')


# M-3: fixed 3 x 3 table, Delta1 (F_sw_sep - binary prototype of the same W) x G (F_sw_sep - F_sw), AUSUC.
P31_TABLE = {
    ('below', 'above'): ('Selected for separation on base data, the rule gained {G} AUSUC over its registered configuration, '
                         'recovering {CF} of its gap to the binary prototype of the same W bits, but remained below that prototype by {D1}.',
                         'claim "most loss lay in the rule" kept, qualified by the recovered share'),
    ('below', 'null'): ('Selected for separation on base data, the rule did not differ detectably from its registered configuration ({G}) '
                        'and remained below the binary prototype of the same W bits by {D1}.',
                        'claim kept; "separation tuning not tested" replaced by this result'),
    ('below', 'below'): ('The configuration selected for separation on base data was below the registered configuration on test ({G}) '
                         'and below the binary prototype of the same W bits ({D1}): the selection did not transfer, so the tuning '
                         'objection is answered only for this selection procedure.',
                         'claim kept for the registered configuration; the text says this procedure did not help'),
    ('null', 'above'): ('Selected for separation on base data, the rule gained {G} AUSUC over its registered configuration and was not '
                        'distinguishable from the binary prototype of the same W bits ({D1}).',
                        'claim changes to "most loss lay in the rule\'s registered configuration"; configuration given as a recipe'),
    ('null', 'null'): ('Neither the tuned rule\'s deficit to the binary prototype of the same W bits ({D1}) nor its gain over the '
                       'registered configuration ({G}) was detectable.',
                       'no attribution change; the separation-tuned result is reported as inconclusive'),
    ('null', 'below'): ('The configuration selected for separation on base data was below the registered configuration on test ({G}); '
                        'its difference from the binary prototype of the same W bits was not detectable ({D1}); the selection did not transfer.',
                        'claim unchanged; reported as a failed transfer'),
    ('above', 'above'): ('Selected for separation on base data, the rule gained {G} AUSUC over its registered configuration and rose above '
                         'the binary prototype of the same W bits by {D1}.',
                         'claim changes to "the rule\'s registered configuration"; configuration given as a recipe'),
    ('above', 'null'): ('Selected for separation on base data, the rule was above the binary prototype of the same W bits by {D1}; its gain '
                        'over the registered configuration was not detectable ({G}).',
                        'claim changes to "the rule\'s registered configuration", worded cautiously'),
    ('above', 'below'): ('Inconsistent pattern: above the binary prototype of the same W bits ({D1}) but below the registered configuration ({G}); '
                         'both numbers are reported without attribution.', 'no attribution change'),
}
P31_RETAINED_ALL = ('Selection by pseudo-AUSUC retained the registered configuration in all 8 folds, so the separation-tuned rule is '
                    'the registered rule and its gap to the binary prototype is the registered gap ({D1}).',
                    'claim kept; "separation tuning not tested" replaced by "selection for separation kept the registered configuration"')


def fmt(s):
    return f"{s['mean']:+.2f} ({s['ci95'][0]:+.2f} to {s['ci95'][1]:+.2f}; {s['n_neg']}/8 negative)" if s and s.get('ci95') else 'n/e'


def sel_sha_check(T):
    """m-9: every non-reference task must have been run with the current selection files."""
    now = {p: vc.sha256_file(f'{pc.OUT}/{p}') for p in ('select_rule.json', 'select_host.json')}
    for t, d in T.items():
        for f in pc.FOLDS:
            assert d[f].get('selection_sha256') == now, f'{t} f{f}: run with other selection files; delete and rerun'
    return now


def p31(T):
    SR = json.load(open(f'{pc.OUT}/select_rule.json')); SH = json.load(open(f'{pc.OUT}/select_host.json'))
    keys = ('chosen', 'chosen_metrics', 'edges_remaining', 'hard_edges', 'registered_rank_all', 's3_changed_choice',
            'chosen_is_registered', 'chosen_test_known_from_RULE_SWEEP')
    out = dict(selection={f: {c: {k: SR['folds'][f][c].get(k) for k in keys} for c in ('sep', 'wn')}
                          | dict(registered=SR['folds'][f]['registered'], n_errored_configs=SR['folds'][f].get('n_errored_configs'))
                          for f in SR['folds']})
    for arm, bpw in (('F_sw_sep', 'binproto_Wsep'), ('F_sw_wn', 'binproto_Wwn')):
        out[arm] = dict(levels={m: pc.summarize_level(arr(T[arm], m)) for m in METRICS + ('base0', 'new0', 'ha0')},
                        vs_binproto_sameW=contrasts(T, arm, bpw),                 # B-1: decides (sep)
                        vs_binproto_Wvendor=contrasts(T, arm, 'ref_binproto'),     # B-1: registered secondary
                        vs_ncm=contrasts(T, arm, 'ref_ncm'), vs_F_sw=contrasts(T, arm, 'ref_F_sw'),
                        default_vs_ncm=contrasts(T, arm, 'ref_ncm', ('new0', 'base0', 'ha0')),
                        W_per_fold=[T[bpw][f]['extra']['W'] for f in pc.FOLDS])
    reg = contrasts(T, 'ref_F_sw', 'ref_binproto')['ausuc']['mean']        # F_sw and binproto share W_vendor: same-W gap
    d1 = out['F_sw_sep']['vs_binproto_sameW']['ausuc']; d1v = out['F_sw_sep']['vs_binproto_Wvendor']['ausuc']
    g = out['F_sw_sep']['vs_F_sw']['ausuc']
    cf = (d1['mean'] - reg) / (-reg) if reg < 0 else None
    out['closure_fraction_ausuc'] = dict(registered_gap_sameW=reg, sep_gap_sameW=d1['mean'], fraction=cf,
                                         fraction_Wvendor_prototype=(d1v['mean'] - reg) / (-reg) if reg < 0 else None,
                                         note='ratio of fold means, descriptive, no interval')
    k_ret = sum(bool(SR['folds'][f]['sep'].get('chosen_is_registered')) for f in SR['folds'])
    if k_ret == 8:
        sent, change = P31_RETAINED_ALL
    else:
        sent, change = P31_TABLE.get((cls(d1), cls(g)), ('not estimable', 'none'))
        if k_ret:
            sent += f' The selected configuration equalled the registered one in {k_ret} of 8 folds.'
    out['primary'] = dict(Delta1=d1, G=g, cell=[cls(d1), cls(g)], folds_retaining_registered=k_ret,
                          wording=sent.format(D1=fmt(d1), G=fmt(g), CF='n/a' if cf is None else f'{100 * cf:.0f}%'),
                          manuscript_change=change,
                          secondary_Wvendor_wording=pc.wording(d1v, up='above the binary prototype at the registered W',
                                                               down='below the binary prototype at the registered W',
                                                               null='not distinguishable from the binary prototype at the registered W'))
    host, changed = {}, []
    for h in TUNED:
        t = f'{h}_sep'; mv = contrasts(T, t, f'ref_{h}', ('ausuc', 'new0', 'ha0'))
        sym = f'{h}_ext_au' if f'{h}_ext_au' in T else t
        host[h] = dict(label='criterion-symmetric re-selection on the V7 grid',
                       chosen={f: SH['folds'][f]['heads'][h]['p31_au_choice'] for f in SH['folds']},
                       v7_chosen={f: SH['folds'][f]['heads'][h]['v7_chosen'] for f in SH['folds']},
                       source={f: T[t][f]['extra'].get('source') for f in pc.FOLDS},
                       ausuc=pc.summarize_level(arr(T[t], 'ausuc')), minus_v7_tuned=mv,
                       minus_ncm=contrasts(T, t, 'ref_ncm', ('ausuc',)),
                       F_sw_sep_minus_head=contrasts(T, 'F_sw_sep', t, ('ausuc', 'new_common')),
                       chip_minus_head=contrasts(T, 'ref_F', t, ('ausuc', 'new_common')),
                       search_symmetric=dict(head_task=sym, label='search-symmetric comparison (M-2): head selected by pseudo-AUSUC on the extended grid',
                                             F_sw_sep_minus_head=contrasts(T, 'F_sw_sep', sym, ('ausuc', 'new_common'))))
        if cls(mv['ausuc']) in ('above', 'below'):
            changed.append(h)
            host[h]['wording'] = f'selecting {h} by pseudo-AUSUC instead of pseudo-HA changed its AUSUC by {fmt(mv["ausuc"])}'
    out['host_heads'] = host
    out['host_wording'] = ('re-selection by pseudo-AUSUC changed no head\'s AUSUC detectably' if not changed
                           else '; '.join(host[h]['wording'] for h in changed))
    return out


def p32(T):
    out = {}
    U, E, Bv = {}, {}, {}
    for f in pc.FOLDS:
        z = np.load(f'{pc.OUT}/mech/f{f}.npz')
        U[f] = {k[2:]: z[k] for k in z.files if k.startswith('u_')}; E[f] = {k[2:]: z[k] for k in z.files if k.startswith('e_')}
        Bv[f] = {k[2:]: z[k] for k in z.files if k.startswith('b_')}
        js = json.load(open(f'{pc.OUT}/mech/f{f}.json'))
        assert all(c['final_weights'] and c['final_TL'] and c['base_weights'] for c in js['checks'])
    # (a) unit descriptives (fold means)
    def fold_stat(fn):
        v = [fn(U[f]) for f in pc.FOLDS]; return dict(per_fold=v, mean=float(np.mean(v)))
    W = {f: U[f]['W'][0] for f in pc.FOLDS}
    a = dict(trained_per_class_sw=fold_stat(lambda u: u['trained_sw'].sum() / (pc.R * pc.NN)),
             trained_per_class_chip=fold_stat(lambda u: u['trained_chip'].sum() / (pc.R * pc.NN)),
             overlap_trained_sw=fold_stat(lambda u: (u['ov_final_sw'][u['trained_sw'] == 1] / u['W'][0]).mean()),
             overlap_untrained_sw=fold_stat(lambda u: (u['ov_final_sw'][u['trained_sw'] == 0] / u['W'][0]).mean()),
             overlap_init=fold_stat(lambda u: (u['ov_init'] / u['W'][0]).mean()),
             overlap_trained_chip=fold_stat(lambda u: (u['ov_final_chip'][u['trained_chip'] == 1] / u['W'][0]).mean()),
             won_per_trained_unit=fold_stat(lambda u: u['won'][u['trained_sw'] == 1].mean()),
             shots_per_trained_unit=fold_stat(lambda u: u['n_shots_won'][u['trained_sw'] == 1].mean()),
             TL_trained_sw=fold_stat(lambda u: u['TL_sw'][u['trained_sw'] == 1].mean()))
    # per (fold, class) cells and per (fold, rep, class) cells: mechanism variables vs the rule - prototype deficit (test)
    cells, rcells = [], []
    for f in pc.FOLDS:
        y = pc.load_yte(f); u = U[f]
        per = {}
        for rep in range(pc.R):
            a_ = pc.per_class_wn(pc.saved_scores(f, 'arm', 'F_sw', rep), y); b_ = pc.per_class_wn(pc.saved_scores(f, 'host', 'binproto', rep), y)
            for c in range(pc.NB, pc.NC):
                m = (u['rep'] == rep) & (u['cls'] == c); tr = u['trained_sw'][m] == 1
                v = dict(n_trained=float(tr.sum()), ov_trained=float((u['ov_final_sw'][m][tr] / W[f]).mean()) if tr.any() else np.nan,
                         ov_max=float((u['ov_final_sw'][m] / W[f]).max()), won_per_trained=float(u['won'][m][tr].mean()) if tr.any() else np.nan,
                         d_wn=a_[c][0] - b_[c][0], d_new0=a_[c][1] - b_[c][1])
                per.setdefault(c, []).append(v); rcells.append(dict(fold=f, rep=rep, cls=c, **v))
        for c, vs in per.items():
            cells.append(dict(fold=f, cls=c, **{k: float(np.nanmean([v[k] for v in vs])) for k in vs[0]}))
    feats = ('n_trained', 'ov_trained', 'ov_max', 'won_per_trained')
    rel = {}
    for d in ('d_wn', 'd_new0'):
        rel[d] = {}
        for k in feats:
            x = np.array([c[k] for c in cells]); yv = np.array([c[d] for c in cells]); fo = np.array([c['fold'] for c in cells])
            ok = np.isfinite(x) & np.isfinite(yv)
            wf = [stats.spearmanr(x[(fo == f) & ok], yv[(fo == f) & ok]).statistic for f in pc.FOLDS]
            wc = []
            for f in pc.FOLDS:
                for c in range(pc.NB, pc.NC):
                    rr = [r for r in rcells if r['fold'] == f and r['cls'] == c and np.isfinite(r[k])]
                    if len(rr) > 2 and len({r[k] for r in rr}) > 1 and len({r[d] for r in rr}) > 1:
                        wc.append(stats.spearmanr([r[k] for r in rr], [r[d] for r in rr]).statistic)
            rel[d][k] = dict(between_types=spearman_cluster(x[ok], yv[ok], fo[ok]),
                             within_fold=dict(per_fold=[float(v) for v in wf], median=float(np.nanmedian(wf)), n_pos=int(np.sum(np.array(wf) > 0))),
                             within_cell_across_reps=dict(mean=float(np.mean(wc)), n_cells=len(wc), n_pos=int(np.sum(np.array(wc) > 0))))
    a['cells'] = cells; a['relation'] = rel
    lead = rel['d_wn']['ov_trained']['between_types']
    lo, hi = lead['ci95']
    a['lead_relation'] = dict(variable='ov_trained', deficit='d_wn', **lead,
                              wording=('new types whose trained units matched the prototype bits more closely lost less against the prototype' if lo > 0 else
                                       'new types whose trained units matched the prototype bits more closely lost more against the prototype' if hi < 0 else
                                       'no detectable association between the trained units\' overlap with the prototype bits and the per-type deficit'),
                              note='descriptive, not causal; fold-cluster bootstrap with 8 clusters is approximate')
    out['a'] = a
    # (b) probe: laws as event predicates, per fold with that fold's W (M-5)
    import math
    IP, MP, PD = 1.0, 0.1, 0.25                                  # registered (vendor) plasticity, nominal decimals
    IP32, MP32, PD32 = (float(np.float32(v)) for v in (IP, MP, PD))   # values as stored by akida (float32)

    def laws(e, Wf):
        A = dict(init=math.ceil(IP32 * Wf), step=math.ceil(PD32 * Wf), floor=math.ceil(MP32 * Wf))     # variant A: ceil, stored float32
        Bv_ = dict(init=round(IP * Wf), step=round(PD * Wf), floor=round(MP * Wf))                    # variant B: round half to even, nominal
        out_ = {}
        for nm, P in (('A_ceil_float32', A), ('B_round_half_even', Bv_)):
            start_ok = (e['k'] > 1) | (e['SW_before'] == P['init'])
            out_[f'L2_{nm}'] = (start_ok & (e['SW_after'] == np.maximum(P['floor'], e['SW_before'] - P['step']))), P
        tmax = int(e['TL_after'].max()) if len(e['TL_after']) else 0
        return {'L1_swaps_eq_min_avail_thswap': (e['n_add'] == np.minimum(e['avail'], e['SW_before']), None),
                **out_,
                'L3_TL_eq_min_Tmax_Pbefore': (e['TL_after'] == np.minimum(tmax, e['P_before']), dict(T_max=tmax)),
                'L3alt_TL_eq_Pbefore': (e['TL_after'] == e['P_before'], None),
                'L4i_label_argmax': (e['is_label_argmax'] == 1, None),
                'L4ii_eligible_argmax_strict_gt': (e['is_eligible_argmax'] == 1, None),
                'L4iii_margin_argmax': (e['is_margin_argmax'] == 1, None)}

    def law_class(per_fold):
        m = min(per_fold)
        return 'measured behaviour of the software backend' if m >= 0.99 else ('approximately' if m >= 0.90 else 'not supported')

    def probe(EE, tag):
        per = {}
        for f in pc.FOLDS:
            for nm, (ok, par) in laws(EE[f], int(W[f])).items():
                per.setdefault(nm, dict(per_fold=[], params=[]))
                per[nm]['per_fold'].append(float(ok.mean()) if len(ok) else float('nan')); per[nm]['params'].append(par)
        for nm, v in per.items():
            v['pooled'] = float(np.nanmean(v['per_fold'])); v['classification'] = law_class(v['per_fold'])
        e = {k: np.concatenate([EE[f][k] for f in pc.FOLDS]) for k in EE[0]}
        ks = {}
        for k in range(1, int(e['k'].max()) + 1):
            m = e['k'] == k
            if m.sum() >= 5:
                ks[k] = dict(n=int(m.sum()), swaps=float(e['n_add'][m].mean()), p_avail=float((e['n_add'][m] / np.maximum(e['avail'][m], 1)).mean()),
                             thswap_before=float(e['SW_before'][m].mean()), thswap_after=float(e['SW_after'][m].mean()),
                             winner_label_argmax=float(e['is_label_argmax'][m].mean()), TL_after=float(e['TL_after'][m].mean()))
        return dict(label=tag, n_events=int(len(e['t'])), laws=per,
                    frac_updates_with_swaps=float((e['n_add'] > 0).mean()),
                    added_bits_active_in_x=float(e['add_in_x'].sum() / max(e['n_add'].sum(), 1)),
                    removed_bits_inactive_in_x=float(e['rem_out_x'].sum() / max(e['n_rem'].sum(), 1)),
                    ones_conserved=float((e['ones_before'] == e['ones_after']).mean()),
                    winner_in_label_class=float((e['unit_class'] == e['label']).mean()),
                    winner_untrained_before=float((e['TL_before'] == 0).mean()),
                    winner_was_eligible_strict=float((e['P_before'] > e['TL_before']).mean()),
                    thswap_steps_per_fold={f: sorted(set((EE[f]['SW_before'] - EE[f]['SW_after']).tolist()))[:20] for f in pc.FOLDS},
                    thswap_floor_per_fold={f: int(EE[f]['SW_after'].min()) for f in pc.FOLDS},
                    T_max_per_fold={f: int(EE[f]['TL_after'].max()) for f in pc.FOLDS},
                    by_update_index=ks,
                    note='eligible = potential strictly greater than the unit\'s threshold_learning; laws classified by the minimum over folds')
    js = {f: json.load(open(f'{pc.OUT}/mech/f{f}.json')) for f in pc.FOLDS}
    items_upd = dict(new=float(np.mean([len({(int(r), int(t)) for r, t in zip(E[f]['rep'], E[f]['t'])}) / (js[f]['n_items_new_per_rep'] * pc.R) for f in pc.FOLDS])),
                     base=float(np.mean([len(set(Bv[f]['t'].tolist())) / js[f]['n_items_base_rep0'] for f in pc.FOLDS])))
    out['b'] = dict(new_session=probe(E, 'new session, 30 reps x 8 folds'), base_session=probe(Bv, 'base session, rep 0 of each fold'),
                    fraction_of_items_that_changed_a_unit=items_upd, W={str(f): int(w) for f, w in W.items()})
    # (c) diagnostics
    reg = contrasts(T, 'ref_F_sw', 'ref_binproto', ('ausuc',))['ausuc']['mean']
    out['c'] = {}
    for t in ('F_sw_ep2', 'F_sw_ep3', 'F_sw_ep5', 'F_sw_ep10', 'F_sw_npc5', 'F_sw_npc25'):
        vb, vs = contrasts(T, t, 'ref_binproto'), contrasts(T, t, 'ref_F_sw')
        c_ = cls(vs['ausuc']); share = (vb['ausuc']['mean'] - reg) / (-reg) if reg < 0 else None
        w = {'above': f'{t} raised the rule\'s AUSUC by {fmt(vs["ausuc"])}' + (f', closing {100 * share:.0f}% of the F_sw - binary prototype gap' if share is not None else ''),
             'below': f'{t} lowered the rule\'s AUSUC by {fmt(vs["ausuc"])}',
             'null': f'{t} did not change the rule\'s AUSUC detectably ({fmt(vs["ausuc"])})'}.get(c_, 'not estimable')
        out['c'][t] = dict(levels={m: pc.summarize_level(arr(T[t], m)) for m in METRICS}, vs_binproto=vb, vs_F_sw=vs,
                           gap_share_closed=share, wording=w)
    return out


def p34a(T):
    out = {}
    for role in ('lo', 'c', 'hi', 'chip'):
        t = f'ap_{role}'; d = T[t]
        out[role] = dict(ceil_per_fold=[d[f]['extra']['ceil'] for f in pc.FOLDS],
                         W_per_fold=[d[f]['extra'].get('W') for f in pc.FOLDS],
                         bit_agreement=[d[f]['extra'].get('bit_agreement') for f in pc.FOLDS],
                         binarisation_ncm_minus_ncm_cont=contrasts(T, t, t, METRICS, 'ncm', 'ncm_cont'),
                         binproto_minus_ncm=contrasts(T, t, t, METRICS, 'binproto', 'ncm'),
                         F_sw_minus_binproto=contrasts(T, t, t, METRICS, 'F_sw', 'binproto'),
                         F_sw_minus_ncm=contrasts(T, t, t, METRICS, 'F_sw', 'ncm'))
        out[role]['wording_binarisation'] = pc.wording(out[role]['binarisation_ncm_minus_ncm_cont']['ausuc'],
                                                       up='binarisation raised AUSUC', down='binarisation lowered AUSUC',
                                                       null='binarisation had no detectable AUSUC cost')
        out[role]['wording_rule'] = pc.wording(out[role]['F_sw_minus_binproto']['ausuc'], up='the rule was above the binary prototype',
                                               down='the rule was below the binary prototype', null='the rule was not distinguishable from the binary prototype')
    out['approximation_c_minus_chip'] = {n: contrasts(T, 'ap_c', 'ap_chip', ('ausuc',), n, n)['ausuc'] for n in ('ncm', 'binproto', 'F_sw')}
    # m-5: cross-ceiling wordings over the three approximate ceilings
    bc = {r: cls(out[r]['binarisation_ncm_minus_ncm_cont']['ausuc']) for r in ('lo', 'c', 'hi')}
    if all(v == 'null' for v in bc.values()):
        wb = 'binarisation had no detectable AUSUC cost at any of the three ceilings, against an approximate continuous reference'
    elif bc['c'] != 'null':
        wb = (f'with approximate host bits at the registered ceiling, binarisation changed AUSUC by '
              f'{fmt(out["c"]["binarisation_ncm_minus_ncm_cont"]["ausuc"])}; the chip-bit statement (ap_chip: '
              f'{fmt(out["chip"]["binarisation_ncm_minus_ncm_cont"]["ausuc"])}) is reported separately and the approximate-bit result beside it')
    else:
        wb = ('binarisation changed AUSUC detectably at ceiling(s) ' + ', '.join(r for r, v in bc.items() if v != 'null') +
              ' (approximate bits); the Abstract clause is restricted to "at the registered ceiling"')
    rcl = {r: cls(out[r]['F_sw_minus_binproto']['ausuc']) for r in ('lo', 'c', 'hi')}
    wr = ("the rule's deficit to the binary prototype persisted across ceilings" if all(v == 'below' for v in rcl.values())
          else "the rule's deficit to the binary prototype was not detectable (or reversed) at ceiling(s) " + ', '.join(r for r, v in rcl.items() if v != 'below'))
    out['wording_across_ceilings'] = dict(binarisation=wb, rule=wr, classes=dict(binarisation=bc, rule=rcl))
    return out


def p34b(T):
    SH = json.load(open(f'{pc.OUT}/select_host.json')); out = {}
    for h in P34B:
        r = {}
        for c in ('ha', 'au'):
            t = f'{h}_ext_{c}'
            r[c] = dict(chosen={f: SH['folds'][f]['heads'][h][f'p34b_{c}_choice'] for f in SH['folds']},
                        on_edge=sum(SH['folds'][f]['heads'][h][f'p34b_{c}_choice_on_edge'] for f in SH['folds']),
                        changed_vs_v7={f: SH['folds'][f]['heads'][h][f'p34b_{c}_choice'] != SH['folds'][f]['heads'][h]['v7_chosen'] for f in SH['folds']},
                        minus_v7_tuned=contrasts(T, t, f'ref_{h}', ('ausuc', 'new0', 'ha0', 'new_common')),
                        minus_ncm=contrasts(T, t, 'ref_ncm', ('ausuc', 'new0')),
                        chip_minus_head=contrasts(T, 'ref_F', t, ('ausuc', 'new_common')))
        n_ch = sum(r['ha']['changed_vs_v7'].values()) if 'ha' in r else 0
        r['wording'] = (f'extending the grid past its edges did not change {h}\'s selected value' if n_ch == 0 else
                        f'extending the grid changed {h}\'s choice in {n_ch}/8 folds and its AUSUC by {fmt(r["ha"]["minus_v7_tuned"]["ausuc"])}') + \
                       f'; {r["ha"]["on_edge"]}/8 folds still on an extended-grid edge'
        out[h] = r
    return out


def main(synthetic=False):
    warnings.filterwarnings('ignore', 'Mean of empty slice'); t0 = time.time()
    if synthetic:
        pc.open_synthetic_gate()                                   # only with OUT inside dry/synth
    else:
        pc.open_test_gate(os.path.abspath(__file__))               # M-1: raises before the freeze
    tasks = sorted(os.path.basename(p) for p in glob.glob(f'{pc.OUT}/runs/*') if os.path.isdir(p))
    T = {t: load_task(t) for t in tasks}
    for t in T:
        for f in pc.FOLDS:
            assert T[t][f]['chain_target'] is None or np.allclose(T[t][f]['chain_target'], T['ref_ncm'][f]['chain_target'])
    sel = sel_sha_check(T)
    res = dict(label=pc.LABEL, oracle_note=pc.ORACLE, selection_sha256=sel, P3_1=p31(T), P3_2=p32(T),
               P3_3=json.load(open(f'{pc.OUT}/proto.json')), P3_4a=p34a(T), P3_4b=p34b(T),
               env=pc.env_meta(),
               wall_s=time.time() - t0)
    pc.write_json(f'{pc.OUT}/p3.json', res)
    print('written', f'{pc.OUT}/p3.json')


if __name__ == '__main__':
    main()
