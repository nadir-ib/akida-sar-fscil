"""V7-E POST HOC checks (13 Nov 2026, after the main run; not frozen). Consolidates, in the repo, the post-run
verifier's diagnostics (docs/paper/evidence/v7_addendum/energy/VERIFY_postrun.md) so every number the manuscript
takes from them is reproducible:
  steps      fan power step at each PWM transition, mean P in [+2,+5] s minus [-5,-2] s (sign so on minus off),
             only transitions whose neighbouring transitions are >= 5 s away and whose [-5,+5] s window lies inside one block; by context (idle or workload)
  busy       all-core CPU busy: idle seconds after the 10 s settle (> 0.10 count, max, median) and active medians
  unstrat    frozen unstratified E_dyn vs post hoc fan-adjusted E_dyn per workload (relative difference)
  estimators ratio of mean E_dyn for the six contrasts under: sub (post hoc reproduction), submed (medians),
             ols (per-row P ~ 1 + call + fan), strat (within-fan-state differences); max relative deviation from sub
Usage: ve_posthoc_checks.py events.jsonl power.txt analysis.json analysis_fanadj_posthoc.json out.json"""
import sys, json
import numpy as np
import ve_analyze as va


def main(ev, pw, fro, fadj, out):
    E, t, p, env = va.load(ev, pw); idle, blocks, calls = va.parse(E)        # idle windows already start at +SETTLE_S
    pwm_s, near, _ = va.fan_masks(t, env); on = (pwm_s == 102).astype(float)
    te, pwm, busy = env[:, 0] / 1e9, env[:, 7], env[:, 8]
    win = lambda a, b: np.arange(np.searchsorted(t, a), np.searchsorted(t, b, 'right'))
    m = lambda a, b: p[win(a, b)].mean()
    R = {}
    # steps
    ch = np.flatnonzero(np.diff(pwm) != 0) + 1; ct = te[ch]; steps = {}
    for i, j in enumerate(ch):
        c = te[j]; dp = c - ct[i - 1] if i else 99; dn = ct[i + 1] - c if i + 1 < len(ct) else 99
        if dp < 5 or dn < 5: continue
        cx = next((w for r, k, w, a, b, n in blocks if a <= c - 5 and c + 5 <= b), None) or ('idle' if any(a <= c - 5 and c + 5 <= b for a, b in idle.values()) else None)
        if cx is None: continue                                        # window crosses a block boundary
        s = (m(c + 2, c + 5) - m(c - 5, c - 2)) * (1 if pwm[j] == 102 else -1)
        steps.setdefault(cx, []).append(float(s))
    allv = [x for v in steps.values() for x in v]
    R['steps'] = dict(by_context={k: dict(n=len(v), min=min(v), max=max(v), median=float(np.median(v))) for k, v in steps.items()},
                      n=len(allv), min=min(allv), max=max(allv), median=float(np.median(allv)), q25=float(np.percentile(allv, 25)), q75=float(np.percentile(allv, 75)))
    # busy
    ib = np.concatenate([busy[(te >= a) & (te <= b) & (busy >= 0)] for a, b in idle.values()])
    R['busy'] = dict(idle_seconds=int(len(ib)), idle_gt_0p10=int((ib > 0.10).sum()), idle_max=float(ib.max()), idle_median=float(np.median(ib)),
                     active_median={w: float(np.median(np.concatenate([busy[(te >= a + 2) & (te <= b)] for r, k, ww, a, b, n in blocks if ww == w])))
                                    for w in sorted({b[2] for b in blocks})})
    chip = np.concatenate([busy[(te >= a + 2) & (te <= b)] for r, k, w, a, b, n in blocks if w.startswith('chip')])
    R['busy']['active_median_all_chip'] = float(np.median(chip))
    # unstrat vs adjusted
    F, A = json.load(open(fro)), json.load(open(fadj))
    fu, fa = F['unstratified']['summary'], A['median']['result']['summary']
    R['unstrat_vs_adjusted_pct'] = {w: 100 * (fu[w]['E_dyn_J']['mean'] / fa[w]['E_dyn_J']['mean'] - 1) for w in fa}
    # estimators
    delta = A['median']['delta_W']
    def rowwin(r, k, w, a, b, n):
        mi = np.concatenate([win(*idle[(r, kk)]) for kk in (k, k + 1)]); cl = calls[(r, w)]
        if w in ('chip_base', 'sw_base'):
            mc = np.unique(np.concatenate([win(t0 + va.LAG, t1) for t0, t1 in cl])); tc = float(np.mean([y - x for x, y in cl]))
        else:
            mc = win(a + va.SETTLE_A, b); tc = (b - a) / n
        return mi[~near[mi]], mc[~near[mc]], tc
    def est(meth):
        rows = []
        for blk in blocks:
            r, k, w = blk[:3]; mi, mc, tc = rowwin(*blk); pa = p - delta * on
            if meth == 'sub': Pd = pa[mc].mean() - pa[mi].mean()
            elif meth == 'submed': Pd = np.median(pa[mc]) - np.median(pa[mi])
            elif meth == 'ols':
                idx = np.concatenate([mi, mc]); X = np.column_stack([np.ones(len(idx)), np.r_[np.zeros(len(mi)), np.ones(len(mc))], on[idx]])
                Pd = np.linalg.lstsq(X, p[idx], rcond=None)[0][1] if on[idx].std() > 0 else np.nan
            else:
                num = den = 0.0
                for s in (0, 1):
                    a_, c_ = mi[on[mi] == s], mc[on[mc] == s]
                    if len(a_) >= 300 and len(c_) >= 300:
                        wg = min(len(a_), len(c_)); num += wg * (p[c_].mean() - p[a_].mean()); den += wg
                Pd = num / den if den else np.nan
            rows.append((r, w, Pd * tc))
        return rows
    est_out = {}
    for meth in ('sub', 'submed', 'ols', 'strat'):
        rows = est(meth); est_out[meth] = {}
        for a, b in va.CONTRASTS:
            dA = {r: e for r, w, e in rows if w == a and np.isfinite(e)}; dB = {r: e for r, w, e in rows if w == b and np.isfinite(e)}
            rr = sorted(set(dA) & set(dB)); d = [dA[r] - dB[r] for r in rr]
            est_out[meth][f'{a}-{b}'] = dict(ratio=float(np.mean([dA[r] for r in rr]) / np.mean([dB[r] for r in rr])), n=len(rr), diff_ci=va.ci(d))
    dev = max(abs(est_out[mm][c]['ratio'] / est_out['sub'][c]['ratio'] - 1) for mm in ('submed', 'ols', 'strat') for c in est_out['sub'])
    R['estimators'] = dict(delta_W=delta, by_method=est_out, max_rel_ratio_deviation_from_sub=float(dev),
                           all_diff_lo_positive=bool(all(v['diff_ci']['lo'] > 0 for mm in est_out.values() for v in mm.values() if v['n'] >= 2)))
    json.dump(R, open(out, 'w'), indent=1)
    print(json.dumps(dict(steps={k: R['steps'][k] for k in ('n', 'min', 'max', 'median')}, busy={k: v for k, v in R['busy'].items() if k != 'active_median'},
                          unstrat_pct={k: round(v, 1) for k, v in R['unstrat_vs_adjusted_pct'].items()},
                          maxdev=R['estimators']['max_rel_ratio_deviation_from_sub'], allpos=R['estimators']['all_diff_lo_positive'],
                          ratios={c: [round(R['estimators']['by_method'][mm][c]['ratio'], 1) for mm in est_out] for c in est_out['sub']}), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:6])
