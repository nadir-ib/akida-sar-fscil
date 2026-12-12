"""V7-E analysis (protocol: docs/paper/evidence/v7_addendum/energy/ADDENDUM_V7_E.md).
Inputs: the runner's events.jsonl, the sampler's power.txt and power.txt.env (same CLOCK_MONOTONIC).
Env line: t_ns maxtemp_mC fan1..fan5 pwm1 cpu_busy load1.

Fan control. The board fan is driven by a step_wise governor with a 38 C trip, and a fan state change moves board
power by about 0.5 W (pilot). Every power sample therefore gets the fan PWM of the env record before it; samples within
FAN_GUARD s of a PWM change are dropped, and the PRIMARY analysis uses only samples at the reference PWM (the most
common PWM over all idle and timed-call samples). The analysis without fan stratification is reported as well.

Per round and workload (unit of replication = round):
  P_idle   mean power of the two idle blocks around the active block, each without its first SETTLE_S seconds
  P_call   mean power over the timed calls: chip_base and sw_base (untimed rebuild between calls) pool the samples
           inside [t0 + LAG, t1] of every call; the other workloads run back to back and use
           [active_start + SETTLE_A, active_end]
  t_call   chip_base, sw_base: mean call duration; others: block length / number of calls
  t_first  duration of the first call of the block (for *_inc: the one faithful single session after the base fit)
  E_total = P_call * t_call;  E_dyn = (P_call - P_idle) * t_call;  E_dyn_first = (P_call - P_idle) * t_first
A row whose idle or call window keeps less than MIN_FRAC of its samples after the fan filter is 'thin' and left out.
Intervals: 95% t-intervals over rounds; contrasts are paired by round."""
import sys, json, math
import numpy as np
from scipy import stats

SETTLE_S, SETTLE_A, LAG, FAN_GUARD, MIN_FRAC = 10.0, 2.0, 0.035, 2.0, 0.5
CONTRASTS = (('chip_inc', 'ncm_inc'), ('chip_base', 'ncm_base'), ('chip_infer', 'ncm_infer'),
             ('chip_infer', 'cpu_infer'), ('chip_inc', 'sw_inc'), ('chip_base', 'sw_base'))
QTY = ('t_call_s', 't_first_s', 'P_idle_W', 'P_call_W', 'P_dyn_W', 'E_total_J', 'E_dyn_J', 'E_dyn_first_J')


def ci(x, level=0.95):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float); n = len(x)
    if n == 0:
        return dict(mean=math.nan, lo=math.nan, hi=math.nan, n=0)
    mu = float(x.mean())
    if n < 2:
        return dict(mean=mu, lo=math.nan, hi=math.nan, n=n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return dict(mean=mu, lo=mu - h, hi=mu + h, n=n, sd=float(x.std(ddof=1)))


def load(events, power):
    E = [json.loads(l) for l in open(events)]
    S = np.loadtxt(power, comments='#', usecols=(0, 1))
    env = np.loadtxt(power + '.env', ndmin=2)
    if env.shape[1] != 10:
        raise SystemExit(f'env file has {env.shape[1]} columns, expected 10 (t temp fan1..5 pwm busy load)')
    return E, S[:, 0] / 1e9, S[:, 1] / 1e6, env


def fan_masks(t, env):
    te, pwm = env[:, 0] / 1e9, env[:, 7]
    i = np.clip(np.searchsorted(te, t, side='right') - 1, 0, len(te) - 1)
    ch = te[1:][np.diff(pwm) != 0]
    near = np.zeros(len(t), bool)
    for c in ch:
        near |= np.abs(t - c) <= FAN_GUARD
    return pwm[i], near, int(len(ch))


def parse(E):
    ns = lambda d: d['t_ns'] / 1e9
    idle, blocks, calls = {}, [], {}
    for i, d in enumerate(E):
        if d['ev'] == 'idle_start':
            end = next(x for x in E[i:] if x['ev'] == 'idle_end'); idle[(d['round'], d['k'])] = (ns(d) + SETTLE_S, ns(end))
        elif d['ev'] == 'call':
            calls.setdefault((d['round'], d['w']), []).append((d['t0'] / 1e9, d['t1'] / 1e9))
        elif d['ev'] == 'active_start':
            end = next(x for x in E[i:] if x['ev'] == 'active_end')
            blocks.append((d['round'], d['k'], d['w'], ns(d), ns(end), end['n_calls']))
    return idle, blocks, calls


def rows_for(t, p, ok, idle, blocks, calls):
    sel = lambda a, b: (t >= a) & (t <= b)
    rows = []
    for r, k, w, a, b, n in blocks:
        cl = calls.get((r, w), [])
        mi = sel(*idle[(r, k)]) | sel(*idle[(r, k + 1)])
        if w in ('chip_base', 'sw_base'):
            mc = np.zeros(len(t), bool)
            for t0, t1 in cl:
                mc |= sel(t0 + LAG, t1)
            tc = float(np.mean([t1 - t0 for t0, t1 in cl]))
        else:
            mc = sel(a + SETTLE_A, b); tc = (b - a) / n
        fi = (mi & ok).sum() / max(mi.sum(), 1); fc = (mc & ok).sum() / max(mc.sum(), 1)
        Pi = float(p[mi & ok].mean()) if (mi & ok).any() else math.nan
        Pc = float(p[mc & ok].mean()) if (mc & ok).any() else math.nan
        tf = (cl[0][1] - cl[0][0]) if cl else math.nan
        rows.append(dict(round=r, w=w, n_calls=n, t_call_s=tc, t_first_s=tf, P_idle_W=Pi, P_call_W=Pc, P_dyn_W=Pc - Pi,
                         E_total_J=Pc * tc, E_dyn_J=(Pc - Pi) * tc, E_dyn_first_J=(Pc - Pi) * tf,
                         usable_frac_idle=float(fi), usable_frac_call=float(fc), thin=bool(fi < MIN_FRAC or fc < MIN_FRAC)))
    return rows


def summarise(rows):
    rows = [x for x in rows if not x['thin']]
    out = {w: {k: ci([x[k] for x in rows if x['w'] == w]) for k in QTY} for w in sorted({x['w'] for x in rows})}
    con = {}
    for a, b in CONTRASTS:
        A = {x['round']: x for x in rows if x['w'] == a}; B = {x['round']: x for x in rows if x['w'] == b}
        rr = sorted(set(A) & set(B))
        if rr:
            con[f'{a}-{b}'] = {q: dict(diff=ci([A[r][q] - B[r][q] for r in rr]),
                                       ratio_of_means=float(np.mean([A[r][q] for r in rr]) / np.mean([B[r][q] for r in rr])))
                               for q in ('E_dyn_J', 'E_total_J', 'E_dyn_first_J')}
    return dict(summary=out, contrasts=con, n_rows_used=len(rows))


def analyse(events, power):
    E, t, p, env = load(events, power)
    idle, blocks, calls = parse(E)
    pwm_s, near, n_changes = fan_masks(t, env)
    timed = np.zeros(len(t), bool)
    for a, b in idle.values():
        timed |= (t >= a) & (t <= b)
    for cl in calls.values():
        for t0, t1 in cl:
            timed |= (t >= t0) & (t <= t1)
    for r, k, w, a, b, n in blocks:
        timed |= (t >= a) & (t <= b)
    vals, cnt = np.unique(pwm_s[timed & ~near], return_counts=True); ref = float(vals[cnt.argmax()])
    primary = rows_for(t, p, (pwm_s == ref) & ~near, idle, blocks, calls)
    unstrat = rows_for(t, p, np.ones(len(t), bool), idle, blocks, calls)
    # Quality flags (protocol section 5)
    te, temp, busy = env[:, 0] / 1e9, env[:, 1] / 1e3, env[:, 8]
    med = float(np.median([x['P_idle_W'] for x in unstrat])); flags = {}
    for (r, k), (a, b) in idle.items():
        m = (te >= a) & (te <= b) & (busy >= 0)
        if m.any() and busy[m].max() > 0.10:
            flags.setdefault(r, []).append(f'idle {k} CPU busy {busy[m].max():.3f}')
    for x in unstrat:
        if abs(x['P_idle_W'] - med) > 0.5:
            flags.setdefault(x['round'], []).append(f"{x['w']} idle {x['P_idle_W']:.3f} W vs median {med:.3f}")
    if temp.max() > 80:
        flags.setdefault('run', []).append(f'temp {temp.max():.1f} C')
    res = dict(primary=summarise(primary), unstratified=summarise(unstrat), rows_primary=primary, rows_unstratified=unstrat,
               fan=dict(reference_pwm=ref, pwm_values={str(v): int(c) for v, c in zip(vals, cnt)}, n_pwm_changes=n_changes,
                        thin_rows=[(x['round'], x['w']) for x in primary if x['thin']]),
               flags={str(k): v for k, v in flags.items()}, idle_median_W_unstratified=med, max_temp_C=float(temp.max()),
               constants=dict(SETTLE_S=SETTLE_S, SETTLE_A=SETTLE_A, LAG=LAG, FAN_GUARD=FAN_GUARD, MIN_FRAC=MIN_FRAC),
               n_samples=int(len(t)), sample_dt_median_s=float(np.median(np.diff(t))))
    fl = {k for k in flags if k != 'run'}
    if fl:
        res['primary_without_flagged_rounds'] = summarise([x for x in primary if x['round'] not in fl])
    return res


if __name__ == '__main__':
    res = analyse(sys.argv[1], sys.argv[2])
    json.dump(res, open(sys.argv[3], 'w'), indent=1)
    print('fan', res['fan'], 'flags', res['flags'])
    for w, s in res['primary']['summary'].items():
        print(f"{w:11s} t={s['t_call_s']['mean']*1e3:10.3f} ms first={s['t_first_s']['mean']*1e3:9.3f} ms "
              f"P_idle={s['P_idle_W']['mean']:.3f}  P_dyn={s['P_dyn_W']['mean']:+.3f} W [{s['P_dyn_W']['lo']:+.3f},{s['P_dyn_W']['hi']:+.3f}]  "
              f"E_dyn={s['E_dyn_J']['mean']:.3g} J [{s['E_dyn_J']['lo']:.3g},{s['E_dyn_J']['hi']:.3g}] n={s['E_dyn_J']['n']}")
    for k, c in res['primary']['contrasts'].items():
        d = c['E_dyn_J']
        print(f"{k:22s} dE_dyn={d['diff']['mean']:+.4g} J [{d['diff']['lo']:+.4g},{d['diff']['hi']:+.4g}] ratio={d['ratio_of_means']:.3g}")
