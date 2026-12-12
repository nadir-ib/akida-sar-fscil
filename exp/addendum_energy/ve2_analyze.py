"""V7-E2 analysis (protocol: docs/paper/evidence/v7_addendum/energy2/ADDENDUM_V7_E2.md). Inputs: events.jsonl, power.txt,
power.txt.env, power.txt.cores (one CLOCK_MONOTONIC).

PRIMARY (fixed before the run): the fan adjustment of V7-E's DEV-007, now registered. The fan step delta is the median,
over idle blocks with > 200 samples at each PWM, of mean(P | PWM 102) - mean(P | PWM 0); every PWM-102 sample gets
p - delta; samples within FAN_GUARD of a PWM change are dropped; ve_analyze.rows_for (unchanged) gives per round and
workload P_idle, P_call, P_dyn = P_call - P_idle and t_call. Rows that keep < MIN_FRAC of a window are thin and left out.
Secondary: the same without any fan handling (unstratified), and with delta at the 10th and 90th percentile.

Per round r and chip workload w in (chip_base, chip_inc, chip_infer), paired with the control spin1 of the same round:
  dP(w)   = P_dyn(w) - P_dyn(spin1)                       board power of the chip path beyond one busy core
  E_ex(w) = dP(w) * t_call(w)                              that excess as energy per chip call
  ratio(w) = mean_r P_dyn(spin1) / mean_r P_dyn(w)         ratio of means, no interval; NOT a share (can exceed 1)
95% t-intervals over the paired rounds in which neither row is thin. Fallbacks (protocol §3): if no idle block has
> 200 samples at both PWM values, delta = DELTA_FALLBACK (V7-E's median, 0.544 W) and a warning is recorded; if fewer
than MIN_PAIRED rounds are paired for a chip workload, its primary contrast is 'not estimable' (warning recorded).
CPU: the all-core busy fraction is the load measure; the busiest core (0-6) and its cluster are reported alongside. CPU: per-core busy fraction (sampler's 1 s records) averaged over each active
window [a + SETTLE_A, b], reported as all-core mean and as the busiest core, for every workload."""
import sys, json
import numpy as np
import ve_analyze as va

CHIP = ('chip_base', 'chip_inc', 'chip_infer'); CTRL = 'spin1'
DELTA_FALLBACK, MIN_PAIRED = 0.544, 3
CLUSTER = {0: '2.11GHz', 1: '2.11GHz', 2: '2.36GHz', 3: '2.36GHz', 4: '1.96GHz', 5: '1.96GHz', 6: '1.96GHz', 7: '1.96GHz'}
WARN = []


def fan_adjusted(t, p, env, idle, blocks, calls, q=50):
    pwm, near, nch = va.fan_masks(t, env)
    assert set(np.unique(pwm)) <= {0.0, 102.0}, np.unique(pwm)
    d = []
    for (a, b) in idle.values():
        m = (t >= a) & (t <= b) & ~near
        on, off = m & (pwm == 102), m & (pwm == 0)
        if on.sum() > 200 and off.sum() > 200:
            d.append(float(p[on].mean() - p[off].mean()))
    if d:
        delta = float(np.percentile(d, q))
    else:
        delta = DELTA_FALLBACK; WARN.append(f'q{q}: no idle block with both fan states; delta = fallback {DELTA_FALLBACK} W')
    rows = va.rows_for(t, p - delta * (pwm == 102), ~near, idle, blocks, calls)
    return rows, dict(delta_W=delta, deltas_W=d, n_idle_blocks_with_both=len(d), n_pwm_changes=nch,
                      thin=[(x['round'], x['w']) for x in rows if x['thin']])


def control(rows, label=''):
    R = {}
    for x in rows:
        if not x['thin']:
            R.setdefault(x['w'], {})[x['round']] = x
    out = {'summary': {w: {k: va.ci([x[k] for x in R[w].values()]) for k in ('t_call_s', 'P_idle_W', 'P_call_W', 'P_dyn_W', 'E_dyn_J')} for w in R}}
    for w in CHIP:
        if w not in R or CTRL not in R:
            WARN.append(f'{label}: no non-thin rows for {w if w not in R else CTRL}'); out[w] = dict(rounds=[], not_estimable=True); continue
        rr = sorted(set(R[w]) & set(R[CTRL]))
        if len(rr) < MIN_PAIRED:
            WARN.append(f'{label}: {w} has {len(rr)} paired rounds (< {MIN_PAIRED}); not estimable'); out[w] = dict(rounds=rr, not_estimable=True); continue
        dP = [R[w][r]['P_dyn_W'] - R[CTRL][r]['P_dyn_W'] for r in rr]
        Ex = [(R[w][r]['P_dyn_W'] - R[CTRL][r]['P_dyn_W']) * R[w][r]['t_call_s'] for r in rr]
        out[w] = dict(rounds=rr, dP_W=va.ci(dP), E_ex_J=va.ci(Ex), E_dyn_J=va.ci([R[w][r]['E_dyn_J'] for r in rr]),
                      ratio=float(np.mean([R[CTRL][r]['P_dyn_W'] for r in rr]) / np.mean([R[w][r]['P_dyn_W'] for r in rr])))
    return out


def cpu(cores_file, blocks):
    C = np.loadtxt(cores_file, ndmin=2); tc, B = C[:, 0] / 1e9, C[:, 1:]
    out = {}
    for r, k, w, a, b, n in blocks:
        m = (tc >= a + va.SETTLE_A) & (tc <= b)
        if m.any():
            mb = B[m][:, :7].mean(0)   # cores 0-6 (the workload's affinity); core 7 = sampler
            out.setdefault(w, []).append(dict(round=r, all_core=float(B[m].mean()), busiest_core=int(mb.argmax()),
                                             busiest_cluster=CLUSTER[int(mb.argmax())],
                                             busiest_frac=float(mb.max()), per_core=mb.round(3).tolist()))
    return out


def analyse(events, power):
    E, t, p, env = va.load(events, power)
    idle, blocks, calls = va.parse(E)
    res = {}
    for name, q in (('primary_median', 50), ('p10', 10), ('p90', 90)):
        rows, fan = fan_adjusted(t, p, env, idle, blocks, calls, q)
        res[name] = dict(fan=fan, result=control(rows, name), rows=rows)
    res['unstratified'] = dict(result=control(va.rows_for(t, p, np.ones(len(t), bool), idle, blocks, calls), 'unstratified'))
    try:
        res['cpu'] = cpu(power + '.cores', blocks)
    except (OSError, ValueError, IndexError) as e:
        res['cpu'] = {}; WARN.append(f'cpu record unreadable: {e!r}')
    if not res['cpu']:
        WARN.append('no per-core CPU record')
    te, busy = env[:, 0] / 1e9, env[:, 8]; flags = {}
    for (r, k), (a, b) in idle.items():
        m = (te >= a) & (te <= b) & (busy >= 0)
        if m.any() and busy[m].max() > 0.10:
            flags.setdefault(str(r), []).append(f'idle {k} CPU busy {busy[m].max():.3f}')
    if env[:, 1].max() / 1e3 > 80:
        flags.setdefault('run', []).append(f'temp {env[:, 1].max() / 1e3:.1f} C')
    res['flags'] = flags; res['max_temp_C'] = float(env[:, 1].max() / 1e3); res['warnings'] = WARN
    res['n_samples'] = int(len(t)); res['sample_dt_median_s'] = float(np.median(np.diff(t)))
    return res


if __name__ == '__main__':
    R = analyse(sys.argv[1], sys.argv[2]); json.dump(R, open(sys.argv[3], 'w'), indent=1)
    for name in ('primary_median', 'p10', 'p90', 'unstratified'):
        r = R[name]['result']; print('==', name, R[name].get('fan', {}).get('delta_W'), R[name].get('fan', {}).get('thin'))
        for w, s in r['summary'].items():
            print(f"  {w:10s} t={s['t_call_s']['mean']:.4f} s P_dyn={s['P_dyn_W']['mean']:.3f} [{s['P_dyn_W']['lo']:.3f},{s['P_dyn_W']['hi']:.3f}] n={s['P_dyn_W']['n']}")
        for w in CHIP:
            if w in r and r[w].get('not_estimable'):
                print(f'  {w:10s} NOT ESTIMABLE (paired rounds {r[w]["rounds"]})')
            elif w in r:
                x = r[w]; print(f"  {w:10s} dP={x['dP_W']['mean']:+.3f} [{x['dP_W']['lo']:+.3f},{x['dP_W']['hi']:+.3f}] W  E_ex={x['E_ex_J']['mean']:+.4g} J [{x['E_ex_J']['lo']:+.4g},{x['E_ex_J']['hi']:+.4g}]  ratio={x['ratio']:.3f} rounds={x['rounds']}")
    for w, L in R['cpu'].items():
        print(f"  cpu {w:10s} all={np.mean([x['all_core'] for x in L]):.3f} busiest={np.mean([x['busiest_frac'] for x in L]):.3f} cores={[x['busiest_core'] for x in L]}")
    print('flags', R['flags'])
    for x in R['warnings']:
        print('WARNING', x)
