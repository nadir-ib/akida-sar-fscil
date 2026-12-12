"""V7-E POST HOC fan-adjusted analysis (written 13 Nov 2026 AFTER seeing the main run; not part of FREEZE_E).
Why: the frozen primary (fan-stratified) analysis left 37 of 45 round-workload rows thin, because the fan cycled
76 times and its duty followed the workload (CPU workloads -> fan on during active; chip_base -> fan mostly off during
active, on in the flanking idle). The frozen unstratified analysis is then biased in workload-dependent directions.
Method: the fan's power step delta is estimated ONLY from idle blocks (each idle block with >200 samples at both PWM 0
and 102: mean(P|102) - mean(P|0)); the median over those blocks is delta. Every sample at PWM 102 gets p - delta,
samples within FAN_GUARD of a PWM change are dropped, and the frozen per-row computation (ve_analyze.rows_for /
summarise, unchanged) is run on the adjusted series. All 45 rows are kept unless a window loses half its samples.
Sensitivity: the same with delta at the 10th and 90th percentile of the per-block deltas.
Usage: ve_fanadj.py events.jsonl power.txt out.json"""
import sys, json
import numpy as np
import ve_analyze as va


def run(events, power):
    E, t, p, env = va.load(events, power)
    idle, blocks, calls = va.parse(E)
    pwm, near, nch = va.fan_masks(t, env)
    assert set(np.unique(pwm)) <= {0.0, 102.0}, np.unique(pwm)
    d = []
    for (a, b) in idle.values():
        m = (t >= a) & (t <= b) & ~near
        on, off = m & (pwm == 102), m & (pwm == 0)
        if on.sum() > 200 and off.sum() > 200:
            d.append(float(p[on].mean() - p[off].mean()))
    d = np.array(d)
    out = dict(note='POST HOC, not frozen; see docstring', n_idle_blocks_with_both=len(d), deltas_W=d.tolist(),
               n_pwm_changes=nch)
    for name, delta in (('median', np.median(d)), ('p10', np.percentile(d, 10)), ('p90', np.percentile(d, 90))):
        pa = p - delta * (pwm == 102)
        rows = va.rows_for(t, pa, ~near, idle, blocks, calls)
        out[name] = dict(delta_W=float(delta), thin=[(x['round'], x['w']) for x in rows if x['thin']],
                         result=va.summarise(rows), rows=rows)
    return out


if __name__ == '__main__':
    R = run(sys.argv[1], sys.argv[2]); json.dump(R, open(sys.argv[3], 'w'), indent=1)
    print('deltas', np.round(R['deltas_W'], 3))
    for name in ('median', 'p10', 'p90'):
        r = R[name]; print(f"== {name} delta={r['delta_W']:.3f} W thin={r['thin']}")
        for w, s in r['result']['summary'].items():
            f = lambda k: f"{s[k]['mean']:.4g} [{s[k]['lo']:.3g},{s[k]['hi']:.3g}]"
            print(f"  {w:10s} t={s['t_call_s']['mean']*1e3:9.3f} ms P_dyn={f('P_dyn_W')} E_dyn={f('E_dyn_J')} E_first={f('E_dyn_first_J')} n={s['E_dyn_J']['n']}")
        for k, c in r['result']['contrasts'].items():
            for q in ('E_dyn_J', 'E_dyn_first_J', 'E_total_J'):
                x = c[q]; print(f"  {k:22s} {q:13s} {x['diff']['mean']:+.4g} [{x['diff']['lo']:+.4g},{x['diff']['hi']:+.4g}] ratio={x['ratio_of_means']:.4g}")
