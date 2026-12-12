"""Known-answer synthetic 6-round V7-E2 run. Idle 10 W; chip in-call +1.05 W; spin +0.80 W; fan PWM 102 adds +0.50 W.
Expected: delta=0.50, dP(w)=+0.25 for every chip workload, frac=0.80/1.05=0.762."""
import json, os, sys, numpy as np
def make(out, rounds=6, seed=1, drop=None, fan_in_spin=False, spin_fan_flips=False, idle_s=45, active_s=60):
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed)
    T = 1000.0; ev = []; segs = []   # segs: (a,b,kind,w)
    lg = lambda t, **d: ev.append({'t_ns': int(t * 1e9), **d})
    lg(T, ev='start'); T += 5
    names = ['chip_base', 'chip_inc', 'chip_infer', 'spin1']
    fanon = []
    for r in range(rounds):
        order = [names[i] for i in rng.permutation(4)]; lg(T, ev='round', round=r, order=order)
        for k, w in enumerate(order + [None]):
            lg(T, ev='idle_start', round=r, k=k)
            if k % 2 == 1: fanon.append((T + 12, T + 30))          # fan on in part of some idle blocks
            T += idle_s; lg(T, ev='idle_end', round=r, k=k)
            if w is None: break
            if drop and (r, w) in drop: continue
            a = T; lg(T, ev='active_start', round=r, k=k, w=w); n = 0
            if fan_in_spin and w == 'spin1': fanon.append((a + 5, a + 40))
            if spin_fan_flips and w == 'spin1':
                for j in range(15): fanon.append((a + 4 * j, a + 4 * j + 2))
            dur = dict(chip_base=3.0, chip_inc=0.2, chip_infer=25.0, spin1=0.25)[w]
            while T < a + active_s:
                if w == 'chip_base': segs.append((T, T + 0.5, 0.3)); T += 0.5
                t0 = T; T += dur; n += 1; segs.append((t0, T, 0.8 if w == 'spin1' else 1.05))
                if w == 'chip_base' or n <= 3 or w == 'chip_inc': lg(t0, ev='call', round=r, w=w, t0=int(t0 * 1e9), t1=int(T * 1e9), n=n)
            lg(T, ev='active_end', round=r, k=k, w=w, n_calls=n)
    lg(T, ev='done')
    t = np.arange(995.0, T + 5, 0.01); p = 10 + rng.normal(0, 0.05, len(t))
    for a, b, v in segs: p[(t >= a) & (t < b)] += v
    te = np.arange(995.0, T + 5, 1.0); pwm = np.zeros(len(te))
    for a, b in fanon: pwm[(te >= a) & (te < b)] = 102
    # sample gets pwm of env record before it
    i = np.clip(np.searchsorted(te, t, side='right') - 1, 0, len(te) - 1); p += 0.5 * (pwm[i] == 102)
    with open(out + '/events.jsonl', 'w') as f:
        for d in ev: f.write(json.dumps(d) + '\n')
    with open(out + '/power.txt', 'w') as f:
        f.write('# hwmon x\n'); [f.write(f'{int(a*1e9)} {int(b*1e6)} 0 0\n') for a, b in zip(t, p)]
    with open(out + '/power.txt.env', 'w') as f:
        [f.write(f'{int(a*1e9)} 40000 0 0 0 0 0 {int(q)} 0.04 0.1\n') for a, q in zip(te, pwm)]
    with open(out + '/power.txt.cores', 'w') as f:
        [f.write(f'{int(a*1e9)} ' + ' '.join(['0.03'] * 8) + '\n') for a in te[1:]]
if __name__ == '__main__':
    make(sys.argv[1])
