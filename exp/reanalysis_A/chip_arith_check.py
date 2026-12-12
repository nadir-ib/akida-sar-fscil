"""Reanalysis A, chip side, ARITHMETIC ONLY: from the saved V6 final-session chip scores (runs_v6/atr/EOC_f*/v6/F_preds.npz,
float16; chip potentials are integers <= W so float16 is exact) recompute the new-class accuracy of arm F and compare
with the saved F.json: 'argmax' (first-index argmax) must match exactly; 'tie_random' (20 Monte Carlo tie-breaks) is compared
with its exact expectation sum_i 1[y_i in argmax set_i]/|set_i| / n, tolerance 4 Monte Carlo SE (per run).
The chip scores themselves come from unseeded, unpinned chip runs and are NOT re-verifiable."""
import json, numpy as np
out = {}
for f in range(8):
    E = f'runs_v6/atr/EOC_f{f}/v6'; d = json.load(open(f'{E}/F.json')); z = np.load(f'{E}/F_preds.npz'); y = z['yte']
    NB = d.get('n_base', 5) if isinstance(d, dict) else 5
    rows = []
    for r in d['runs']:
        S = z[f"chip_r{r['rep']}_K{r['K']}_{r['mode']}"].astype(np.float64); m = y >= 5; P, yy = S[m], y[m]
        ismax = P == P.max(1, keepdims=True); k = ismax.sum(1)
        hit = ismax[np.arange(len(yy)), yy]
        exp_tie = float(np.mean(hit / k)); am = float((P.argmax(1) == yy).mean())
        var = np.sum(np.where(hit, (1 / k) * (1 - 1 / k), 0)) / len(yy) ** 2 / 20
        sv = r['chip']['final']['novel']
        rows.append(dict(rep=r['rep'], K=r['K'], mode=r['mode'], argmax_saved=sv['argmax'], argmax_recomputed=am,
                         argmax_equal=bool(abs(am - sv['argmax']) < 1e-12), tie_saved=sv['tie_random'], tie_expected=exp_tie,
                         tie_mc_se=float(np.sqrt(var)), tie_within_4se=bool(abs(sv['tie_random'] - exp_tie) <= 4 * np.sqrt(var) + 1e-12)))
    out[f'EOC_f{f}'] = rows
summ = dict(n=sum(len(v) for v in out.values()), argmax_equal=int(sum(r['argmax_equal'] for v in out.values() for r in v)),
            tie_within_4se=int(sum(r['tie_within_4se'] for v in out.values() for r in v)),
            max_abs_tie_dev=max(abs(r['tie_saved'] - r['tie_expected']) for v in out.values() for r in v))
print(json.dumps(summ)); json.dump(dict(summary=summ, runs=out), open('runs_reanalysis_A/agg/chip_arith_F.json', 'w'), indent=1)
