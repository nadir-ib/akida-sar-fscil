"""Item 1: five-session sequence (K = 5, 'seq' mode, one new type per session; order rng([seed, 6007, rep])).
Registered (protocol §11.7): per-session accuracy, PD and Avg.HA for 5q (computed in summary_EOC.json five_q, not
reported in the paper). Post hoc here: per-session corrected 95% CIs for chip - NCM and the other learners - NCM.
Per repeat and session s = 0..5 (test_30, seen-class readout, exact tie credit): A_s = Acc(all seen classes),
base (35 base types), new (new types seen so far), HA. PD = A0 - A5; Avg.Acc = mean_s A_s (s = 0..5);
Avg.HA = mean over s = 1..5. Fold value = mean over repeats; table value = mean over folds of fold means."""
import numpy as np, warnings
from _common import *

ARMS = {'F (chip)': ('arms/F.json', 'seen'), 'F masked (chip)': ('arms/F.json', 'masked'),
        'F_sw': ('arms/F_sw.json', 'seen'), 'F_sw_alt': ('arms/F_sw_alt.json', 'seen'),
        'F1 (chip)': ('arms/F1.json', 'seen'), 'F1_sw': ('arms/F1_sw.json', 'seen')}
HOST = ['ncm', 'ncm_cont', 'cl2n', 'teen', 'teen_default', 'binproto', 'slda', 'slda_frozen', 'fecam', 'fecam_cont',
        'logreg', 'logreg_default', 'nn1', 'multiproto10', 'ridge', 'ranpac']
for h in HOST:
    ARMS[f'host_aug:{h}'] = ('host/host_aug.json', h)
ARMS['host_plain:ncm'] = ('host/host_plain.json', 'ncm')
REF = 'host_aug:ncm'


def fold_curves(f, rel, ro):
    vals = []
    for rep, r in sorted(runs(f, rel, 5, 'seq').items()):
        ss = [s['test30'][ro] for s in r['sessions']]
        acc = [100 * e['all']['exp'] for e in ss]; base = [100 * e['base']['exp'] for e in ss]
        new = [100 * e['new']['exp'] if 'new' in e else np.nan for e in ss]
        ha = [100 * e['HA']['exp'] if 'HA' in e else np.nan for e in ss]
        vals.append(dict(acc=acc, base=base, new=new, HA=ha, PD=acc[0] - acc[-1], AvgAcc=float(np.mean(acc)),
                         AvgHA=float(np.nanmean(ha[1:]))))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return {k: np.nanmean(np.array([v[k] for v in vals], float), 0) for k in vals[0]}, len(vals)


def main():
    PF, nrep = {}, {}
    for name, (rel, ro) in ARMS.items():
        per = [fold_curves(f, rel, ro) for f in FOLDS]
        PF[name] = {k: np.array([p[0][k] for p in per]) for k in per[0][0]}
        nrep[name] = [p[1] for p in per]
    out = dict(label='Registered descriptive analysis (protocol §11.7: per-session accuracy, PD, Avg.HA for 5q); '
                     'per-session and Avg.Acc corrected CIs of differences are post hoc',
               settings='K = 5, mode seq (5 sessions of one new type), acquisition-distinct augmented shots, test_30, '
                        'seen-class readout, exact tie credit; mean over 8 folds of fold means (%); CI = Nadeau-Bengio '
                        'corrected t, rho0 = 0.125, n = 8, df = 7',
               definitions='A_s = Acc over all seen classes after session s (s = 0 base only); PD = A0 - A5; '
                           'Avg.Acc = mean of A0..A5; Avg.HA = mean HA over sessions 1..5 (Li et al. 2026, DTAC, eq. 11)',
               repeats_per_fold=nrep, learners={}, differences_vs_ncm_aug={})
    for name, d in PF.items():
        out['learners'][name] = {k: (v.mean(0).tolist() if v.ndim == 2 else float(v.mean())) for k, v in d.items()}
    for name in PF:
        if name == REF:
            continue
        dd = {}
        for k in ('acc', 'base', 'new', 'HA'):
            dd[k] = [None if s == 0 and k in ('new', 'HA') else ci(PF[name][k][:, s] - PF[REF][k][:, s]) for s in range(6)]
        for k in ('PD', 'AvgAcc', 'AvgHA'):
            dd[k] = ci(PF[name][k] - PF[REF][k])
        out['differences_vs_ncm_aug'][name] = dd
    # chip vs software twin
    out['F_chip_minus_F_sw'] = {k: [None if s == 0 and k in ('new', 'HA') else ci(PF['F (chip)'][k][:, s] - PF['F_sw'][k][:, s]) for s in range(6)]
                                for k in ('acc', 'base', 'new', 'HA')}
    # checks against S4 and summary_EOC.json five_q
    S = load_json(SUMMARY)['five_q']
    chk = {}
    for nm, sk in (('F (chip)', 'F'), ('F_sw', 'F_sw'), ('host_aug:ncm', 'ncm_aug'), ('F1 (chip)', 'F1'), ('host_aug:teen', 'host_aug:teen')):
        mine = out['learners'][nm]
        chk[nm] = dict(max_abs_dev_vs_summary=max(abs(a - b) for k in ('acc', 'base') for a, b in zip(mine[k], S[sk][k])),
                       PD_dev=abs(mine['PD'] - S[sk]['PD']), AvgHA_dev=abs(mine['AvgHA'] - S[sk]['AvgHA']))
    s4 = {'F (chip)': (11.59, 40.99), 'F_sw': (11.76, 41.00), 'host_aug:ncm': (12.23, 42.31)}
    chk['S4_final_session'] = {nm: dict(paper_new=v[0], paper_base=v[1], new=round(out['learners'][nm]['new'][-1], 2),
                                        base=round(out['learners'][nm]['base'][-1], 2),
                                        match=(round(out['learners'][nm]['new'][-1], 2), round(out['learners'][nm]['base'][-1], 2)) == v)
                               for nm, v in s4.items()}
    chk['F_minus_ncm_summary'] = S['F_minus_ncm_aug']
    out['checks'] = chk
    out['inputs'] = {'summary_EOC.json_sha256': sha(SUMMARY)}
    print(write('a1_five_session.json', out))
    for nm in ('F (chip)', 'F_sw', 'host_aug:ncm', 'host_aug:ncm_cont', 'host_aug:teen', 'F1 (chip)'):
        L = out['learners'][nm]
        print(f"{nm:20s} A={np.round(L['acc'],2)} new5={L['new'][-1]:.2f} base5={L['base'][-1]:.2f} PD={L['PD']:.2f} Avg={L['AvgAcc']:.2f} AvgHA={L['AvgHA']:.2f}")
    print(chk['S4_final_session'])


if __name__ == '__main__':
    main()
