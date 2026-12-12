"""POST HOC diagnostic (base data only): on the pseudo split (Fva queries), exact frontier of the registered config vs
the brief-grid chosen config per fold: pseudo AUSUC and pseudo-new at the other's default pseudo-base. Explains whether
the pseudo-HA criterion selects an operating-point shift rather than a better frontier. Output: pseudo_frontier_diag.json"""
import os, sys, json
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp')
import numpy as np
import rule_core as rc
import v7_posthoc as vp

D = f'{rc.REPO}/docs/paper/evidence/review_pubscope'


def pseudo_scores(f, cfg):
    d = rc.pseudo_split(f); seed, NB = d['seed'], d['NB']; Ftr, ytr, lab = d['Ftr'], d['ytr'], d['lab']
    DIM = Ftr.shape[1]; NPC = int(cfg['npc']); U = NB * NPC; W = rc.W_of(cfg, d['Wv'])
    Xb, yb = Ftr[d['rb']], lab[ytr[d['rb']]].astype(np.int32); out = []
    for p, sh in enumerate(d['shots']):
        w0 = rc.vc.seeded_init(DIM, U, W, rc.vc.stream('pseudo', seed, 2, p))
        m, _ = rc.build_sw(DIM, U, W, NB, w0, cfg)
        pm = rc.vc.stream('pseudo', seed, 4, p).permutation(len(Xb)); m.fit(rc.X4(Xb[pm], DIM), yb[pm])
        items = rc.vc.presentation(np.concatenate([sh[c] for c in d['PN']]), False, rc.vc.stream('pseudo', seed, 1, p), 4)
        rows = [i for i, _ in items]; m.fit(rc.X4(Ftr[rows], DIM), lab[ytr[rows]].astype(np.int32))
        Wt, _ = rc.fc.readback(m, DIM, U)
        out.append(rc.vc.group_scores(rc.vc.potentials(d['Fva'], Wt), NB, NPC, range(NB)))
    return out, d['yq']


def work(f):
    G = json.load(open(f'{D}/rule_sweep_grid.json')); ch = G['folds'][str(f)]['chosen']
    Sr, y = pseudo_scores(f, rc.REGISTERED); Sc, _ = pseudo_scores(f, ch); nb = 30
    res = dict(reg_ausuc=[], ch_ausuc=[], reg_b0=[], reg_n0=[], ch_b0=[], ch_n0=[], ch_new_at_reg_base=[], reg_new_at_ch_base=[])
    for a, b in zip(Sr, Sc):
        _, Ba, Na, _ = vp.exact_frontier(a, y, nb); _, Bb, Nb, _ = vp.exact_frontier(b, y, nb)
        ra, rb = vp.default_point(a, y, nb), vp.default_point(b, y, nb)
        res['reg_ausuc'].append(vp.ausuc(Ba, Na)); res['ch_ausuc'].append(vp.ausuc(Bb, Nb))
        res['reg_b0'].append(ra[0]); res['reg_n0'].append(ra[1]); res['ch_b0'].append(rb[0]); res['ch_n0'].append(rb[1])
        res['ch_new_at_reg_base'].append(float(vp.new_at_exact(vp.levels(Bb, Nb), ra[0])[0]))
        res['reg_new_at_ch_base'].append(float(vp.new_at_exact(vp.levels(Ba, Na), rb[0])[0]))
    return f, {k: float(np.nanmean(v)) for k, v in res.items()} | {'nan_ch_new_at_reg_base': int(np.isnan(res['ch_new_at_reg_base']).sum())}


if __name__ == '__main__':
    with Pool(8) as p:
        R = dict(p.map(work, range(8)))
    json.dump(dict(label='POST HOC diagnostic on the pseudo split (base data only; Fva queries; 30 pseudo-base + 5 pseudo-new)',
                   folds={str(f): v for f, v in R.items()}), open(f'{D}/pseudo_frontier_diag.json', 'w'), indent=1)
    for f, v in R.items():
        print(f, {k: round(x, 3) for k, x in v.items()})
    for k in ('reg_ausuc', 'ch_ausuc', 'reg_b0', 'reg_n0', 'ch_b0', 'ch_n0', 'ch_new_at_reg_base', 'reg_new_at_ch_base'):
        print(k, round(np.nanmean([R[f][k] for f in R]), 4))
