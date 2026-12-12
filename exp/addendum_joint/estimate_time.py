"""Addendum (b): run-time projection from the frozen V7 logs (read-only). Writes runs_v7_addendum/joint/time_estimate.json.
Extraction: n images = kept pool x (1 + 4 copies) per fold (plan/EOC_f*.json); ms/img from the frozen extraction metas
(runs_v7/*/feat/f_clite.json: ms_per_img = chip time incl. uint8 preprocessing / n images) plus the fixed per-run
overhead (wall_s of f_clite.meta.json minus n x ms/img: model load, convert, map, file I/O).
Learning arms: per-rep wall = ARM.meta.json wall_s / R (checkpoint mtimes are all equal, unusable; fold-0 F also ran
the D-EFF fit timing, so its non-fit share is the median of folds 1-7),
fit seconds per case from ARM_timing.json; the non-fit part of a rep (build/map, readback, chip check, scoring of
test_30 + test_45) is assigned to case 5s by two bounds: 2 of the 12 session evaluations of 1s,5s,10s,5q (low) and
1 of the 4 cases (high). test_45 is a 40-row placeholder in the addendum, so the scoring share is an overestimate."""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v7_common as vc

RUNS = vc.RUNS; OUT = f'{vc.REPO}/runs_v7_addendum/joint'


def extraction():
    rows = {}
    for p in sorted(glob.glob(f'{RUNS}/*/feat/f_clite.json')):
        m = json.load(open(p)); mm = json.load(open(p[:-5] + '.meta.json'))
        tag = os.path.basename(os.path.dirname(os.path.dirname(p)))
        rows[tag] = dict(ms_per_img=m['ms_per_img'], n=m['n_chip_images'], wall_s=mm['wall_s'], loadavg1=mm['loadavg'][0],
                         overhead_s=round(mm['wall_s'] - m['n_chip_images'] * m['ms_per_img'] / 1000, 1))
    ms_joint = rows['JOINT']['ms_per_img']; ms_hi = max(r['ms_per_img'] for r in rows.values())
    oh = float(np.median([r['overhead_s'] for r in rows.values()])); oh_hi = max(r['overhead_s'] for r in rows.values())
    per = {}
    for f in range(8):
        n = json.load(open(f'{OUT}/plan/EOC_f{f}.json'))['n_chip_images']
        per[f] = dict(n_images=n, est_s=round(n * ms_joint / 1000 + oh, 0), est_s_high=round(n * ms_hi / 1000 + oh_hi, 0))
    tot = dict(n_images=sum(p['n_images'] for p in per.values()), est_s=sum(p['est_s'] for p in per.values()),
               est_s_high=sum(p['est_s_high'] for p in per.values()))
    return dict(sources=rows, ms_per_img_used=ms_joint, ms_per_img_high=ms_hi, overhead_s_used=oh, overhead_s_high=oh_hi,
                per_fold=per, total=tot)


def arm(name, R):
    per = {}
    for f in range(8):
        d = f'{RUNS}/EOC_f{f}/arms'
        T = json.load(open(f'{d}/{name}_timing.json'))
        mm = json.load(open(f'{d}/{name}.meta.json')); Rm = json.load(open(f'{d}/{name}.json'))['config']['R']
        rep_wall = mm['wall_s'] / Rm if '--fit-timing' not in mm['argv'] else None   # fold-0 F also ran D-EFF fit timing
        fit_rep = float(np.median([sum(sum(t['fit_s']) for t in T if t['rep'] == r) for r in {t['rep'] for t in T}]))
        fit5 = float(np.median([sum(t['fit_s']) for t in T if t['K'] == 5 and t['mode'] == 'step']))
        per[f] = dict(rep_wall_s=rep_wall, fit_per_rep_s=fit_rep, fit_5s_s=fit5)
    med = float(np.median([p['rep_wall_s'] - p['fit_per_rep_s'] for p in per.values() if p['rep_wall_s'] is not None]))
    for f, p in per.items():
        ovh = max(p['rep_wall_s'] - p['fit_per_rep_s'], 0.0) if p['rep_wall_s'] is not None else med
        lo, hi = p['fit_5s_s'] + ovh * 2 / 12, p['fit_5s_s'] + ovh / 4
        per[f] = dict(rep_wall_s=None if p['rep_wall_s'] is None else round(p['rep_wall_s'], 1), nonfit_per_rep_s=round(ovh, 1),
                      fit_per_rep_s=round(p['fit_per_rep_s'], 1), fit_5s_s=round(p['fit_5s_s'], 2),
                      est_5s_rep_s=[round(lo, 1), round(hi, 1)], est_total_s=[round(R * lo), round(R * hi)])
    return dict(R=R, per_fold=per, total_s=[sum(p['est_total_s'][0] for p in per.values()),
                                           sum(p['est_total_s'][1] for p in per.values())])


def main():
    res = dict(extraction=extraction(), F=arm('F', 10), F1=arm('F1', 10), F_sw=arm('F_sw', 30), F1_sw=arm('F1_sw', 30))
    chip = [res['extraction']['total']['est_s'] + res['F']['total_s'][0] + res['F1']['total_s'][0],
            res['extraction']['total']['est_s_high'] + res['F']['total_s'][1] + res['F1']['total_s'][1]]
    res['chip_total_s'] = chip; res['chip_total_h'] = [round(c / 3600, 2) for c in chip]
    res['method'] = __doc__
    vc.atomic_json(f'{OUT}/time_estimate.json', res)
    print(json.dumps(dict(extraction=res['extraction']['total'], **{a: res[a]['total_s'] for a in ('F', 'F1', 'F_sw', 'F1_sw')}, chip_total_h=res['chip_total_h'])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
