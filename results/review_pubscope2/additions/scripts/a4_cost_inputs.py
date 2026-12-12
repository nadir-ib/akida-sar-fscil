"""Item 4: cost-table inputs. Nothing here is an efficiency claim (protocol §11.10: runtime host-dependent, energy out of
scope; the paper makes no efficiency claim).
- Learning times: REGISTERED descriptive (§11.10 D-EFF) for chip arms and software arms ({ARM}_timing.json: wall-clock
  seconds of akida Model.fit per session, host-side driver and PCIe transfer included); fold-0 per-sample slope from
  F_fit_timing.json. Host heads: host_*_timing.json holds the base-session construction time per head ('init_*', once
  per fold) and, per repeat, the CUMULATIVE time of incremental update + scoring of 2 x 16,000 test images over all
  cases (K1, K5, K10 step; 5q), which is not separable into a learning time. A post hoc micro-benchmark of the NCM
  incremental update alone is added (this session, shared host, labelled).
- Weight memory: arithmetic from the arm configuration (DIM = 2048 input bits, 40 classes, NPC, W).
- Energy: chip UPPER BOUND = maximum rail power of the AKD1500 (datasheet brainchip2026akd1500ds, PCIe variant V1.4,
  Table 25, pp. 43-44, read from sources/BrainChip_AKD1500_PCIe_datasheet_V1.4.txt) x measured fit wall time; and a
  'typical' figure = 0.25 W (AKD1500 M.2 card datasheet V0.1 preliminary, sec. 3.1 'chip power, typical application,
  400 MHz'; refs.json brainchip2026m2ds) x time, which is NOT a bound. Pre-V7 host RAPL measurements are copied with
  their scope (CPU package-0 only; SAMPLE V2 configuration, W = 30; exploratory)."""
import time
import numpy as np
from _common import *

DS_TXT = f'{REPO}/sources/BrainChip_AKD1500_PCIe_datasheet_V1.4.txt'
# Table 25 maxima (V, A), transcribed from DS_TXT lines ~1638-1665 and asserted present below
RAILS = {'VDD08 core': (0.84, 2.0), 'VDE18 1.8V IO': (1.89, 0.310), 'VP08': (0.86, 0.0763),
         'VPTX008': (0.86, 0.0338), 'VPTX108': (0.86, 0.0338), 'VPH33 (x2 lane)': (3.56, 0.0378), 'PLL VDDAVDPLL': (0.84, 0.005)}
P_TYP_M2 = 0.25


def main():
    txt = open(DS_TXT).read()
    for s in ('Table 25 : Power', '2.0', '310', '76.3', '33.8', '37.8', '0.84', '3.56', '1.89'):
        assert s in txt, s
    P_max = sum(v * a for v, a in RAILS.values()); P_max_once = P_max - 0.86 * 0.0338
    S = load_json(SUMMARY); eff = S['efficiency']
    times = {}
    for arm in ('F', 'F_sw', 'F1', 'F1_sw', 'C10', 'C10_sw'):
        pa = eff['per_arm'][arm]
        times[arm] = {cs: dict(base_s=v['mean_s_per_session'][0], incremental_s=v['mean_s_per_session'][1:]) for cs, v in pa.items()}
    # per-fold spread of F K5 step
    fK5 = []
    for f in FOLDS:
        T = [r['fit_s'] for r in load_json(f'{RUNS}/EOC_f{f}/arms/F_timing.json') if r['K'] == 5 and r['mode'] == 'step']
        fK5.append(np.mean(T, 0))
    fK5 = np.array(fK5)
    # host heads: base-session construction ('init_*') per fold, and cumulative per-repeat time
    HEADS = ['ncm', 'binproto', 'cl2n', 'teen', 'teen_default', 'logreg', 'logreg_default', 'nn1', 'ncm_cont', 'fecam_cont', 'slda']
    host = {}
    for tag in ('host_aug', 'host_plain'):
        H = {h: dict(init_s_per_fold=[], cumulative_s_per_repeat_fold_mean=[]) for h in HEADS}
        for f in FOLDS:
            t = load_json(f'{RUNS}/EOC_f{f}/host/{tag}_timing.json')
            for h in HEADS:
                H[h]['init_s_per_fold'].append(t['init'][f'init_{h}']); H[h]['cumulative_s_per_repeat_fold_mean'].append(float(np.mean([r.get(h, 0.0) for r in t['reps']])))
        host[tag] = {h: dict(constructor_s_mean=float(np.mean(v['init_s_per_fold'])), constructor_s_range=[min(v['init_s_per_fold']), max(v['init_s_per_fold'])],
                             cumulative_update_plus_scoring_s_per_repeat=float(np.mean(v['cumulative_s_per_repeat_fold_mean'])))
                     for h, v in H.items()}
    host['note'] = ('constructor_s = time of the head constructor only (once per fold). It is NOT a base-learning time: the '
                    'base class means of NCM/binary prototype/TEEN are computed in the shared Ctx object before timing starts, '
                    'and logistic regression fits at scoring time, so e.g. NCM shows ~4 microseconds. cumulative = incremental '
                    'updates + scoring test_30 and test_45 (32,000 images) for every session of K1, K5, K10 step and the 5q '
                    'sequence (8 sessions per repeat); a "_default" head that shares the tuned instance shows ~0. Not a learning time.')
    # post hoc micro-benchmark: NCM incremental session (5 new classes x 25 augmented vectors -> cosine class means)
    z = np.load(f'{RUNS}/EOC_f0/feat/f_clite.npz'); Fnp, Faug = z['Fnp'], z['Fnp_aug']
    idx = np.arange(25)[:5]
    X = [np.concatenate([Fnp[i * 200 + idx], Faug[i * 200 + idx].reshape(-1, 2048)]).astype(np.float64) for i in range(5)]
    ts = []
    for _ in range(300):
        t0 = time.perf_counter(); P = np.stack([x.mean(0) for x in X]); P /= np.linalg.norm(P, axis=1, keepdims=True); ts.append(time.perf_counter() - t0)
    Ftr, ytr = z['Ftr'], z['ytr']; tb = []
    for _ in range(20):
        t0 = time.perf_counter(); Xb = Ftr.astype(np.float64); Pb = np.stack([Xb[ytr == c].mean(0) for c in range(NB)])
        Pb /= np.linalg.norm(Pb, axis=1, keepdims=True); tb.append(time.perf_counter() - t0)
    with open('/proc/loadavg') as fh:
        load = fh.read().split()[:3]
    ncm_bench = dict(base_session_median_s=float(np.median(tb)), base_n=20, median_s=float(np.median(ts)), p90_s=float(np.percentile(ts, 90)), n=300, loadavg=load,
                     label='POST HOC micro-benchmark, this session, shared host under load (another session active); '
                           'base: class means of the 5,600 fold-0 base vectors (35 classes); incremental: numpy float64 class means of 5 x 25 vectors (2048-d) + L2 normalisation; order of magnitude only')
    # memory
    DIM, NC = 2048, 40
    Wv = [load_json(f'{RUNS}/EOC_f{f}/feat/f_clite.json')['W_vendor'] for f in FOLDS]
    mem = dict(DIM_bits=DIM, classes=NC, W_vendor_per_fold=Wv,
               rule_F_NPC10_bits=NC * 10 * DIM, rule_F1_NPC1_bits=NC * 1 * DIM,
               rule_F_NPC10_KiB=NC * 10 * DIM / 8 / 1024, rule_F1_KiB=NC * DIM / 8 / 1024,
               rule_F_sparse_index_bits=dict(per_fold=[NC * 10 * w * 11 for w in Wv],
                                             note='if only the W active positions were stored as 11-bit indices; the device storage format is not documented here'),
               ncm_float32_bits=NC * DIM * 32, ncm_float32_KiB=NC * DIM * 4 / 1024,
               ncm_sum_uint16_plus_count_bits=NC * (DIM * 16 + 32),
               binary_prototype_bits=NC * DIM, binary_prototype_KiB=NC * DIM / 8 / 1024,
               note='dense weight storage only; excludes threshold_learning and plasticity state of the rule (per unit) and the '
                    'backbone; NCM needs per-class counts (or sums) to add classes incrementally. The AKD1500 M.2 datasheet lists 1 MB on-chip memory.')
    # energy bounds
    def bound(t):
        return dict(time_s=t, upper_bound_J=P_max * t, typical_J_not_a_bound=P_TYP_M2 * t)
    en = dict(P_max_W=P_max, P_max_W_VPTX_counted_once=P_max_once, rails_max=RAILS, P_typical_W=P_TYP_M2,
              source_max='brainchip2026akd1500ds: AKD1500 PCIe datasheet V1.4, Table 25 (pp. 43-44), maximum current x maximum '
                         'voltage per rail, summed (chip package only; no card regulators, no host). Local copy '
                         'sources/BrainChip_AKD1500_PCIe_datasheet_V1.4.{pdf,txt}',
              source_typ='brainchip2026m2ds: AKD1500 M.2 Development Card datasheet V0.1 (preliminary), sec. 3.1: "AKD1500 chip power '
                         'is 250mW typical at 400MHz" (local copy sources/brainchip_m2/)',
              F_K5_step_base=bound(times['F']['K5_step']['base_s']), F_K5_step_incremental=bound(times['F']['K5_step']['incremental_s'][0]),
              F_K1_step_incremental=bound(times['F']['K1_step']['incremental_s'][0]), F_K10_step_incremental=bound(times['F']['K10_step']['incremental_s'][0]),
              F_K5_seq_per_session=bound(float(np.mean(times['F']['K5_seq']['incremental_s']))),
              caveats=['Bound assumes the chip draws at most its datasheet maximum during the whole measured fit wall time; the '
                       'wall time includes host driver and PCIe transfer, so the chip-side bound is loose (conservative).',
                       'Excludes host CPU energy spent driving the fit, card-level regulator losses and the backbone forward pass.',
                       'No V7 power or energy was measured (chip power unreadable on this host; protocol §11.10).'])
    rapl = dict(label='EXPLORATORY, PRE-V7 measurement (not V7 protocol): SAMPLE dataset, V2 confirmatory splits s5..s9, from-scratch '
                      'B0-type backbone, edge layer NPC = 10, W = 30, learning competition 0.1, 10 repeats per phase; the card model '
                      'is not recorded in the energy files',
                scope='Intel RAPL package-0 (CPU core + uncore) only; card, DRAM, chipset and PSU excluded',
                path_A='on-chip learning (fit on the card)', path_B='on-chip forward pass to features + host NCM',
                full_training_set=load_json(f'{REPO}/docs/paper/evidence/methods_v2/energy_v2_bounds.json')['summary']['tam'],
                five_shot=load_json(f'{REPO}/docs/paper/evidence/methods_v2/energy_v2_bounds.json')['summary']['5atis'],
                reading='host_dJ = CPU-package J(A) - J(B), [mean, t(4) 95% CI], n = 5 splits: positive means the on-chip-learning '
                        'path used more host CPU energy. bound_pkg/bound_pkg_once subtract 2.53/2.50 W x T_B (card at datasheet maximum '
                        'during B, >= 0 during A): a lower bound on the (host + chip) difference A - B. bound_slot uses the 25 W slot limit.',
                earlier_summary_v1=load_json(f'{REPO}/docs/paper/evidence/energy/summary.json')['phases'],
                sources=['docs/paper/evidence/energy_v2/s5..s9.json, summary.json', 'docs/paper/evidence/methods_v2/energy_v2_bounds.json (exp/energy_v2_bounds.py)',
                         'docs/paper/evidence/energy/summary.json (first, uncorrected protocol; superseded by energy_v2)'])
    out = dict(label='Cost-table inputs; learning times registered descriptive (§11.10); memory arithmetic and energy bounds post hoc; '
                     'RAPL numbers exploratory pre-V7', learning_times_s=times, F_K5_step_per_fold=dict(base_s=fK5[:, 0].tolist(), incremental_s=fK5[:, 1].tolist()),
               fit_timing_fold0=eff['fit_timing_fold0'], host_heads=host, ncm_incremental_microbenchmark=ncm_bench,
               weight_memory=mem, energy_chip_bounds=en, energy_host_rapl_preV7=rapl,
               inputs={'summary_EOC.json_sha256': sha(SUMMARY), 'datasheet_txt_sha256': sha(DS_TXT)})
    print(write('a4_cost_inputs.json', out))
    print('Pmax', P_max, P_max_once); print(json.dumps(clean({k: v for k, v in en.items() if k.startswith('F_')}), indent=0))
    print(json.dumps(clean(times['F']), indent=0)[:600]); print(json.dumps(clean(times['F_sw']), indent=0)[:600])
    print(fK5[:, 0].min(), fK5[:, 0].max(), fK5[:, 1].min(), fK5[:, 1].max()); print(eff['fit_timing_fold0'])
    for h in ('ncm', 'teen', 'logreg', 'binproto', 'ncm_cont', 'nn1'):
        print(h, host['host_aug'][h])
    print(ncm_bench); print({k: v for k, v in mem.items() if 'KiB' in k}, Wv)


if __name__ == '__main__':
    main()
