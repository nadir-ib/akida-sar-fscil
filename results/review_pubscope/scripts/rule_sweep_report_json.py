"""Assemble RULE_SWEEP.json from the grid, extension, test-run, analysis and diagnostic outputs (no computation)."""
import json, hashlib, glob, os
D = '/home/umut/DEV/Radar-Classification/docs/paper/evidence/review_pubscope'
L = lambda p: json.load(open(f'{D}/{p}'))
G, X = L('rule_sweep_grid.json'), L('rule_sweep_grid_ext.json')
T1, T2 = L('test_runs_F_sw_tuned.json'), L('test_runs_F_sw_tuned_ext.json')
A1, A2 = L('work/analysis_F_sw_tuned.json'), L('work/analysis_F_sw_tuned_ext.json')
P = L('pseudo_frontier_diag.json')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
out = dict(
    label='POST HOC (review_pubscope): AkidaUnsupervised rule tuned on the host D-TUNE pseudo-incremental base split '
          '(software backend), evaluated as arm F_sw on test_30. Matched-base figures use an oracle operating point.',
    registered=G['registered'],
    selection=G['selection'],
    grid_primary=G['grid'], grid_extension=X['grid'], extension_reason=X['reason'],
    chosen_primary={f: dict(cfg=v['chosen'], W=v['chosen_W'], pseudo_HA=v['chosen_HA'], pseudo_base=v['chosen_base'],
                            pseudo_new=v['chosen_new'], registered_pseudo=v['registered'],
                            registered_rank_stage1=v['registered_rank_stage1'], registered_rank_all=v['registered_rank_all'],
                            stage1_best=v['stage1_best'], n_tied=v['stage2_n_tied']) for f, v in G['folds'].items()},
    chosen_extension={f: dict(cfg=v['chosen'], W=v['chosen_W'], pseudo_HA=v['chosen_HA'], pseudo_base=v['chosen_base'],
                              pseudo_new=v['chosen_new'], registered_rank_all=v['registered_rank_all'],
                              chosen_on_edge=v['chosen_on_edge'], n_tied=v['n_tied']) for f, v in X['folds'].items()},
    sanity_check=dict(description='registered config re-run with the sweep code vs runs_v7/EOC_f*/arms/F_sw_scores.npz K5 acq',
                      **T1['reproduction'], also='final weight SHA, init SHA and shots identical to F_sw.json for fold 0 reps 0-2'),
    test_primary=dict(levels=A1['levels'], comparisons=A1['comparisons'], common_base_targets=A1['common_base_targets'], checks=A1['checks']),
    test_extension=dict(levels=A2['levels'], comparisons=A2['comparisons'], checks=A2['checks']),
    pseudo_frontier_diagnostic=P,
    runtime_s=dict(tune_primary=G['runtime_s'], tune_extension=X['runtime_s'], test_primary=T1['wall_s'],
                   test_extension=T2['wall_s'], analysis=[A1['wall_s'], A2['wall_s']]),
    files=dict(scores={os.path.basename(p): sha(p) for p in sorted(glob.glob(f'{D}/scores/*.npz'))},
               scripts={os.path.basename(p): sha(p) for p in sorted(glob.glob(f'{D}/scripts/*.py'))}))
json.dump(out, open(f'{D}/RULE_SWEEP.json', 'w'), indent=1, default=float)
print('ok', os.path.getsize(f'{D}/RULE_SWEEP.json'))
