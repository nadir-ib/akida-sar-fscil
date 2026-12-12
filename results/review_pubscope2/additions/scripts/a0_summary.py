"""Collects the headline numbers of items 1-4 into ADDITIONS.json (run after a1..a4)."""
from _common import *
a1 = load_json(f'{OUT}/a1_five_session.json'); a2 = load_json(f'{OUT}/a2_per_type_errors.json')
a3 = load_json(f'{OUT}/a3_fold_diagnostics.json'); a4 = load_json(f'{OUT}/a4_cost_inputs.json')
L = a1['learners']; D = a1['differences_vs_ncm_aug']
pick = lambda c: dict(mean=c['mean'], lo=c['lo'], hi=c['hi'], n_neg=c['n_neg'])
out = dict(
    item1_five_session=dict(status=a1['label'], learners={k: {m: L[k][m] for m in ('acc', 'base', 'new', 'HA', 'PD', 'AvgAcc', 'AvgHA')}
                                                          for k in ('F (chip)', 'F_sw', 'host_aug:ncm', 'host_aug:ncm_cont', 'host_aug:teen', 'host_aug:cl2n', 'F1 (chip)')},
                            chip_minus_ncm={m: ([None if x is None else pick(x) for x in D['F (chip)'][m]] if isinstance(D['F (chip)'][m], list) else pick(D['F (chip)'][m]))
                                            for m in ('acc', 'base', 'new', 'HA', 'PD', 'AvgAcc', 'AvgHA')},
                            S4_check=a1['checks']['S4_final_session']),
    item2_per_type=dict(status=a2['label'], summary=a2['summary'], top_absorbers=a2['absorbers']['rows'][:5],
                        spearman_absorbers=a2['absorbers']['spearman_chip_vs_ncm']),
    item3_diagnostics=dict(label=a3['label'], primary_registered=a3['primary_theta_new']['registered_output'],
                           primary_d1_posthoc=a3['primary_theta_new']['post_hoc_additions_for_d_1'],
                           matched_base=dict(ci=a3['matched_base']['corrected_ci'], tests=a3['matched_base']['tests'],
                                             jackknife_range=a3['matched_base']['jackknife']['range_of_means'],
                                             bootstrap=a3['matched_base']['two_stage_bootstrap'], per_type=a3['matched_base']['per_type_counts'])),
    item4_cost=dict(times=a4['learning_times_s'], energy=a4['energy_chip_bounds'], memory=a4['weight_memory'],
                    ncm_bench=a4['ncm_incremental_microbenchmark'], rapl_preV7=a4['energy_host_rapl_preV7']))
print(write('ADDITIONS.json', out))
