"""Editor 3 (council audit 18 Nov 2026, B-06): read the 95% corrected intervals of the S3 test-set values (13.93, 12.86)
from evidence/review_pubscope/RULE_SWEEP.json. Reads only; prints pair, key, mean, ci95, n_neg."""
import json
R = json.load(open('/home/umut/DEV/Radar-Classification/docs/paper/evidence/review_pubscope/RULE_SWEEP.json'))
for k in ('test_primary', 'test_extension'):
    for c in R[k]['comparisons']:
        if c['pair'] != 'binary NCM(aug) -> F_sw_tuned': continue
        for key, v in c.items():
            if 'own_base' in key and isinstance(v, dict) and 'mean' in v:
                print(k, c['pair'], key, 'mean %.4f ci95 [%.4f, %.4f] n_neg %s/%s' % (v['mean'], *v['ci95'], v['n_neg'], v['n_folds']))
