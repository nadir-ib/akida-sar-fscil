"""Methods v2 kanit: V6 ATRNet EOC katmanlarinin (runs_v6/atr/EOC_f0..f7) onceki havuzlarla dosya ortusmesi.
V4 = runs_atrnet/ATR_EOC_s{0..5}/manifest.json (s0 duman, s1..s5 onay; exp/atrnet_pipeline.py:17).
V5 = novel_data.load_atrnet yeni-sinif havuzlari, rng [0,5005,s,0] ile yalniz dosya adi duzeyinde yeniden uretilir (goruntu okunmaz).
Dosya kimligi = (sinif, dosya adi). Cikti: docs/paper/evidence/methods_v2/v6_pool_overlap.json"""
import os, json
import numpy as np
R = '/home/umut/DEV/Radar-Classification'
ROOT = f'{R}/data_atrnet/extracted'; SUB, TRD, TED = 'EOC_depression', 'train', 'test_30'
files = lambda d, c: sorted(f for f in os.listdir(f'{ROOT}/{SUB}/{d}/{c}') if f.endswith('.tif'))

# V6 kullanilan dosyalar
v6_train, v6_test, v6_any = set(), set(), set()
for f in range(8):
    m = json.load(open(f'{R}/runs_v6/atr/EOC_f{f}/manifest.json'))
    for c, u in m['files'].items():
        for role in ('train', 'val', 'pool'):
            v6_train |= {(c, x) for x in u.get(role, [])}
        v6_test |= {(c, x) for x in u['test']}
v6_any = v6_train | v6_test


def report(trainval, test):
    return dict(trainval_unique=len(trainval), test_unique=len(test),
                trainval_in_v6_trainside=len(trainval & v6_train), trainval_in_v6_any=len(trainval & v6_any),
                test_in_v6_test=len(test & v6_test), test_in_v6_any=len(test & v6_any),
                test_in_v6_trainside=len(test & v6_train), trainval_in_v6_test=len(trainval & v6_test))


# V4
v4 = {}
for s in range(6):
    m = json.load(open(f'{R}/runs_atrnet/ATR_EOC_s{s}/manifest.json'))
    tv = {(c, x) for c, u in m['files'].items() for x in u['train'] + u['val']}
    te = {(c, x) for c, u in m['files'].items() for x in u['test']}
    v4[s] = (tv, te)
U = lambda ss, k: set().union(*[v4[s][k] for s in ss])
out = {'v6': dict(trainside_unique=len(v6_train), test_unique=len(v6_test), any_unique=len(v6_any)),
       'V4_s1_s5': report(U(range(1, 6), 0), U(range(1, 6), 1)),
       'V4_s0_s5': report(U(range(6), 0), U(range(6), 1)),
       'V4_per_split': {f's{s}': report(*v4[s]) for s in range(6)}}

# V5 yeni-sinif havuzlari (novel_data.load_atrnet ile ayni cekilis sirasi)
soc = set(os.listdir(f'{ROOT}/SOC_40classes/train')) & set(os.listdir(f'{ROOT}/SOC_40classes/test'))
eoc = set(os.listdir(f'{ROOT}/EOC_depression/train')) & set(os.listdir(f'{ROOT}/EOC_depression/test_30'))
cls = sorted(soc & eoc); perm = np.random.default_rng(2026).permutation(len(cls)); cls = [cls[i] for i in perm]
v5 = {}
for s in range(1, 6):
    known = json.load(open(f'{R}/runs_atrnet/ATR_EOC_s{s}/manifest.json'))['config']['known']
    assert cls[s * 5:(s + 1) * 5] == known
    UN = cls[30:35] if s % 2 == 1 else cls[35:40]
    rng = np.random.default_rng([0, 5005, s, 0])
    pool, te = set(), set()
    for c in UN:
        ft = files(TRD, c); fe = files(TED, c)
        pool |= {(c, ft[j]) for j in rng.choice(len(ft), min(200, len(ft)), replace=False)}
        te |= {(c, fe[j]) for j in rng.choice(len(fe), min(400, len(fe)), replace=False)}
    v5[s] = (pool, te)
p5 = set().union(*[v5[s][0] for s in v5]); t5 = set().union(*[v5[s][1] for s in v5])
out['V5_newclass_s1_s5'] = report(p5, t5)
out['V5_newclass_s1_s5']['draws_pool'] = 5 * 1000; out['V5_newclass_s1_s5']['draws_test'] = 5 * 2000
out['V5_classes'] = {'groupA_odd_splits': cls[30:35], 'groupB_even_splits': cls[35:40]}
out['notes'] = ('file id = (class, filename). trainside = base train+val and novel pool. V4 s0 is the smoke split '
                '(atrnet_pipeline.py:17) and is reported only for transparency. V5 pools re-derived from file names with '
                'the exact rng of exp/novel_data.py:59, no images read.')
os.makedirs(f'{R}/docs/paper/evidence/methods_v2', exist_ok=True)
json.dump(out, open(f'{R}/docs/paper/evidence/methods_v2/v6_pool_overlap.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'V4_per_split'}, indent=1))
