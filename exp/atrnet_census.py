"""Methods v2 kanit: ATRNet-STAR EOC_depression dosya-adi sayimi (bant / polarizasyon / depresyon acisi).
Dosya adi bicimi BAND_POL_DEP_AZ_ID.tif (or. KU_HH_15_120_820815.tif). Goruntu okunmaz.
Kapsam: EOC train ve test_30 (tum siniflar ve V6'da kullanilan 40 ortak sinif), ve V6 EOC katmanlarinda fiilen kullanilan dosyalar.
Cikti: docs/paper/evidence/methods_v2/atrnet_census.json"""
import os, json, collections as C
R = '/home/umut/DEV/Radar-Classification'
ROOT = f'{R}/data_atrnet/extracted'   # exp/atrnet_pipeline_v6.py:12
E = f'{ROOT}/EOC_depression'


def parse(f):
    b, pol, dep, az, _ = f[:-4].split('_'); return b, pol, dep


def census(names):
    n = [parse(f) for f in names]
    return dict(total=len(n), band=dict(C.Counter(x[0] for x in n)), depression=dict(C.Counter(x[2] for x in n)),
                band_x_depression=dict(C.Counter(f'{x[0]}_{x[2]}' for x in n)), pol=dict(C.Counter(x[1] for x in n)))


def tifs(d, classes=None):
    cs = sorted(os.listdir(d)) if classes is None else classes
    return [f for c in cs for f in os.listdir(f'{d}/{c}') if f.endswith('.tif')]


soc = set(os.listdir(f'{ROOT}/SOC_40classes/train')) & set(os.listdir(f'{ROOT}/SOC_40classes/test'))
eoc = set(os.listdir(f'{E}/train')) & set(os.listdir(f'{E}/test_30'))
common = sorted(soc & eoc); assert len(common) == 40
out = {'dataset_root': ROOT, 'n_classes': {'train': len(os.listdir(f'{E}/train')), 'test_30': len(os.listdir(f'{E}/test_30')), 'common40': 40},
       'EOC_train_all': census(tifs(f'{E}/train')), 'EOC_test30_all': census(tifs(f'{E}/test_30')),
       'EOC_train_common40': census(tifs(f'{E}/train', common)), 'EOC_test30_common40': census(tifs(f'{E}/test_30', common))}
tr, te = set(), set()
for k in range(8):
    m = json.load(open(f'{R}/runs_v6/atr/EOC_f{k}/manifest.json'))
    for c, u in m['files'].items():
        tr |= {(c, x) for r in ('train', 'val', 'pool') for x in u.get(r, [])}; te |= {(c, x) for x in u['test']}
out['V6_EOC_used_trainside_unique'] = census([x for _, x in tr])
out['V6_EOC_used_test_unique'] = census([x for _, x in te])
out['notes'] = 'trainside = base train+val and novel pool, unique (class,file) over folds f0..f7.'
json.dump(out, open(f'{R}/docs/paper/evidence/methods_v2/atrnet_census.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
