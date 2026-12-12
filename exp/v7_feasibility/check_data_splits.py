"""V7 fizibilite F9: veri bolunmesi YALNIZ dosya adlari ve (15 derece egitim) XML ile. Hicbir goruntu (.tif) acilmaz/cozulmez;
test_30 / test_45 icin yalniz dosya ADLARI sayilir (XML de okunmaz).
Her 40 EOC tipi icin: azimut-bandi dogrulama bolmesi (bant >=40 dosya, >= %20 farkli azimut, disarida >=160) TUM baslangic
noktalarinda; havuz >=200; test_30 >=400, test_45 >=400; XML alt sinif ayristirma; K=10 edinim-ayrik shot mumkun mu.
Kullanim: check_data_splits.py OUT.json"""
import os, sys, json, math
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp')
from atrnet_pipeline_v6 import groups, ROOT   # yalniz groups() mantigi; V6 dosyasi degistirilmez

OUT = sys.argv[1]
D = f'{ROOT}/EOC_depression'
G = groups(); types = sorted(sum(G, []))
assert len(types) == 40
res = {'root': D, 'groups': G, 'v6_manifest_match': {}, 'per_class': {}, 'criteria': {
    'band_min_files': 40, 'band_min_frac_azimuths': 0.20, 'outside_min_files': 160, 'pool_min': 200, 'test30_min': 400,
    'test45_min': 400, 'K_acq': 10}}
for i in range(8):
    m = json.load(open(f'/home/umut/DEV/Radar-Classification/runs_v6/atr/EOC_f{i}/manifest.json'))
    res['v6_manifest_match'][i] = bool(m['config']['unknown'] == G[i])
tifs = lambda d, c: sorted(f for f in os.listdir(f'{D}/{d}/{c}') if f.endswith('.tif'))


def parse(f):
    b, p, dep, az, i = f[:-4].split('_'); return b, p, int(dep), int(az), i


fails = []
for idx, c in enumerate(types):
    tr = tifs('train', c); t30 = tifs('test_30', c); t45 = tifs('test_45', c)
    P = [parse(f) for f in tr]
    deps = sorted({p[2] for p in P}); az = np.array([p[3] for p in P])
    A = np.array(sorted(set(az.tolist()))); m = len(A); cnt = np.array([(az == a).sum() for a in A])
    kmin = math.ceil(0.2 * m)
    worst_out, worst_band, band_files_rng, band_k_rng = 10 ** 9, None, None, None
    band_files_all, band_k_all = [], []
    start_rng = int(np.random.default_rng([2027, 7, idx]).integers(m))
    for s in range(m):
        k = kmin
        while cnt[[(s + j) % m for j in range(k)]].sum() < 40 and k < m: k += 1
        bf = int(cnt[[(s + j) % m for j in range(k)]].sum()); out = len(tr) - bf
        band_files_all.append(bf); band_k_all.append(k)
        if out < worst_out: worst_out, worst_band = out, {'start_az': int(A[s]), 'k_az': k, 'band_files': bf}
        if s == start_rng: band_files_rng, band_k_rng, out_rng = bf, k, out
    # XML (yalniz egitim, 15 derece)
    xml_ok, sub, cls_, xml_az_mismatch, missing_xml = 0, set(), set(), 0, 0
    for f, p in zip(tr, P):
        x = f'{D}/train/{c}/{f[:-4]}.xml'
        if not os.path.exists(x): missing_xml += 1; continue
        o = ET.parse(x).getroot()
        t = o.findtext('object/type'); s_ = o.findtext('object/subclass'); k_ = o.findtext('object/class')
        a_ = o.findtext('sensor/target_azimuth_angle'); d_ = o.findtext('sensor/depression_angle')
        if t == c and s_: xml_ok += 1
        sub.add(s_); cls_.add(k_)
        if int(a_.replace('°', '')) != p[3] or int(d_.replace('°', '')) != 15: xml_az_mismatch += 1
    # K=10 edinim-ayrik: tohumlu 200'luk havuz ornegi (gosterim) ve en kotu durum alt siniri
    pool = np.random.default_rng([2027, 7, idx, 1]).choice(len(tr), min(200, len(tr)), replace=False)
    pool_distinct = len(set(az[pool].tolist()))
    srt = np.sort(cnt)[::-1]; worst_pool_distinct = int(np.searchsorted(np.cumsum(srt), 200) + 1)   # adversarial: fewest azimuths holding 200 files
    g = np.random.default_rng([2027, 7, idx, 2]); sim_min = min(len(set(az[g.choice(len(tr), 200, replace=False)].tolist())) for _ in range(10000))
    rec = {'idx': idx, 'n_train15': len(tr), 'train_depressions': deps, 'n_distinct_az': m, 'files_per_az_hist': {str(k): int((cnt == k).sum()) for k in sorted(set(cnt.tolist()))},
           'band_k_min_az': kmin, 'band_files_min_max_over_starts': [min(band_files_all), max(band_files_all)],
           'band_k_az_max_over_starts': max(band_k_all), 'band_frac_az_min': round(kmin / m, 3),
           'outside_min_over_starts': worst_out, 'worst_start': worst_band,
           'illustrative_rng_start': {'start_az': int(A[start_rng]), 'k_az': band_k_rng, 'band_files': band_files_rng, 'outside': out_rng},
           'n_test30_names': len(t30), 'n_test45_names': len(t45),
           'name_overlap_train_test30': len(set(tr) & set(t30)), 'name_overlap_train_test45': len(set(tr) & set(t45)),
           'xml_ok': xml_ok, 'xml_missing': missing_xml, 'xml_az_or_dep_mismatch': xml_az_mismatch, 'subclass': sorted(sub), 'class': sorted(cls_),
           'pool_distinct_az_seeded_example': pool_distinct, 'pool_distinct_az_adversarial_bound': worst_pool_distinct, 'pool_distinct_az_min_over_10000_random_pools': sim_min}
    ok = (worst_out >= 160 and min(band_files_all) >= 40 and len(tr) >= 200 and len(t30) >= 400 and len(t45) >= 400
          and xml_ok == len(tr) and len(sub) == 1 and xml_az_mismatch == 0 and m >= 10 and sim_min >= 10 and pool_distinct >= 10 and deps == [15]
          and rec['name_overlap_train_test30'] == 0 and rec['name_overlap_train_test45'] == 0)
    rec['pass'] = bool(ok)
    if not ok: fails.append(c)
    res['per_class'][c] = rec
pc = res['per_class'].values()
res['summary'] = {'n_classes': 40, 'fails': fails, 'pass': not fails and all(res['v6_manifest_match'].values()),
                  'min_n_train15': min(r['n_train15'] for r in pc), 'min_distinct_az': min(r['n_distinct_az'] for r in pc),
                  'max_distinct_az': max(r['n_distinct_az'] for r in pc),
                  'min_outside_over_all_starts': min(r['outside_min_over_starts'] for r in pc),
                  'min_band_files': min(r['band_files_min_max_over_starts'][0] for r in pc),
                  'max_band_files': max(r['band_files_min_max_over_starts'][1] for r in pc),
                  'min_test30_names': min(r['n_test30_names'] for r in pc), 'min_test45_names': min(r['n_test45_names'] for r in pc),
                  'min_pool_distinct_az_adversarial_bound': min(r['pool_distinct_az_adversarial_bound'] for r in pc),
                  'min_pool_distinct_az_over_10000_random_pools': min(r['pool_distinct_az_min_over_10000_random_pools'] for r in pc),
                  'max_files_per_az': max(max(int(k) for k in r['files_per_az_hist']) for r in pc),
                  'subclasses': sorted({r['subclass'][0] for r in pc})}
# alt sinif paylasimi: katman f'de yeni tipin alt sinifini paylasan taban tipleri
sc = {c: res['per_class'][c]['subclass'][0] for c in types}
res['subclass_sharing_per_fold'] = {f: {n: sorted(b for b in types if b not in G[f] and sc[b] == sc[n]) for n in G[f]} for f in range(8)}
tmp = OUT + '.tmp'; json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, OUT)
print(json.dumps(res['summary'], indent=1)); print('v6 match', res['v6_manifest_match'])
