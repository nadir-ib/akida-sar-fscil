"""E10 — SAMPLE (olculmus) ile ATRNet-SOC50 icindeki MSTAR goruntuleri arasinda goruntu ortusmesi (BETIMSEL).
Ortak siniflar: 2s1, bmp2, btr70, t72, zsu23. SAMPLE 17 derece <-> MSTAR train (17), SAMPLE 15 <-> MSTAR test (15).
Kesif (1 Ekim): iki paketleme arasinda eksen aktarimi (transpoze) ve yogunluk donusumu var; sqrt(SAMPLE).T ile
FFT dairesel capraz korelasyon (tum kaydirmalar) AYNI SINIFIN TUM MSTAR goruntulerine karsi hesaplanir.
Olcut: en iyi eslesmenin azimutu SAMPLE azimutuna <= 1 derece mi (ayni cekim) + en iyi NCC ve ikinci en iyi farki."""
import os, re, sys, json, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_sample import scan
ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted/SOC_50classes'
MAP = {'2s1': '2S1', 'bmp2': 'BMP2', 'btr70': 'BTR70', 't72': 'T72', 'zsu23': 'ZSU_23_4'}
z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
cache = {}
def mstar(cls, split):
    if (cls, split) in cache: return cache[(cls, split)]
    fs = [f for f in sorted(os.listdir(f'{ROOT}/{split}/{cls}')) if f.endswith('.tif')]
    M = np.stack([z(np.array(Image.open(f'{ROOT}/{split}/{cls}/{f}').convert('L'), np.float32)) for f in fs])
    AZ = np.array([float(re.search(r'<target_azimuth_angle>(.*?)</', open(f'{ROOT}/{split}/{cls}/{f[:-4]}.xml').read())[1].strip().rstrip('°')) for f in fs])
    cache[(cls, split)] = (fs, np.fft.rfft2(M), AZ); return cache[(cls, split)]
res = []
for x in [r for r in scan('qpm') if r['kind'] == 'real' and r['cls'] in MAP and r['elev'] in ('015', '017')]:
    fs, FM, AZ = mstar(MAP[x['cls']], 'train' if x['elev'] == '017' else 'test')
    t = z(np.sqrt(np.array(Image.open(x['path']).convert('L'), np.float32)).T)
    C = np.fft.irfft2(np.fft.rfft2(t)[None].conj() * FM, s=t.shape).max(axis=(1, 2)) / t.size
    o = np.argsort(-C); daz = abs(AZ[o[0]] - x['az_i']); daz = min(daz, 360 - daz)
    res.append(dict(cls=x['cls'], elev=x['elev'], az=x['az_i'], best=float(C[o[0]]), second=float(C[o[1]]), best_file=fs[o[0]], best_az=float(AZ[o[0]]), az_match=bool(daz <= 1.0)))
best = np.array([r['best'] for r in res]); m = np.array([r['az_match'] for r in res])
summ = dict(n_sample=len(res), frac_best_match_same_azimuth=float(m.mean()), median_best_ncc=float(np.median(best)),
            median_margin_best_minus_second=float(np.median([r['best'] - r['second'] for r in res])),
            by_class={c: dict(n=int(sum(r['cls'] == c for r in res)), frac_same_az=float(np.mean([r['az_match'] for r in res if r['cls'] == c])),
                              median_best=float(np.median([r['best'] for r in res if r['cls'] == c]))) for c in MAP},
            by_elev={e: float(np.mean([r['az_match'] for r in res if r['elev'] == e])) for e in ('015', '017')})
json.dump(dict(note='BETIMSEL ortusme olcumu (E10); donusum sqrt + transpoze kesifsel olarak bulundu', summary=summ, rows=res),
          open('docs/paper/evidence/mstar_sample_overlap.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
