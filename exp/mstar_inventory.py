"""V6 F0.5 — MSTAR SOC-10 envanteri (ATRNet-STAR SOC_50 icindeki MSTAR siniflari). Yalniz dosya/XML sayimi;
hicbir goruntu modele verilmez. Cikti: docs/paper/evidence/mstar_inventory.json"""
import os, re, json, collections
ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted/SOC_50classes'
MSTAR = ['2S1', 'BMP2', 'BRDM_2', 'BTR_60', 'BTR70', 'D7', 'T62', 'T72', 'ZIL131', 'ZSU_23_4']
FCPC_T1 = {'2S1': (299, 274), 'BMP2': (233, 196), 'BRDM_2': (298, 274), 'BTR70': (233, 196), 'BTR_60': (256, 195),
           'D7': (299, 274), 'T62': (299, 273), 'T72': (232, 196), 'ZIL131': (299, 274), 'ZSU_23_4': (299, 274)}
get = lambda t, x: (re.search(f'<{t}>(.*?)</{t}>', x) or [None, None])[1]
out = {}
for c in MSTAR:
    for split in ('train', 'test'):
        files = sorted(f for f in os.listdir(f'{ROOT}/{split}/{c}') if f.endswith('.tif'))
        suf, dep, fmt, az = collections.Counter(), collections.Counter(), collections.Counter(), []
        for f in files:
            x = open(f'{ROOT}/{split}/{c}/{f[:-4]}.xml').read()
            suf[f.split('.')[-2]] += 1; dep[get('depression_angle', x).strip()] += 1; fmt[get('format', x)] += 1
            az.append(float(get('target_azimuth_angle', x).strip().rstrip('°')))
        out.setdefault(c, {})[split] = dict(n=len(files), by_suffix=dict(suf), depression=dict(dep), format=dict(fmt),
                                            azimuth_min=min(az), azimuth_max=max(az))
    out[c]['fcpc_table1_train_test'] = FCPC_T1.get(c)
tot = {s: sum(out[c][s]['n'] for c in MSTAR) for s in ('train', 'test')}
json.dump(dict(root=ROOT, classes=MSTAR, totals=tot, per_class=out,
               note='FCPC Tablo 1 sayilari sources/Guan2025_RemoteSens_FCPC.txt:465-480 (BTR_60 ve T62 icin satirlar yeniden kontrol edilecek)'),
          open('docs/paper/evidence/mstar_inventory.json', 'w'), indent=1)
print(tot)
for c in MSTAR:
    print(c, {s: (out[c][s]['n'], out[c][s]['by_suffix'], out[c][s]['depression']) for s in ('train', 'test')}, 'FCPC', out[c]['fcpc_table1_train_test'])
