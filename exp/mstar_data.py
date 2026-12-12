"""V6 F4.3 — MSTAR-FSCIL veri dizini (PLAN_V3_ARENA §3.4; FCPC Remote Sens 17:3518 Tablo 1 protokolu).
Taban (oturum 1, tam veri, 17 derece): BTR70, 2S1, BRDM2, BMP2(SN_9563 = sonek .000).
Artimli oturumlar (1-way 5-shot, SABIT sira): ZIL131, T62, D7, BTR60, T72(SN_132 = sonek .015), ZSU234.
Test: ayni serilerin 15 derece goruntuleri (tumu).
SAPMA (FCPC'den): FCPC 15 dereceyi DOGRULAMA olarak kullaniyor; burada dogrulama, taban egitiminden sinif basina
%20'lik BITISIK azimut bandi (SAMPLE A34 kurali) — 15 derece hicbir karar icin okunmaz.
Kaynak: ATRNet-STAR SOC_50 icindeki MSTAR (slant_range_uint8, 128x128). Seri eslemesi: evidence/mstar_inventory.json.
DONDURMA (F3) ONCESI KOSULMAZ: test goruntulerini okur."""
import os, re, json, argparse, hashlib
import numpy as np
from PIL import Image

ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted/SOC_50classes'
BASE = [('BTR70', '004'), ('2S1', '000'), ('BRDM_2', '001'), ('BMP2', '000')]
NOVEL = [('ZIL131', '025'), ('T62', '016'), ('D7', '005'), ('BTR_60', '003'), ('T72', '015'), ('ZSU_23_4', '026')]
EXPECT = {'BTR70': (233, 196), '2S1': (299, 274), 'BRDM_2': (298, 274), 'BMP2': (233, 195), 'ZIL131': (299, 274),
          'T62': (299, 273), 'D7': (299, 274), 'BTR_60': (256, 195), 'T72': (232, 196), 'ZSU_23_4': (299, 274)}
VAL_FRAC = 0.20


def files(split, c, suf):
    return sorted(f for f in os.listdir(f'{ROOT}/{split}/{c}') if f.endswith(f'.{suf}.tif'))


def azimuth(split, c, f):
    x = open(f'{ROOT}/{split}/{c}/{f[:-4]}.xml').read()
    return float(re.search(r'<target_azimuth_angle>(.*?)</target_azimuth_angle>', x)[1].strip().rstrip('°'))


def load(split, c, names):
    return np.stack([np.array(Image.open(f'{ROOT}/{split}/{c}/{n}').convert('L')) for n in names])[..., None].astype('uint8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/home/umut/DEV/Radar-Classification/runs_v6/mstar/MSTAR_fscil')
    ap.add_argument('--seed', type=int, default=0)
    A = ap.parse_args()
    rng = np.random.default_rng([A.seed, 1717])
    out = {k: [] for k in ('Xtr', 'ytr', 'Xva', 'yva', 'Xte', 'yte', 'Xnp', 'ynp', 'Xun', 'yun')}; used = {}
    for role, lst in (('base', BASE), ('novel', NOVEL)):
        for i, (c, suf) in enumerate(lst):
            tr, te = files('train', c, suf), files('test', c, suf)
            assert (len(tr), len(te)) == EXPECT[c], f"{c} sayim {len(tr), len(te)} != {EXPECT[c]}"
            assert not (set(tr) & set(te))
            if role == 'base':
                az = np.array([azimuth('train', c, f) for f in tr]); order = np.argsort(az)
                nv = int(round(len(tr) * VAL_FRAC)); start = int(rng.integers(len(tr)))
                vi = set(order[(start + np.arange(nv)) % len(tr)].tolist())
                va = [tr[j] for j in range(len(tr)) if j in vi]; trn = [tr[j] for j in range(len(tr)) if j not in vi]
                out['Xtr'].append(load('train', c, trn)); out['ytr'] += [i] * len(trn)
                out['Xva'].append(load('train', c, va)); out['yva'] += [i] * len(va)
                out['Xte'].append(load('test', c, te)); out['yte'] += [i] * len(te)
                used[c] = dict(role='base', serial_suffix=suf, train=trn, val=va, test=te)
            else:
                out['Xnp'].append(load('train', c, tr)); out['ynp'] += [i] * len(tr)
                out['Xun'].append(load('test', c, te)); out['yun'] += [i] * len(te)
                used[c] = dict(role='novel', serial_suffix=suf, pool=tr, test=te)
    arr = {k: (np.concatenate(v) if k[0] == 'X' else np.array(v, np.int32)) for k, v in out.items()}
    os.makedirs(A.out, exist_ok=True); np.savez_compressed(f'{A.out}/arrays.npz', **arr)
    json.dump({'run_name': 'MSTAR_fscil', 'config': {'dataset': 'MSTARV6', 'known': [c for c, _ in BASE], 'unknown': [c for c, _ in NOVEL],
               'session_order': 'fixed (FCPC Tablo 1)', 'seed': A.seed, 'protocol': 'FROZEN_PROTOCOL_V6',
               'deviation': 'val = azimut-ayrik %20 bant (FCPC 15 dereceyi val kullaniyor); BMP2 9563 test 195 (FCPC 196)'},
               'files': used, 'files_sha': hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest()[:16]},
              open(f'{A.out}/manifest.json', 'w'), indent=1)
    print(f"[MSTAR] tr {len(arr['ytr'])} va {len(arr['yva'])} te {len(arr['yte'])} havuz {len(arr['ynp'])} yeni-test {len(arr['yun'])}", flush=True)
