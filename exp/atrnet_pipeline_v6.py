"""V6 F4.1 — ATRNet-STAR 8 sinif-ayrik katman veri dizinleri (PLAN_V3_ARENA §3.3).
40 ortak sinif default_rng(2027) ile 8 gruba (G0..G7, 5'er sinif) bolunur. Katman i: yeni = G_i, taban = G_{(i+1) mod 8}.
Aile EOC (birincil): egitim/havuz EOC_depression/train (15 derece), test EOC_depression/test_30.
Aile SOC (ikincil, betimsel): egitim/havuz SOC_40classes/train, test SOC_40classes/test.
Goruntu sayilari V4/V5 ile ayni: taban 200/sinif (160 egitim + 40 val), yeni havuz 200/sinif, test 400/sinif (taban ve yeni).
Cikti <out>/arrays.npz (Xtr,ytr,Xva,yva,Xte,yte = taban; Xnp,ynp = yeni havuz; Xun,yun = yeni test) + manifest.json.
Bu bicim novel_data.load ('ATRNetV6') ve a3_confirm.py (Xtr..Xte) ile uyumludur.
DONDURMA (F3) ONCESI KOSULMAZ: test goruntulerini okur."""
import os, sys, json, argparse, hashlib
import numpy as np
from PIL import Image

ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted'
FAM = {'EOC': ('EOC_depression', 'train', 'test_30'), 'SOC': ('SOC_40classes', 'train', 'test')}
N_BASE, N_NOVEL_POOL, N_TEST, VAL_FRAC = 200, 200, 400, 0.20


def groups():
    soc = set(os.listdir(f'{ROOT}/SOC_40classes/train')) & set(os.listdir(f'{ROOT}/SOC_40classes/test'))
    eoc = set(os.listdir(f'{ROOT}/EOC_depression/train')) & set(os.listdir(f'{ROOT}/EOC_depression/test_30'))
    cls = sorted(soc & eoc); assert len(cls) == 40, len(cls)
    perm = np.random.default_rng(2027).permutation(40); cls = [cls[i] for i in perm]
    return [cls[i * 5:(i + 1) * 5] for i in range(8)]


def fold(i):
    G = groups(); return G[(i + 1) % 8], G[i]          # (taban, yeni)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('family', choices=list(FAM)); ap.add_argument('fold', type=int, choices=range(8))
    ap.add_argument('--out-root', default='/home/umut/DEV/Radar-Classification/runs_v6/atr')
    A = ap.parse_args()
    sub, trd, ted = FAM[A.family]; BASE, NOVEL = fold(A.fold)
    files = lambda d, c: sorted(f for f in os.listdir(f'{ROOT}/{sub}/{d}/{c}') if f.endswith('.tif'))
    load = lambda d, c, names: np.stack([np.array(Image.open(f'{ROOT}/{sub}/{d}/{c}/{n}').convert('L')) for n in names])[..., None].astype('uint8')
    rng = np.random.default_rng([2027, A.fold, 0 if A.family == 'EOC' else 1])
    pick = lambda d, c, n: [files(d, c)[j] for j in rng.choice(len(files(d, c)), min(n, len(files(d, c))), replace=False)]
    out = {k: [] for k in ('Xtr', 'ytr', 'Xva', 'yva', 'Xte', 'yte', 'Xnp', 'ynp', 'Xun', 'yun')}; used = {}
    for i, c in enumerate(BASE):
        sel, te = pick(trd, c, N_BASE), pick(ted, c, N_TEST)
        assert not (set(sel) & set(te)), f"dosya kesisimi {c}"
        nv = int(round(N_BASE * VAL_FRAC)); va, tr = sel[:nv], sel[nv:]
        out['Xtr'].append(load(trd, c, tr)); out['ytr'] += [i] * len(tr)
        out['Xva'].append(load(trd, c, va)); out['yva'] += [i] * len(va)
        out['Xte'].append(load(ted, c, te)); out['yte'] += [i] * len(te)
        used[c] = dict(role='base', train=tr, val=va, test=te)
    for i, c in enumerate(NOVEL):
        pool, te = pick(trd, c, N_NOVEL_POOL), pick(ted, c, N_TEST)
        assert not (set(pool) & set(te)), f"dosya kesisimi {c}"
        out['Xnp'].append(load(trd, c, pool)); out['ynp'] += [i] * len(pool)
        out['Xun'].append(load(ted, c, te)); out['yun'] += [i] * len(te)
        used[c] = dict(role='novel', pool=pool, test=te)
    arr = {k: (np.concatenate(v) if k[0] == 'X' else np.array(v, np.int32)) for k, v in out.items()}
    name = f'{A.family}_f{A.fold}'; d = f'{A.out_root}/{name}'; os.makedirs(d, exist_ok=True)
    np.savez_compressed(f'{d}/arrays.npz', **arr)
    json.dump({'run_name': name, 'config': {'dataset': 'ATRNetV6', 'setting': A.family, 'fold': A.fold, 'known': BASE, 'unknown': NOVEL,
               'seed': 2027 * 10 + A.fold, 'protocol': 'FROZEN_PROTOCOL_V6'},
               'files': used, 'files_sha': hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest()[:16]},
              open(f'{d}/manifest.json', 'w'), indent=1)
    print(f"[{name}] taban {BASE} yeni {NOVEL} | tr {len(arr['ytr'])} va {len(arr['yva'])} te {len(arr['yte'])} np {len(arr['ynp'])} un {len(arr['yun'])}", flush=True)
