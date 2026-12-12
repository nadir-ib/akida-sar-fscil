"""P6 ortak veri: gercekten gorulmemis (bilinmeyen) siniflar + deterministik atis secimi.
FROZEN_PROTOCOL_V3_P6.md. Dort yontem (cip, NCM, Ft-CNN, Oracle) AYNI atislari buradan alir."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_sample import build_split, scan, to_arrays, TEST_ELEV

KS = (1, 5, 10)


def load(run_dir):
    C = json.load(open(run_dir + '/manifest.json'))['config']
    if C.get('dataset') in ('ATRNetV6', 'MSTARV6'):
        d = np.load(run_dir + '/arrays.npz')
        return dict(C=C, KN=C['known'], UN=C['unknown'], **{k: d[k] for k in d.files}, pool_elev=None)
    if str(C.get('dataset', '')).startswith('ATRNet'):
        return load_atrnet(run_dir, C)
    KN, UN = C['known'], C['unknown']
    d = np.load(run_dir + '/arrays.npz')
    tr, va, te, un = build_split(KN, UN, k_measured=C['k_measured'], seed=C['seed'])
    Xun, yun = to_arrays(un, UN)
    assert Xun.shape == d['Xun'].shape and np.array_equal(Xun, d['Xun']), \
        "Xun yeniden uretilemedi — kosu durduruldu"
    pool = [r for r in scan('qpm') if r['kind'] == 'real' and r['elev'] != TEST_ELEV and r['cls'] in UN]
    un_keys = {r['pair_key'] for r in un}
    assert not ({r['pair_key'] for r in pool} & un_keys), "yeni-sinif egitim/test kesisiyor"
    assert not (set(C['known']) & set(UN)), "sinif kesisimi"
    Xnp, ynp = to_arrays(pool, UN)
    return dict(C=C, KN=KN, UN=UN, Xtr=d['Xtr'], ytr=d['ytr'], Xva=d['Xva'], yva=d['yva'],
                Xte=d['Xte'], yte=d['yte'], Xun=Xun, yun=yun, Xnp=Xnp, ynp=ynp,
                pool_elev=sorted({r['elev'] for r in pool}))


def shots(ynp, seed, rep, K):
    """(tekrar, K) basina deterministik; baska hicbir RNG akisina bagli degil."""
    rng = np.random.default_rng([seed, 6006, rep, K])
    return {int(c): rng.choice(np.where(ynp == c)[0], K, replace=False).tolist()
            for c in sorted(set(ynp.tolist()))}


def seq_order(seed, rep, n=5):
    return np.random.default_rng([seed, 6007, rep]).permutation(n).tolist()


ATR_ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted'
ATR_SET = {'EOC': ('EOC_depression', 'train', 'test_30'), 'SOC': ('SOC_40classes', 'train', 'test')}


def load_atrnet(run_dir, C):
    """FROZEN_PROTOCOL_V5_NPC EK: taban = bolmenin 5 sinifi; yeni = kullanilmayan 10 siniftan grup A (tek) / B (cift)."""
    from PIL import Image
    sub, trd, ted = ATR_SET[C['setting']]
    soc = set(os.listdir(f'{ATR_ROOT}/SOC_40classes/train')) & set(os.listdir(f'{ATR_ROOT}/SOC_40classes/test'))
    eoc = set(os.listdir(f'{ATR_ROOT}/EOC_depression/train')) & set(os.listdir(f'{ATR_ROOT}/EOC_depression/test_30'))
    cls = sorted(soc & eoc); perm = np.random.default_rng(2026).permutation(len(cls)); cls = [cls[i] for i in perm]
    assert cls[C['split'] * 5:(C['split'] + 1) * 5] == C['known'], "V4 sinif bolmesi yeniden uretilemedi"
    UN = cls[30:35] if C['split'] % 2 == 1 else cls[35:40]
    assert not (set(UN) & set(C['known']))
    rng = np.random.default_rng([0, 5005, C['split'], 0 if C['setting'] == 'EOC' else 1])
    def pick(d, c, n):
        f = sorted(x for x in os.listdir(f'{ATR_ROOT}/{sub}/{d}/{c}') if x.endswith('.tif'))
        return [f[j] for j in rng.choice(len(f), min(n, len(f)), replace=False)]
    def load_imgs(d, c, names):
        return np.stack([np.array(Image.open(f'{ATR_ROOT}/{sub}/{d}/{c}/{n}').convert('L')) for n in names])[..., None].astype('uint8')
    Xnp, ynp, Xun, yun = [], [], [], []
    for i, c in enumerate(UN):
        tr, te = pick(trd, c, 200), pick(ted, c, 400)
        assert not (set(tr) & set(te))
        Xnp.append(load_imgs(trd, c, tr)); ynp += [i] * len(tr)
        Xun.append(load_imgs(ted, c, te)); yun += [i] * len(te)
    d = np.load(run_dir + '/arrays.npz')
    return dict(C=C, KN=C['known'], UN=UN, Xtr=d['Xtr'], ytr=d['ytr'], Xva=d['Xva'], yva=d['yva'],
                Xte=d['Xte'], yte=d['yte'], Xun=np.concatenate(Xun), yun=np.array(yun),
                Xnp=np.concatenate(Xnp), ynp=np.array(ynp), pool_elev=[trd])
