"""SAMPLE veri yukleyici — kanonik protokol + azimut-ayrik dogrulama dilimi.

Protokol (SPIE 10987, Lewis ve ark. 2019, den. 4.1-4.3):
  test = olculmus @ 17 derece elevasyon.
  17 derecedeki HICBIR veri (olculmus veya sentetik) egitime giremez.

Bu dosyanin protokole EKLEDIGI sey, makalede yok ve gerekcesi su: makale model secimini
tartismiyor, ama erken durdurma ve ogrenme orani planlamasi bir dogrulama kumesi ister.
Test kumesini bu amacla kullanmak model secimini test uzerinde yapmak demektir (denetim
bulgusu B1). Bu yuzden EGITIM havuzundan azimut-ayrik bir val dilimi ayriliyor:
  - val yalnizca OLCULMUS goruntulerden olusur (test gibi),
  - val'in azimutlari egitimde HIC gorunmez (goruntu acisina genelleme),
  - val orneklerinin sentetik ikizleri de egitimden cikarilir (test ile ayni kural).
Val, testten DAHA ZOR bir kume olur (goru acisi ayrik vs elevasyon kaymasi), yani erken
durdurma iyimser degil muhafazakar tarafta hata yapar.
"""
import os, glob, re
import numpy as np

BASE = '/home/umut/DEV/Radar-Classification/data_sample/png_images'
TEST_ELEV = '017'
VAL_FRACTION = 0.20


def _meta(path):
    b = os.path.basename(path)
    m = re.match(r'(?P<cls>[^_]+)_(?P<kind>real|synth)_(?P<cfg>[^_]+)_elevDeg_(?P<elev>\d+)_azCenter_(?P<az>\d+)_', b)
    if not m:
        raise ValueError(f"cozulemeyen dosya adi: {b}")
    d = m.groupdict()
    d['path'] = path
    d['az_i'] = int(d['az'])
    d['pair_key'] = re.sub(r'_(real|synth)_', '_X_', b)
    return d


def scan(rep='qpm'):
    """W10: sorted() — glob sirasi dosya sistemine baglidir, tasinabilir degildir."""
    out = []
    for kind in ('real', 'synth'):
        for f in sorted(glob.glob(f'{BASE}/{rep}/{kind}/*/*.png')):
            out.append(_meta(f))
    return out


def build_split(known, unknown, k_measured=1.0, rep='qpm', seed=0, val_fraction=VAL_FRACTION):
    """Kanonik bolme + azimut-ayrik val dilimi.

    k_measured: egitimdeki olculmus veri orani (SAMPLE den. 4.2'deki k).
                W8: sinif basina round(k*n) ornek secilir (Bernoulli degil), cunku
                makalenin formulu Tjm = k(Njm - Sjm) sinif basina tam sayi ister.
    """
    if not (0.0 <= float(k_measured) <= 1.0) or np.isnan(k_measured):
        raise ValueError(f"k_measured [0,1] araliginda olmali, verilen: {k_measured}")
    if set(known) & set(unknown):
        raise ValueError(f"known ve unknown kesisiyor: {sorted(set(known) & set(unknown))}")  # W1

    recs = scan(rep)
    rng = np.random.default_rng(seed)

    test = [r for r in recs if r['kind'] == 'real' and r['elev'] == TEST_ELEV and r['cls'] in known]
    unk  = [r for r in recs if r['kind'] == 'real' and r['elev'] == TEST_ELEV and r['cls'] in unknown]

    # --- VAL: egitim elevasyonlarindan, olculmus, azimut-ayrik bitisik blok (sinif basina)
    val = []
    val_az = {}
    for c in known:
        pool = sorted([r for r in recs if r['kind'] == 'real' and r['elev'] != TEST_ELEV and r['cls'] == c],
                      key=lambda r: r['az_i'])
        if not pool:
            continue
        azs = sorted({r['az_i'] for r in pool})
        nblock = max(1, int(round(len(azs) * val_fraction)))
        start = int(rng.integers(0, max(1, len(azs) - nblock + 1)))
        band = set(azs[start:start + nblock])
        val_az[c] = sorted(band)
        val += [r for r in pool if r['az_i'] in band]
    val_keys = {r['pair_key'] for r in val}

    # --- EGITIM havuzu: 17 derece DISI, bilinen siniflar, val azimutlari HARIC
    pool_real = [r for r in recs if r['kind'] == 'real' and r['elev'] != TEST_ELEV
                 and r['cls'] in known and r['pair_key'] not in val_keys]
    pool_syn = {r['pair_key']: r for r in recs
                if r['kind'] == 'synth' and r['elev'] != TEST_ELEV and r['cls'] in known}

    # W8: sinif basina tam sayi secim, tohumlu permutasyonla
    train = []
    for c in known:
        cls_pool = sorted([r for r in pool_real if r['cls'] == c], key=lambda r: r['path'])
        n_meas = int(round(float(k_measured) * len(cls_pool)))
        order = rng.permutation(len(cls_pool))
        keep_measured = set(order[:n_meas].tolist())
        for i, r in enumerate(cls_pool):
            if i in keep_measured:
                train.append(r)
            else:
                tw = pool_syn.get(r['pair_key'])
                if tw is None:
                    raise RuntimeError(f"sentetik ikiz yok: {r['pair_key']}")   # W8: sessiz geri dusus yok
                train.append(tw)

    return train, val, test, unk


def leak_check(train, val, test, unknown, known=None, unknown_cls=None):
    tr_keys = set(r['pair_key'] for r in train)
    val_keys = set(r['pair_key'] for r in val)
    leaked_val = [r['pair_key'] for r in val if r['pair_key'] in tr_keys]
    leaked_te  = [r['pair_key'] for r in test if r['pair_key'] in tr_keys or r['pair_key'] in val_keys]
    leaked_un  = [r['pair_key'] for r in unknown if r['pair_key'] in tr_keys or r['pair_key'] in val_keys]
    tr_az = {}
    for r in train:
        tr_az.setdefault(r['cls'], set()).add(r['az_i'])
    val_az = {}
    for r in val:
        val_az.setdefault(r['cls'], set()).add(r['az_i'])
    az_overlap = {c: sorted(val_az[c] & tr_az.get(c, set())) for c in val_az}
    out = {
        'n_leaked': len(leaked_te) + len(leaked_un) + len(leaked_val),
        'n_leaked_test': len(leaked_te), 'n_leaked_unknown': len(leaked_un),
        'n_leaked_val': len(leaked_val),
        'train_elevations': sorted({r['elev'] for r in train}),
        'val_elevations': sorted({r['elev'] for r in val}),
        'test_elevation': TEST_ELEV,
        'elevation_disjoint': TEST_ELEV not in {r['elev'] for r in train} | {r['elev'] for r in val},
        'train_kinds': sorted({r['kind'] for r in train}),
        'val_kinds': sorted({r['kind'] for r in val}),
        'test_kinds': sorted({r['kind'] for r in test}),
        'val_train_azimuth_overlap': {c: v for c, v in az_overlap.items() if v},
        'val_azimuth_disjoint': all(not v for v in az_overlap.values()),
        'measured_fraction_train': round(sum(r['kind'] == 'real' for r in train) / max(1, len(train)), 4),
        'measured_fraction_per_class': {},
    }
    per = {}
    for r in train:
        a, b = per.setdefault(r['cls'], [0, 0])
        per[r['cls']] = [a + (r['kind'] == 'real'), b + 1]
    out['measured_fraction_per_class'] = {c: round(a / b, 4) for c, (a, b) in sorted(per.items())}
    if known is not None and unknown_cls is not None:
        out['class_disjoint'] = not (set(known) & set(unknown_cls))       # W1
        out['classes_complete'] = bool(set(known) | set(unknown_cls))
    return out


def to_arrays(recs, classes, shuffle_seed=None):
    """W9: shuffle_seed verilirse sira karistirilir — cip ustu rekabetci ogrenici
    sunum sirasina duyarlidir ve build_split sinif-bloklu cikti verir."""
    from tensorflow import keras
    ci = {c: i for i, c in enumerate(classes)}
    if shuffle_seed is not None:
        idx = np.random.default_rng(shuffle_seed).permutation(len(recs))
        recs = [recs[i] for i in idx]
    X = np.stack([np.array(keras.utils.load_img(r['path'], color_mode='grayscale')) for r in recs])
    y = np.array([ci[r['cls']] for r in recs])
    return X[..., None].astype('uint8'), y
