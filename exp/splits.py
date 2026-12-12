"""On acik-kume bolmesi; her birinde uzak bilinmeyen SAYISI sabit.

UYARI (22 Eylul 2026): bu sabitleme semantik mesafeyi KONTROL ETMEZ. Yedi sinif tek
super-sinif hucresinde oldugu icin 252 olasi bilinen kumesinin hicbirinde bir sinif rol
degistiremez; 'uzak' etiketi {btr70, m35, m548} ile mantiksal olarak ozdestir. Sabitlenen
SAYIdir, BILESIM degil. Kanit: docs/paper/evidence/distance_degeneracy.json,
exp/enumerate_distance.py. Bu yuzden hicbir semantik-mesafe SONUCU raporlanmaz
(claims_inventory C8, RETRAKTE).

TAKSONOMI KAYNAGI — uydurma degil:
  B. Lewis ve ark., "A SAR dataset for ATR development: the Synthetic and Measured Paired
  Labeled Experiment (SAMPLE)", Proc. SPIE 10987, 109870H (2019), Bolum 4.2.3
  "The Super-Class Problem", Tablo 8: "Possible Super-Classes".
  Makalenin kendi ifadesi: "Two possible sets of super-class labels for the publicly
  released data ... are {tank, truck} and {wheeled, tracked}."

SEMANTIK MESAFE — yalnizca TANIM ve KISIT, sonuc degil:
  Bir bilinmeyen sinif, 2x2 super-sinif hucresi bilinen siniflardan hicbiri tarafindan
  temsil edilmiyorsa UZAK, ediliyorsa YAKIN sayilir. Bolmeler her birinde TAM 2 uzak
  bilinmeyen olacak sekilde SECILIR (rastgele cekilip sonradan etiketlenmez).

SINIRLAMA — makalede yazilmali:
  2x2 tablosu dengesiz. (Tank, Tracked) hucresi 10 sinifin 7'sini tutuyor; BTR70,
  M35 ve M548 kendi hucrelerinde yalniz. Dolayisiyla "uzak" pratikte "bilinmeyen
  kumesinde btr70/m35/m548'den ikisi var mi" demektir. Bu, mesafenin gucunu sinirlar
  ve sonucla birlikte raporlanmalidir.
"""
import json
import numpy as np

CLASSES = ['2s1','bmp2','btr70','m1','m2','m35','m548','m60','t72','zsu23']
N_KNOWN = 5
N_SPLITS = 10        # 0-4 kesif (protokol donmadan once kosuldu), 5-9 ONAYLAYICI
N_FAR = 2                 # her bolmede tam bu kadar uzak bilinmeyen
SEED = 20260917

# SAMPLE Tablo 8 — (Type, Wheeled?)
SUPERCLASS = {
    '2s1':   ('tank',  'tracked'),
    'bmp2':  ('tank',  'tracked'),
    'btr70': ('tank',  'wheeled'),
    'm1':    ('tank',  'tracked'),
    'm2':    ('tank',  'tracked'),
    'm35':   ('truck', 'wheeled'),
    'm548':  ('truck', 'tracked'),
    'm60':   ('tank',  'tracked'),
    't72':   ('tank',  'tracked'),
    'zsu23': ('tank',  'tracked'),
}
SOURCE = ("Lewis et al., Proc. SPIE 10987, 109870H (2019), Sec. 4.2.3, Table 8 "
          "'Possible Super-Classes'")


def classify(known, unknown):
    kcells = {SUPERCLASS[c] for c in known}
    near = [c for c in unknown if SUPERCLASS[c] in kcells]
    far  = [c for c in unknown if SUPERCLASS[c] not in kcells]
    return near, far


def build():
    rng = np.random.default_rng(SEED)
    seen, splits = set(), []
    tries = 0
    while len(splits) < N_SPLITS and tries < 100000:
        tries += 1
        perm = list(rng.permutation(CLASSES))
        known = tuple(sorted(perm[:N_KNOWN]))
        if known in seen:
            continue
        unknown = tuple(sorted(c for c in CLASSES if c not in known))
        near, far = classify(known, unknown)
        if len(far) != N_FAR:                 # sabit SAYIM (bilesim degil)
            continue
        seen.add(known)
        i = len(splits)
        splits.append({
            'id': i,
            'role': 'development' if i < 5 else 'confirmatory',
            'known': list(known), 'unknown': list(unknown),
            'near_unknown': near, 'far_unknown': far,
            'known_cells': sorted(f"{a}/{b}" for a, b in {SUPERCLASS[c] for c in known}),
        })
    if len(splits) < N_SPLITS:
        raise RuntimeError(f"yalnizca {len(splits)} bolme bulundu")
    return splits


if __name__ == '__main__':
    s = build()
    out = {'seed': SEED, 'classes': CLASSES, 'n_known': N_KNOWN, 'n_far': N_FAR,
           'superclass': {k: list(v) for k, v in SUPERCLASS.items()},
           'taxonomy_source': SOURCE, 'splits': s}
    with open('/home/umut/DEV/Radar-Classification/exp/splits.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(f"{len(s)} bolme, tohum {SEED}, her birinde tam {N_FAR} uzak bilinmeyen")
    print(f"  0-4 kesif  |  5-9 ONAYLAYICI (docs/paper/FROZEN_PROTOCOL.md)")
    print(f"taksonomi: {SOURCE}\n")
    for d in s:
        print(f"  split {d['id']} [{d['role'][:4]}]: bilinen    {' '.join(d['known'])}")
        print(f"            bilinmeyen {' '.join(d['unknown'])}")
        print(f"            yakin({len(d['near_unknown'])}): {' '.join(d['near_unknown'])}")
        print(f"            UZAK ({len(d['far_unknown'])}): {' '.join(d['far_unknown'])}")
    # ozellik dogrulamalari
    ks = [tuple(d['known']) for d in s]
    assert len(set(ks)) == len(ks), "bolmeler benzersiz degil"
    for d in s:
        assert len(d['known']) == N_KNOWN and len(d['unknown']) == len(CLASSES) - N_KNOWN
        assert not (set(d['known']) & set(d['unknown'])), "kesisim"
        assert set(d['known']) | set(d['unknown']) == set(CLASSES), "sinif kaybi"
        assert len(d['far_unknown']) == N_FAR, "uzak sayisi sabit degil"
        assert len(d['near_unknown']) + len(d['far_unknown']) == len(d['unknown'])
        n2, f2 = classify(d['known'], d['unknown'])
        assert n2 == d['near_unknown'] and f2 == d['far_unknown'], "yeniden hesap uyusmuyor"
    # Kesif bolmeleri DEGISMEDI mi? (onaylayici ekleme onceki 5'i bozmamali)
    import os as _o
    if _o.path.exists('/home/umut/DEV/Radar-Classification/exp/splits.json.dev5'):
        import json as _j
        old=_j.load(open('/home/umut/DEV/Radar-Classification/exp/splits.json.dev5'))['splits']
        for a,b in zip(old, s[:5]):
            assert a['known']==b['known'] and a['unknown']==b['unknown'], \
                f"KESIF BOLMESI {a['id']} DEGISTI — onaylayici gecersiz olur"
        print("  kesif bolmeleri 0-4 degismedi (dogrulandi)")
    assert sum(1 for d in s if d['role']=='confirmatory')==5
    print(f"\n  ozellik dogrulamalari x {len(s)} bolme gecti")
