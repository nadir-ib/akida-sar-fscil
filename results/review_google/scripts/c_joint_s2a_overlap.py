"""Reviewer item S2a (post hoc, read-only): what the 3,475 'shared type+azimuth' kept pool files of addendum V7-J are.

For every fold f and every new type c of G_f: kept pool files = fold-manifest pool of c minus JOINT train/val of c
(the addendum rule). A kept file is 'shared' if a JOINT-*train* file of the same type has the same azimuth (the addendum
count; 15 deg depression everywhere). For each shared file we compare it with its same-azimuth JOINT-train counterparts:
  - band / polarisation from the file name AND from the ATRNet-STAR XML annotation (<band>, <polarization>,
    <target_azimuth_angle>, <depression_angle>, <scene_name>), which must agree;
  - nearest-counterpart class: 'same band+pol (other instance id)', 'pol only differs', 'band only differs', 'both differ';
  - pixel identity: sha1 of the uint8 image (same hash function as build_slice.pixel_hashes / v7_data.load_roles),
    against every JOINT train/val image of ANY type;
  - near-duplicate screen: max Pearson r of the pool image with its same-azimuth counterparts.
Images are read from the frozen arrays (runs_v7/EOC_f*/arrays.npz Xnp, runs_v7/JOINT/arrays.npz Xtr/Xva); no test key read.
Output: docs/paper/evidence/review_google/C_joint_s2a.json
"""
import os, sys, json, hashlib, re
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET
import numpy as np

REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp')
import v7_common as vc
import v7_data as vd

OUT = f'{REPO}/docs/paper/evidence/review_google/C_joint_s2a.json'
ROOT = f'{vc.DATA_ROOT}/{vc.EOC}'


def xml_meta(split, cls, name):
    t = ET.parse(f'{ROOT}/{split}/{cls}/{name[:-4]}.xml').getroot()
    s = t.find('sensor')
    g = lambda k: s.find(k).text.strip()
    return dict(band=g('band'), pol=g('polarization'), dep=int(g('depression_angle').rstrip('°')),
                az=int(g('target_azimuth_angle').rstrip('°')), scene=t.find('scene/scene_name').text.strip())


def sha1(x):
    return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()


def main():
    mj = vd.load_manifest(f'{vc.RUNS}/manifests/JOINT.json')
    zj = np.load(f'{vc.RUNS}/JOINT/arrays.npz')
    Xjt, Xjv = zj['Xtr'], zj['Xva']
    rjt = vd.role_paths(mj, vc.DATA_ROOT, 'train'); rjv = vd.role_paths(mj, vc.DATA_ROOT, 'val')
    jt_row = {(p.split('/')[-2], n): i for i, (p, _, n) in enumerate(rjt)}
    all_joint_hash = {sha1(x) for x in Xjt} | {sha1(x) for x in Xjv}
    xml_mismatch, n_xml = [], 0
    split_of = vd.SPLIT
    tot = Counter(); multi = Counter(); scenes = Counter(); per_fold = {}
    ids_shared = 0; corr_same, corr_closest = [], []
    az_noninteger = 0
    shared_trval = 0
    for f in range(8):
        mf = vd.load_manifest(f'{vc.RUNS}/manifests/EOC_f{f}.json')
        zf = np.load(f'{vc.RUNS}/EOC_f{f}/arrays.npz'); Xnp = zf['Xnp']
        prow = vd.role_paths(mf, vc.DATA_ROOT, 'pool')
        assert len(prow) == len(Xnp)
        fc = Counter()
        for i, (p, lab, n) in enumerate(prow):
            c = p.split('/')[-2]; ej = mj['classes'][c]
            if n in set(ej['train']) | set(ej['val']):
                continue
            fc['kept'] += 1
            b, pol, dep, az, iid = vc.parse_name(n)
            xm = xml_meta(split_of['pool'], c, n); n_xml += 1
            if (xm['band'], xm['pol'], xm['dep'], xm['az']) != (b, pol, dep, az):
                xml_mismatch.append(n)
            if sha1(Xnp[i]) in all_joint_hash:
                fc['pixel_identical_to_any_joint_trval'] += 1
            cps = [m for m in ej['train'] if vc.parse_name(m)[3] == az]
            cpv = [m for m in ej['val'] if vc.parse_name(m)[3] == az]
            if cps or cpv:
                shared_trval += 1
            if not cps:
                continue
            fc['shared'] += 1
            kinds = set()
            for m in cps:
                bm, pm, dm, am, im = vc.parse_name(m)
                assert dm == dep == 15 and am == az
                kinds.add('same_band_pol' if (bm == b and pm == pol) else 'pol_only' if bm == b else
                          'band_only' if pm == pol else 'both')
                ids_shared += int(im == iid)
                xc = xml_meta(split_of['train'], c, m); n_xml += 1
                if (xc['band'], xc['pol'], xc['dep'], xc['az']) != (bm, pm, dm, am):
                    xml_mismatch.append(m)
                scenes['same_scene' if xc['scene'] == xm['scene'] else 'diff_scene'] += 1
            for k in kinds:
                multi[k] += 1
            nearest = next(k for k in ('same_band_pol', 'pol_only', 'band_only', 'both') if k in kinds)
            fc['nearest_' + nearest] += 1
            # near-duplicate screen
            a = Xnp[i, ..., 0].astype(np.float64).ravel(); a = (a - a.mean()) / (a.std() + 1e-12)
            rs = []
            for m in cps:
                bvec = Xjt[jt_row[(c, m)], ..., 0].astype(np.float64).ravel(); bvec = (bvec - bvec.mean()) / (bvec.std() + 1e-12)
                rs.append(float(a @ bvec / len(a)))
            corr_same.append(max(rs))
            # same band+pol counterparts, if any (closest analogue of a repeat capture)
            sb = [r for r, m in zip(rs, cps) if vc.parse_name(m)[:2] == (b, pol)]
            if sb:
                corr_closest.append(max(sb))
        per_fold[f] = dict(fc); tot.update(fc)
    cs, cc = np.array(corr_same), np.array(corr_closest)
    q = lambda v: {k: float(x) for k, x in zip(('min', 'p50', 'p95', 'p99', 'max'), np.quantile(v, [0, .5, .95, .99, 1]))} if len(v) else None
    res = dict(label='post hoc reviewer check S2a, read-only',
               name_format="BAND_POL_DEP_AZ_ID.tif (v7_common.NAME_RE), e.g. KU_HH_15_110_249295.tif; azimuth = integer degrees",
               azimuth_semantics='exact integer equality of the annotated target azimuth (file name == XML <target_azimuth_angle>); '
                                 'all values on the 5-degree grid; no binning is applied in the overlap count',
               xml_checked=n_xml, xml_name_mismatch=len(xml_mismatch), xml_mismatch_examples=xml_mismatch[:5],
               totals=dict(tot), per_fold=per_fold,
               shared_if_train_or_val_counted=shared_trval,
               nearest_counterpart_definition='per shared file, the closest JOINT-train same-azimuth counterpart in the order '
                                              'same band+pol (other id) < pol only differs < band only differs < both differ',
               files_with_at_least_one_counterpart_of_kind=dict(multi),
               counterpart_pairs_scene=dict(scenes), counterpart_pairs_same_instance_id=ids_shared,
               max_pearson_r_to_same_az_counterparts=q(cs),
               max_pearson_r_to_same_az_same_band_pol_counterparts=q(cc), n_with_same_band_pol_counterpart=int(len(cc)),
               frac_r_ge_0p95=float((cs >= 0.95).mean()), frac_r_ge_0p99=float((cs >= 0.99).mean()))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
