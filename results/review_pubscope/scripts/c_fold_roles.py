"""Review (pubscope) Task C: per-fold role checks from the frozen V7 manifests and artefacts (read-only).

(a) the fold's backbone was fine-tuned only on the fold's 35 base types: manifest base/new types, roles per class, the
    arrays.npz that the backbone manifest hashes (arrays_sha256), and the label ranges of Xtr/Xva in that file;
(b) no file serves two roles within a fold: file names across train/val/pool/test30/test45 of all 40 classes, and the
    pixel-hash cross-role check recorded in arrays.meta.json.
Also counts the cross-fold sharing quoted by the reviewer (pool files of a type that are base train/val files of the
same type in the other folds' manifests).
Writes docs/paper/evidence/review_pubscope/C_fold_roles.json. Run (host-only):
CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python <this file>
"""
import json, hashlib
import numpy as np
REPO = '/home/umut/DEV/Radar-Classification'
R7 = f'{REPO}/runs_v7'
ROLES = ('train', 'val', 'pool', 'test30', 'test45')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


out = dict(folds={})
M = {f: json.load(open(f'{R7}/manifests/EOC_f{f}.json')) for f in range(8)}
for f, m in M.items():
    cl = m['classes']; base, new = m['base_types'], m['new_types']
    roles_base = sorted({tuple(r for r in ROLES if r in cl[c]) for c in base})
    roles_new = sorted({tuple(r for r in ROLES if r in cl[c]) for c in new})
    names = [(n, c, r) for c, e in cl.items() for r in ROLES if r in e for n in e[r]]
    cnt = {}
    for n, c, r in names:
        cnt.setdefault(n, []).append((c, r))
    multi = {n: v for n, v in cnt.items() if len(v) > 1}
    am = json.load(open(f'{R7}/EOC_f{f}/arrays.meta.json'))
    bm = json.load(open(f'{R7}/EOC_f{f}/B1ft/manifest.json'))
    npz_sha = sha256(f'{R7}/EOC_f{f}/arrays.npz')
    z = np.load(f'{R7}/EOC_f{f}/arrays.npz')
    ytr, yva = z['ytr'], z['yva']
    out['folds'][f] = dict(
        n_base=len(base), n_new=len(new), base_new_disjoint=not (set(base) & set(new)), new_is_group_f=new == m['groups'][f],
        roles_of_base_types=roles_base, roles_of_new_types=roles_new,
        new_types_have_train_or_val=any(r in cl[c] for c in new for r in ('train', 'val')),
        n_file_entries=len(names), n_distinct_files=len(cnt), files_in_two_roles=len(multi),
        arrays_meta_pixel_dups_within_role=am.get('pixel_dups_within_role'),
        arrays_npz_sha256=npz_sha, arrays_npz_sha_eq_meta=npz_sha == am.get('npz_sha256'),
        backbone_arrays_sha256_eq_npz=bm['arrays_sha256'] == npz_sha, backbone_n_base=bm['n_base'],
        backbone_n_train_aug=bm['n_train_aug'], backbone_n_val=bm['n_val'],
        ytr_range=[int(ytr.min()), int(ytr.max())], ytr_n=int(len(ytr)), ytr_classes=int(len(np.unique(ytr))),
        yva_range=[int(yva.min()), int(yva.max())], yva_n=int(len(yva)),
        base_labels_are_ids_0_34=[cl[c]['id'] for c in base] == list(range(35)))
# cross-fold sharing: pool files of type t (fold where t is new) vs train/val of t in other folds
shared, per_type = 0, {}
for f, m in M.items():
    for t in m['new_types']:
        pool = set(m['classes'][t]['pool'])
        tv = set()
        for g, mg in M.items():
            if g != f:
                e = mg['classes'][t]; tv |= set(e.get('train', [])) | set(e.get('val', []))
        per_type[t] = len(pool & tv); shared += len(pool & tv)
same_draw = all(M[g]['classes'][t]['train'] == M[h]['classes'][t]['train']
                for t in M[0]['classes'] for g in range(8) for h in range(8) if 'train' in M[g]['classes'][t] and 'train' in M[h]['classes'][t])
out['cross_fold'] = dict(pool_files_shared_with_own_train_val_in_other_folds=shared, n_pool_files=8 * 5 * 200,
                         base_train_lists_identical_across_folds=same_draw, per_type_min=min(per_type.values()), per_type_max=max(per_type.values()))
out['all_folds_ok'] = all(v['base_new_disjoint'] and v['new_is_group_f'] and not v['new_types_have_train_or_val'] and
                          v['files_in_two_roles'] == 0 and v['backbone_arrays_sha256_eq_npz'] and v['ytr_range'] == [0, 34] and
                          v['ytr_classes'] == 35 and v['yva_range'][1] <= 34 and v['backbone_n_base'] == 35
                          for v in out['folds'].values())
json.dump(out, open(f'{REPO}/docs/paper/evidence/review_pubscope/C_fold_roles.json', 'w'), indent=1)
for f, v in out['folds'].items():
    print(f, {k: v[k] for k in ('roles_of_base_types', 'roles_of_new_types', 'files_in_two_roles', 'n_distinct_files', 'backbone_arrays_sha256_eq_npz',
                                'ytr_range', 'ytr_n', 'yva_range', 'yva_n', 'backbone_n_train_aug', 'arrays_meta_pixel_dups_within_role')})
print(out['cross_fold'], 'ALL OK' if out['all_folds_ok'] else 'FAIL')
