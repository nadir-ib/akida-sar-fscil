# akida-sar-fscil

Code and results for a manuscript under review: the experiment, verification and analysis scripts, and the registered
and post hoc analysis outputs, power traces, file lists, seeds and figure data.

Not included: the ATRNet-STAR and MSTAR images (available from their providers); the raw run outputs (features, score
matrices, weights; about 125 GB); and the study's documents (frozen protocols, deviation log, claims inventory). The raw
outputs and the documents are available from the corresponding author on reasonable request; the protocols can be
checked against the hash files (`FREEZE_*.sha256`) and their RFC 3161 and OpenTimestamps proofs in this repository.

Licence: MIT (see `LICENSE`).

## Layout

`exp/` holds the code, `results/` the analysis outputs, verification scripts, hash files and timestamp proofs,
`figures/` the figures and their data, and `runs_v7/`, `runs_v8c/` and `runs_v7_addendum*/` the run manifests and logs.
In the project, and therefore in the scripts and in the hash files, `results/` was `docs/paper/evidence/` and `figures/`
was `docs/paper/figures/`.

## Checking the freeze files

Map the paths first, for example
`sed -e 's#  docs/paper/evidence/#  results/#' -e 's#  docs/paper/figures/#  figures/#' results/v8c/FREEZE_V8C.sha256 | sha256sum -c`.

`sha256sum -c` on a `FREEZE_*.sha256` file reports the documents listed in it (protocols, addenda, verification
reports) as missing, because they are not in this repository; the remaining entries can be checked here. Two further
entries fail for known reasons: `runs_v7/EOC_f0/feat/f_clite.npz` is a raw run output (not released), and
`exp/v7_posthoc.py` was edited after the MSTAR addendum froze it (redrawn Figure 2); the frozen version is
`exp/v7_posthoc.pre_council.py`. For the same reason the experiment code's freeze check (`verify_freeze()`), which must
pass before any test image is read, needs the protocol documents, available on request.
