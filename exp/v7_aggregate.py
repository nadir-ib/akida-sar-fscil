"""V7 confirmatory aggregation (c1 PLAN §4.10 as amended by FINAL_PLAN A1-A18; FROZEN_PROTOCOL_V7 §7-§14, S1-S18).

Refuses (exit 2, nothing written) unless every fold 0..7 has exactly one of DONE / FAILED and v7_common.verify_freeze()
passes for this script. D-MISS: FAILED folds are dropped (n - 1 df follows from n); fewer than 6 DONE folds ->
'confirmatory analysis not completed' (region NC, everything descriptive).

Registered analysis (unit = fold, value = mean over repeats; c = 2.5 points; K5 step = 1-step FSCIL, final session,
test_30, acquisition-distinct shots, R = 30):
  primary   theta_new = mean_f(F_seen.new - c) / mean_f(NCM_aug.new - c) with the 95% Fieller set (rho0 = 0.125, A1)
  co-primary theta_HA (per-repeat HA averaged within fold; A3), S5(a)/(b) (A2), region (v7_common.region, D-REG)
  precision (A3; expected half-width from power.json; > 0.30 or unbounded -> 'imprecise')
  key secondaries (A1, S8): mean K{5,10} (retention of the K-averaged fold accuracies), device argmax, masked readout, F1; each with its
            region; one R19 sentence when any region differs from the primary
  Holm m = 4 (A4: tested only if S5(a) holds): S7.1 TOST F - NCM(aug) Acc(all) +-2 points; S7.2 C10 vs NCM(plain) NI at
            r0; S7.3 F (HW) = F_sw band [0.9, 1/0.9], two one-sided tests, IUT p = max; S7.4 one-sided F_sw deficit vs
            NCM(aug). Mechanism clause (R8); HW-SW 'systematic' rule (A5)
  robustness rho grid + break-even rho; 'robust' = same region at every rho <= 0.20 (D-ROB)
Descriptive: independence-assuming diagnostics (two-stage bootstrap B = 20,000 with v7_common.BOOT_SEED, exact sign-flip,
sign, Wilcoxon, jackknife; they never change a region), decomposition chain with paired corrected CIs, c = 0
sensitivity, margin curves, test_45 'consistent' rule, chip and host-head tables, 5q curve (PD and Avg.HA as in Li et al.
2026, DTAC, Remote Sens. 18:527, eq. 11 and §5.3), within-new and bias sweep from the saved K5/K10 scores, R22 tie
fraction, per-type and subclass covariate, variance-components row (A11.5), HW/SW weight bit agreement against SW/SW
references (§11.3), post-run power and MDE at the observed SDs with a winner's-curse note (§11.11).
Output JSON is strict (no NaN/Infinity: null plus a '<key>_nonfinite' string).
Outputs (atomic): <out>/summary_EOC.json (+ .meta.json) and <out>/decision.json. Prints the output paths only.

Usage: v7_aggregate.py                                  (real run, after the freeze; root = runs_v7)
       v7_aggregate.py --synthetic --root DIR --out-dir DIR [--freeze-file F --freeze-repo R] [--primary-only]
                       [--boot-B N] [--no-scores] [--strict]   (tests only; --strict = real-run integrity checks)"""
import os, sys, json, math, time, argparse, itertools, warnings
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc
import v7_validate_fold as vf

C = vc.C
EVID = f'{vc.REPO}/docs/paper/evidence/v7'
POWER_JSON = f'{vc.PREREG}/power.json'
A3_PLACEHOLDERS = dict(const=0.11, sqrt=0.17, linear=0.27)
MIN_FOLDS = 6

# ------------------------------------------------------------------ registered text (c1 §7; no product name)
TITLE_ROWS = {
    'S': 'A local on-chip learning rule learns new radar targets better than a class mean on identical features',
    'A': 'A local on-chip learning rule is non-inferior to a class mean for new radar target classes',
    'B': 'A local on-chip learning rule stays within a 20% margin of a class mean on new radar targets, but trails it',
    'C': "A local on-chip learning rule loses more than a fifth of a class mean's accuracy on new radar targets",
    'D': 'A local on-chip learning rule learns new radar targets less well than a class mean on identical features',
    'E': 'How much does on-chip learning lose against a class mean? Bounds for new radar target classes',
    'NL': 'New radar target classes stay near chance for on-chip and host learners alike',
    'NC': None}
MECH_CLAUSES = {'software': '...a loss reproduced by a software implementation of the rule',
                'hardware': '...partly attributable to the hardware learning step (descriptive)'}
KEYSEC_PHRASES = {'F1': 'one neuron per class', 'device': "the device's first-index readout",       # protocol §9 wording
                  'masked': 'a readout of trained neurons only', 'meanK510': 'an average over five and ten shots'}
DIAG_LABEL = 'independence-assuming diagnostic (few-cluster); never changes or upgrades a region'

CHIP_F, CHIP_F_MASKED = ('arms/F.json', 'seen'), ('arms/F.json', 'masked')
NCM_AUG, NCM_PLAIN = ('host/host_aug.json', 'ncm'), ('host/host_plain.json', 'ncm')
NEW, HA, ALL, BASE, DEVICE_NEW, DEVICE_HA = ('new', 'exp'), ('HA', 'exp'), ('all', 'exp'), ('base', 'exp'), ('new', 'device'), ('HA', 'device')
DECOMP = [('continuous NCM(aug)', ('host/host_aug.json', 'ncm_cont')), ('binary NCM(aug)', NCM_AUG),
          ('binary prototype(aug)', ('host/host_aug.json', 'binproto')), ('multiproto10(aug)', ('host/host_aug.json', 'multiproto10')),
          ('F1_sw', ('arms/F1_sw.json', 'seen')), ('F_sw', ('arms/F_sw.json', 'seen')), ('F chip', CHIP_F), ('F chip masked', CHIP_F_MASKED)]


class MissingInput(RuntimeError):
    pass


class Refuse(RuntimeError):
    pass


# ------------------------------------------------------------------ results tree
class Tree:
    def __init__(self, root):
        self.root = root; self._json = {}; self._idx = {}; self.read = set()

    def path(self, f, rel):
        return f'{vf.fold_dir(self.root, f)}/{rel}'

    def has(self, f, rel):
        return os.path.exists(self.path(f, rel))

    def load(self, f, rel):
        p = self.path(f, rel)
        if p not in self._json:
            if not os.path.exists(p):
                raise MissingInput(f'EOC_f{f}/{rel}')
            self._json[p] = json.load(open(p)); self.read.add(p)
        return self._json[p]

    def load_root(self, rel, missing_ok=False):
        """A file relative to the results root (manifests/, JOINT/), recorded among the inputs."""
        p = f'{self.root}/{rel}'
        if p not in self._json:
            if not os.path.exists(p):
                if missing_ok:
                    return None
                raise MissingInput(rel)
            self._json[p] = json.load(open(p)); self.read.add(p)
        return self._json[p]

    def runs(self, f, rel, K, mode, shot):
        key = (f, rel)
        if key not in self._idx:
            ix = {}
            for r in self.load(f, rel)['runs']:
                ix.setdefault((r['K'], r['mode'], r['shot_mode']), {})[r['rep']] = r
            self._idx[key] = ix
        got = self._idx[key].get((K, mode, shot))
        if not got:
            raise MissingInput(f'EOC_f{f}/{rel}: no runs K={K} {mode} {shot}')
        return got

    def reps(self, f, spec, path, K, mode='step', shot='acq', test='test30', session=-1):
        """{rep: value in points} for (file, readout) spec."""
        rel, ro = spec; out = {}
        for rep, r in self.runs(f, rel, K, mode, shot).items():
            try:
                e = r['sessions'][session][test][ro]
                v = e
                for k in path:
                    v = v[k]
            except (KeyError, IndexError, TypeError):
                raise MissingInput(f'EOC_f{f}/{rel}: {test}.{ro}.{".".join(path)} K={K} {mode} {shot}')
            out[rep] = 100.0 * float(v)
        return out


def paired(tree, folds, sa, sb, path_a, path_b=None, Ks=(5,), mode='step', shot='acq', test='test30', require_R=None):
    """Fold means (mean over the repeats present in both specs; same shots) of two specs, averaged over Ks."""
    path_b = path_b or path_a; A, B = [], []
    for f in folds:
        av, bv = [], []
        for K in Ks:
            ra = tree.reps(f, sa, path_a, K, mode, shot, test); rb = tree.reps(f, sb, path_b, K, mode, shot, test)
            common = sorted(set(ra) & set(rb))
            if not common:
                raise MissingInput(f'EOC_f{f}: no common repeats for {sa} / {sb}')
            if require_R is not None and (set(ra) != set(range(require_R)) or set(rb) != set(range(require_R))):
                raise Refuse(f'EOC_f{f}: repeats of {sa[0]} / {sb[0]} K={K} are not 0..{require_R - 1}')
            av.append(np.mean([ra[r] for r in common])); bv.append(np.mean([rb[r] for r in common]))
        A.append(np.mean(av)); B.append(np.mean(bv))
    return np.array(A), np.array(B)


def single(tree, folds, spec, path, K=5, mode='step', shot='acq', test='test30'):
    return np.array([np.mean(list(tree.reps(f, spec, path, K, mode, shot, test).values())) for f in folds])


# ------------------------------------------------------------------ statistics (pure functions of fold vectors)
def fset(a, b, c, rho0=None, level=None):
    """95% Fieller set of mean(a - c) / mean(b - c) (points in, theta out), plus half-width."""
    s = vc.fieller(np.asarray(a, float) - c, np.asarray(b, float) - c, rho0, level)
    s['half_width'] = (s['UB'] - s['LB']) / 2 if s['kind'] == 'bounded' else math.inf
    return s


def corrected_ci(d, rho0=None, level=None):
    rho0 = C['RHO0'] if rho0 is None else rho0; level = C['LEVEL'] if level is None else level
    d = np.asarray(d, float); n = len(d)
    if n < 2:
        return dict(mean=float(d.mean()) if n else math.nan, lo=math.nan, hi=math.nan, n=n)
    t = vc.corrected_t(d, rho0); h = vc.tcrit(level, n - 1) * t['se']
    return dict(mean=t['mean'], lo=t['mean'] - h, hi=t['mean'] + h, se=t['se'], n=n, p_greater=t['p_greater'],
                p_less=float(stats.t.cdf(t['t'], n - 1)) if np.isfinite(t['t']) else float(t['t'] < 0))


def p_greater(d, rho0=None):
    d = np.asarray(d, float)
    if len(d) < 2 or not np.all(np.isfinite(d)):
        return math.nan
    return vc.corrected_t(d, rho0)['p_greater']


def tost(d, delta, rho0=None):
    """TOST on the paired fold differences d (points), margin +-delta, corrected SE; p = max of the two one-sided p."""
    d = np.asarray(d, float)
    if len(d) < 2 or not np.all(np.isfinite(d)):
        return dict(p=math.nan, p_lower=math.nan, p_upper=math.nan)
    lo = p_greater(d + delta, rho0); hi = p_greater(delta - d, rho0)
    return dict(p=max(lo, hi), p_lower=lo, p_upper=hi, mean=float(d.mean()))


def ni_p(a, b, r, c, rho0=None):
    """One-sided p for H1: theta > r, i.e. mean((a - c) - r (b - c)) > 0."""
    return p_greater((np.asarray(a) - c) - r * (np.asarray(b) - c), rho0)


def band_iut(hw, sw, c, band, rho0=None):
    """S7.3: d1 = (hw - c) - band (sw - c) > 0 and d2 = (sw - c) - band (hw - c) > 0; IUT p = max."""
    p1 = ni_p(hw, sw, band, c, rho0); p2 = ni_p(sw, hw, band, c, rho0)
    return dict(p=max(p1, p2) if not (math.isnan(p1) or math.isnan(p2)) else math.nan, p1=p1, p2=p2)


def holm_adjusted(pvals):
    """Holm-adjusted p-values (NaN treated as 1), same ordering rule as v7_common.holm."""
    items = sorted(pvals.items(), key=lambda kv: (1.0 if kv[1] is None or np.isnan(kv[1]) else kv[1], kv[0]))
    m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        p = 1.0 if p is None or np.isnan(p) else p
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def secondary_family(pvals, gate_open, gate_reason='S5(a) does not hold'):
    """A4: Holm m = 4 only if S5(a) holds; otherwise every verdict is 'not tested'."""
    if not gate_open:                                   # p shown as descriptive only; never a verdict
        return {k: dict(p_descriptive=p, verdict='not tested', reason=gate_reason) for k, p in pvals.items()}
    rej = vc.holm(pvals); adj = holm_adjusted(pvals)
    return {k: dict(p=p, p_holm=adj[k], verdict='rejected' if rej[k] else 'not rejected') for k, p in pvals.items()}


def hwsw_systematic(hw, sw, sw_alt, sw_eps, rho0=None):
    """A5: HW - SW is 'systematic' only if its 95% corrected CI excludes 0 and |mean(HW - SW)| exceeds both
    mean_f |F_sw - F_sw_alt| and mean_f |F_sw - F_sw_eps| (init-to-init and min_plasticity-perturbation scales)."""
    d = np.asarray(hw) - np.asarray(sw); ci = corrected_ci(d, rho0)
    ref_alt = float(np.mean(np.abs(np.asarray(sw) - np.asarray(sw_alt))))
    ref_eps = float(np.mean(np.abs(np.asarray(sw) - np.asarray(sw_eps))))
    excl = bool(ci['lo'] > 0 or ci['hi'] < 0)
    big = bool(abs(ci['mean']) > ref_alt and abs(ci['mean']) > ref_eps)
    return dict(mean_hw_minus_sw=ci['mean'], ci95=[ci['lo'], ci['hi']], ci_excludes_0=excl, ref_sw_alt=ref_alt, ref_sw_eps=ref_eps,
                exceeds_references=big, systematic=excl and big)


def mechanism_clause(region, fam, hw_share, systematic_hw_below):
    """R8: 'software' clause iff S7.3 and S7.4 are Holm-rejected and the region is B, C or D. 'hardware' clause
    (descriptive) iff the region is B, C or D, S7.3 was tested and not rejected, the HW - SW difference is systematic with
    HW below SW, and the SW -> HW step holds more than half of the host - chip gap (S7: 'most' = more than 50%)."""
    if region not in ('B', 'C', 'D'):
        return None, 'region not B/C/D'
    v3, v4 = fam.get('S7.3', {}).get('verdict'), fam.get('S7.4', {}).get('verdict')
    if v3 == 'rejected' and v4 == 'rejected':
        return MECH_CLAUSES['software'], 'S7.3 and S7.4 Holm-rejected'
    if v3 == 'not rejected' and systematic_hw_below and hw_share is not None and hw_share > 0.5:
        return MECH_CLAUSES['hardware'], 'S7.3 not rejected; systematic HW < SW; SW->HW step > 50% of the gap'
    return None, 'conditions for neither clause hold'


def title_row(decision):
    """U23: the title row is a pure function of decision['region'] (c1 §7 table)."""
    return TITLE_ROWS[decision['region']]


def r19_sentence(primary_region, ks_regions):
    """One pre-written sentence (R19) naming every key secondary whose region differs from the primary region."""
    if primary_region in ('NL', 'NC'):
        return None
    diff = [(k, r) for k, r in ks_regions.items() if r != primary_region]
    if not diff:
        return None
    order = [k for k in KEYSEC_PHRASES if k in dict(diff)]          # protocol order
    phr = [KEYSEC_PHRASES[k] for k in order]; regs = [dict(diff)[k] for k in order]
    join = lambda xs: xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]
    if len(set(regs)) == 1:
        return f'Under {join(phr)}, the interval fell in region {regs[0]} instead.'
    return f'Under {join(phr)}, the interval fell in regions {join(regs)}, respectively, instead.'


def fieller_rho_vec(a, b, rhos, level=None):
    """Vectorised v7_common.fieller over a grid of rho0 values (identical formulas; checked in test_stats)."""
    level = C['LEVEL'] if level is None else level
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a); rhos = np.asarray(rhos, float)
    ma, mb = a.mean(), b.mean(); Saa, Sbb = a.var(ddof=1), b.var(ddof=1); Sab = float(((a - ma) * (b - mb)).sum() / (n - 1))
    tt = vc.tcrit(level, n - 1) ** 2 * (1.0 / n + rhos / (1 - rhos))
    qa = mb ** 2 - tt * Sbb; qb = -2 * (ma * mb - tt * Sab); qc = ma ** 2 - tt * Saa; disc = qb ** 2 - 4 * qa * qc
    bd = qa > 0; sq = np.sqrt(np.where(bd, np.maximum(disc, 0), 0)); q = np.where(bd, qa, 1.0)
    return np.where(bd, (-qb - sq) / (2 * q), -np.inf), np.where(bd, (-qb + sq) / (2 * q), np.inf), bd


def region_at(a, b, ha_a, ha_b, host_b, c, rho):
    s5 = vc.s5a(np.asarray(host_b) - c, rho0=rho)['holds']
    return vc.region(fset(a, b, c, rho), fset(ha_a, ha_b, c, rho), s5)


def rho_analysis(a, b, ha_a, ha_b, c, primary_region):
    rows = []
    for rho in C['RHO_GRID']:
        sn, sh = fset(a, b, c, rho), fset(ha_a, ha_b, c, rho)
        rows.append(dict(rho=rho, new=sn, HA=sh, s5a=vc.s5a(np.asarray(b) - c, rho0=rho), region=region_at(a, b, ha_a, ha_b, b, c, rho)))
    robust = all(r['region'] == primary_region for r in rows if r['rho'] <= C['ROBUST_RHO_MAX'] + 1e-12)
    grid = np.round(np.arange(0, 0.951, 0.001), 3)
    LBn, UBn, bdn = fieller_rho_vec(np.asarray(a) - c, np.asarray(b) - c, grid)
    LBh, UBh, bdh = fieller_rho_vec(np.asarray(ha_a) - c, np.asarray(ha_b) - c, grid)
    bb = np.asarray(b, float) - c; n = len(bb)
    s5 = bb.mean() - vc.tcrit(C['LEVEL'], n - 1) * bb.std(ddof=1) * np.sqrt(1.0 / n + grid / (1 - grid)) > C['S5A_MIN']
    regs = []
    for i in range(len(grid)):
        sn = dict(kind='bounded' if bdn[i] else 'unbounded', LB=float(LBn[i]), UB=float(UBn[i]))
        sh = dict(kind='bounded' if bdh[i] else 'unbounded', LB=float(LBh[i]), UB=float(UBh[i]))
        regs.append(vc.region(sn, sh, bool(s5[i])))
    regs = np.array(regs); rho0 = C['RHO0']
    up = [g for g, r in zip(grid, regs) if g > rho0 and r != primary_region]
    down = [g for g, r in zip(grid, regs) if g < rho0 and r != primary_region]
    ha_claim = bdh & (LBh > C['R0'])
    i0 = int(np.argmin(np.abs(grid - rho0)))
    ha_be = None
    if ha_claim[i0]:
        fails = [g for g, ok in zip(grid, ha_claim) if g > rho0 and not ok]
        ha_be = float(fails[0]) if fails else None
    return dict(grid=rows, robust_label='robust' if robust else 'dependence-sensitive',
                robust_rule='same region at every rho in RHO_GRID with rho <= 0.20',
                break_even_rho_up=float(up[0]) if up else None, break_even_rho_down=float(down[-1]) if down else None,
                break_even_rho_HA_claim=ha_be,
                HA_claim_label=(None if ha_be is None and not ha_claim[i0] else
                                ('dependence-sensitive' if ha_be is not None and ha_be < C['ROBUST_RHO_MAX'] else 'robust')),
                fine_grid_step=0.001)


def variance_components(tree, folds, sa, sb, path, K=5):
    """A11.5: descriptive. Per-repeat d = chip - host (paired repeats): within-fold (repeat) and fold components."""
    W, M, Rs = [], [], []
    for f in folds:
        ra = tree.reps(f, sa, path, K); rb = tree.reps(f, sb, path, K); cm = sorted(set(ra) & set(rb))
        d = np.array([ra[r] - rb[r] for r in cm]); W.append(d.var(ddof=1) if len(d) > 1 else math.nan); M.append(d.mean()); Rs.append(len(d))
    w = float(np.nanmean(W)); b = float(np.var(M, ddof=1)); R = float(np.mean(Rs))
    return dict(sd_within=math.sqrt(w), sd_between_fold_means=math.sqrt(b), sd_fold=math.sqrt(max(b - w / R, 0.0)), R=R,
                repeat_share_of_fold_mean_variance=(w / R) / b if b > 0 else math.nan,
                note='rho0 = 0.125 also inflates the repeat-noise share of the variance (conservative; A11.5)')


# ------------------------------------------------------------------ diagnostics (independence-assuming, A-label)
def signflip(d):
    d = np.asarray(d, float); n = len(d)
    signs = np.array(list(itertools.product([1, -1], repeat=n))); means = (signs * d).mean(1); obs = d.mean()
    return dict(p_greater=float(np.mean(means >= obs - 1e-12)), p_less=float(np.mean(means <= obs + 1e-12)), n_perm=len(means))


def diagnostics(d_r0, d_1, per_type, B, seed, theta_jk, c):
    out = dict(label=DIAG_LABEL, signflip_d_r0=signflip(d_r0), signflip_d_1=signflip(d_1))
    npos = int((d_r0 > 0).sum()); nz = int((d_r0 != 0).sum())
    out['sign_test_d_r0'] = dict(n_pos=npos, n=nz, p_greater=float(stats.binomtest(npos, nz, 0.5, alternative='greater').pvalue) if nz else math.nan)
    out['wilcoxon_d_r0'] = dict(p_greater=float(stats.wilcoxon(d_r0, alternative='greater').pvalue) if nz else math.nan)
    out['jackknife'] = theta_jk
    if per_type is not None and B > 0:
        ch, ho = per_type                               # (n_folds, n_types) points
        g = np.random.default_rng(vc.BOOT_SEED); n, k = ch.shape
        fi = g.integers(0, n, (B, n)); ti = g.integers(0, k, (B, n, k))
        res = {}
        for name, r in (('d_r0', C['R0']), ('d_1', 1.0)):
            D = (ch - c) - r * (ho - c)
            bs = D[fi[..., None], ti].mean(2).mean(1)
            res[name] = dict(mean=float(D.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             P_boot_gt0=float((bs > 0).mean()))
        out['two_stage_bootstrap'] = dict(B=B, seed=vc.BOOT_SEED, stages='folds, then new types within fold', **res)
    return out


def jackknife(a, b, ha_a, ha_b, c):
    n = len(a); th, rows = [], []
    if n < 4:                                           # leave-one-out needs >= 3 remaining folds for an SD
        return dict(rows=[], se_jackknife=None, note=f'not computed with {n} folds')
    for i in range(n):
        k = [j for j in range(n) if j != i]
        s = fset(a[k], b[k], c); th.append(s['est'])
        rows.append(dict(left_out=i, est=s['est'], LB=s['LB'], UB=s['UB'], kind=s['kind'],
                         region=region_at(a[k], b[k], ha_a[k], ha_b[k], b[k], c, C['RHO0'])))
    th = np.array(th)
    return dict(rows=rows, se_jackknife=float(math.sqrt((n - 1) / n * ((th - th.mean()) ** 2).sum())))


# ------------------------------------------------------------------ score-derived analyses (A10, A16, R22)
def tie_credit(S, y):
    mx = S.max(1, keepdims=True); ism = S == mx
    return ism[np.arange(len(y)), y] / ism.sum(1)


def bias_curve(S, y, nb, betas):
    """Base and new expected accuracy (tie-exact) when beta is added to every new-class column."""
    S = np.asarray(S, np.float32); isb = y < nb; out_b, out_n = [], []
    for be in betas:
        S2 = S.copy(); S2[:, nb:] += np.float32(be); cr = tie_credit(S2, y)
        out_b.append(cr[isb].mean()); out_n.append(cr[~isb].mean())
    return np.array(out_b), np.array(out_n)


def new_at_base(base_curve, new_curve, target):
    """New-class accuracy where the base-accuracy curve crosses target (linear interpolation); NaN outside its range."""
    o = np.argsort(base_curve, kind='stable'); bc, nc = base_curve[o], new_curve[o]
    if not (bc[0] - 1e-12 <= target <= bc[-1] + 1e-12):
        return math.nan
    return float(np.interp(target, bc, nc))


def score_analyses(tree, folds, nb, nn, n_beta=81):
    out = dict(note='from the saved final step-session test_30 scores (A16); descriptive', by_K={})
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2)
    for K in vf.SCORE_KS:
        wn_c, wn_h, nab, tie_frac, cur_c, cur_h, nab_h = [], [], [], [], [], [], []
        for f in folds:
            y = np.load(tree.path(f, 'feat/f_clite.npz'))['yte']; tree.read.add(tree.path(f, 'feat/f_clite.npz'))
            zc = np.load(tree.path(f, 'arms/F_scores.npz')); zh = np.load(tree.path(f, 'host/host_aug_scores.npz'))
            tree.read |= {tree.path(f, 'arms/F_scores.npz'), tree.path(f, 'host/host_aug_scores.npz')}
            R = C['R_PRIMARY']; isn = y >= nb; ynew = y[isn] - nb
            w1, w2, m1, t1, c1_, c2_, m2 = [], [], [], [], [], [], []
            for rep in range(R):
                kc, kh = vf.score_key(rep, K, 'acq'), vf.score_key(rep, K, 'acq', 'ncm')
                if kc not in zc.files or kh not in zh.files:
                    raise MissingInput(f'EOC_f{f}: score key {kc} / {kh}')
                Sc = zc[kc].astype(np.float32); Sh = zh[kh].astype(np.float32)
                w1.append(tie_credit(Sc[isn][:, nb:], ynew).mean()); w2.append(tie_credit(Sh[isn][:, nb:], ynew).mean())
                rows = Sc[isn]; mx = rows.max(1); t1.append(float(np.mean((rows[:, :nb].max(1) == mx) & (rows[:, nb:].max(1) == mx))))
                curves = {}
                for nm, S in (('c', Sc), ('h', Sh)):
                    fin = S[np.isfinite(S)]; span = float(fin.max() - fin.min()) if fin.size else 1.0
                    betas = np.linspace(-span, span, n_beta); curves[nm] = bias_curve(S, y, nb, betas)
                i0 = n_beta // 2
                bh0, nh0 = curves['h'][0][i0], curves['h'][1][i0]; bc0, nc0 = curves['c'][0][i0], curves['c'][1][i0]
                m1.append(new_at_base(*curves['c'], bh0) - nh0)          # chip new at the host's base accuracy - host new
                m2.append(nc0 - new_at_base(*curves['h'], bc0))          # chip new - host new at the chip's base accuracy
                c1_.append([new_at_base(*curves['c'], t) for t in grid]); c2_.append([new_at_base(*curves['h'], t) for t in grid])
            wn_c.append(100 * np.mean(w1)); wn_h.append(100 * np.mean(w2)); tie_frac.append(float(np.mean(t1)))
            nab.append(100 * np.nanmean(m1) if np.any(np.isfinite(m1)) else math.nan)
            nab_h.append(100 * np.nanmean(m2) if np.any(np.isfinite(m2)) else math.nan)
            with np.errstate(all='ignore'):
                cur_c.append(100 * np.nanmean(np.array(c1_, float), 0)); cur_h.append(100 * np.nanmean(np.array(c2_, float), 0))
        dn = np.array(wn_c) - np.array(wn_h); ok = np.isfinite(nab); ok2 = np.isfinite(nab_h)
        out['by_K'][f'K{K}'] = dict(
            within_new_5way=dict(chip_F=list(map(float, wn_c)), host_ncm_aug=list(map(float, wn_h)), diff_ci=corrected_ci(dn)),
            bias_sweep=dict(chip_new_at_host_base_minus_host_new=dict(per_fold=list(map(float, nab)),
                                                                     ci=corrected_ci(np.array(nab)[ok]) if ok.sum() > 1 else None),
                            chip_new_minus_host_new_at_chip_base=dict(per_fold=list(map(float, nab_h)),
                                                                     ci=corrected_ci(np.array(nab_h)[ok2]) if ok2.sum() > 1 else None),
                            base_grid=grid.tolist(), curve_chip_F=np.nanmean(np.array(cur_c), 0).tolist(),
                            curve_host_ncm_aug=np.nanmean(np.array(cur_h), 0).tolist(), n_beta=n_beta,
                            beta_rule='beta on all new-class columns, linspace(-span, span) of the matrix score range'),
            R22_new_rows_max_tied_base_and_new=dict(per_fold=tie_frac, mean=float(np.mean(tie_frac))))
    return out


# ------------------------------------------------------------------ §11.11 post-run power and MDE at the observed SDs
POSTPOWER_SEED = [2027, 4343]
POSTPOWER_NSIM = 20000


def _fieller_sims(a, b):
    """v7_common.fieller vectorised over simulated studies (rows); rho0 = 0.125, 95%."""
    n = a.shape[1]; tt = vc.tcrit(C['LEVEL'], n - 1) ** 2 * vc.corr_factor(n, C['RHO0'])
    ma, mb = a.mean(1), b.mean(1); Saa, Sbb = a.var(1, ddof=1), b.var(1, ddof=1)
    Sab = ((a - ma[:, None]) * (b - mb[:, None])).sum(1) / (n - 1)
    qa = mb ** 2 - tt * Sbb; qb = -2 * (ma * mb - tt * Sab); qc = ma ** 2 - tt * Saa; disc = qb ** 2 - 4 * qa * qc
    bd = qa > 0; sq = np.sqrt(np.where(bd, np.maximum(disc, 0), 0)); q = np.where(bd, qa, 1.0)
    return np.where(bd, (-qb - sq) / (2 * q), -np.inf), np.where(bd, (-qb + sq) / (2 * q), np.inf), bd


def postrun_power(a, b, c, s_new, nsim=POSTPOWER_NSIM):
    """Power and MDE at the observed SDs (protocol §11.11), new class, K5. Model as power.json (fold-level form):
    host = c + A (1 + h z1), chip = c + theta (host - c) + s_e z2, z equicorrelated across folds with rho_true = rho0.
    A = mean(host - c); h = SD(host) / A; s_e = SD of the residual (a - c) - theta_hat (b - c); both SDs are divided by
    sqrt(1 - rho0) because a sample SD of equicorrelated folds estimates sigma sqrt(1 - rho). Seeded (POSTPOWER_SEED)."""
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a); rho = C['RHO0']
    A = float(np.mean(b - c)); th_hat = s_new['est']
    h = float(np.std(b, ddof=1) / A / math.sqrt(1 - rho)) if A > 0 else math.nan
    se = float(np.std((a - c) - th_hat * (b - c), ddof=1) / math.sqrt(1 - rho))
    g = np.random.default_rng(POSTPOWER_SEED)
    Z = math.sqrt(rho) * g.standard_normal((nsim, 1, 2)) + math.sqrt(1 - rho) * g.standard_normal((nsim, n, 2))
    out = dict(model=postrun_power.__doc__.split('\n')[1].strip(), n_sim=nsim, seed=POSTPOWER_SEED, A_obs=A, host_fold_sd_frac=h,
               s_e=se, theta_hat=th_hat, rows=[])
    if not (A > 0 and math.isfinite(h)):
        out['note'] = 'host level not above chance: not computable'; return out
    def sim(theta):
        host = c + A * (1 + h * Z[..., 0]); chip = c + theta * (host - c) + se * Z[..., 1]
        LB, UB, bd = _fieller_sims(chip - c, host - c); hw = np.where(bd, (UB - LB) / 2, np.nan)
        return dict(theta=float(theta), P_NI=float((LB > C['R0']).mean()), P_superiority=float((LB > 1).mean()),
                    P_deficit=float((UB < 1).mean()), P_inferior=float((UB < C['R0']).mean()),
                    P_E=float(((LB <= C['R0']) & (UB >= 1)).mean()), P_unbounded=float((~bd).mean()),
                    hw_median=float(np.nanmedian(hw)) if bd.any() else math.nan)
    for th in (1.0, 0.9, 0.8, 0.6) + ((float(th_hat),) if math.isfinite(th_hat) else ()):
        out['rows'].append(sim(th))
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sim(mid)['P_deficit'] >= 0.80 else (lo, mid)
    out['mde_deficit'] = dict(theta_at_80pct=lo, MDE_points=(1 - lo) * A, rule='deficit claim UB < 1, 80% power')
    return out


def winners_curse(s_new, fam):
    claims = []
    if s_new['kind'] == 'bounded':
        LB, UB = s_new['LB'], s_new['UB']
        claims += [nm for ok, nm in ((LB > 1, 'superiority (LB > 1)'), (LB > C['R0'], 'non-inferiority (LB > r0)'),
                                      (UB < 1, 'deficit (UB < 1)'), (UB < C['R0'], 'inferior beyond the margin (UB < r0)')) if ok]
    claims += [f'{k} Holm-rejected' for k, v in (fam or {}).items() if isinstance(v, dict) and v.get('verdict') == 'rejected']
    return dict(applies=bool(claims), claims=claims,
                note=('A directional claim is significant: its point estimate is selected by significance and is expected to '
                      'overstate the true effect (winner\'s curse), more so the lower the post-run power at that effect.')
                if claims else None)


# ------------------------------------------------------------------ §11.3 HW/SW weight bit agreement (final session)
WEIGHT_PAIRS = [('F', 'F_sw', 'HW vs SW, same init'), ('F1', 'F1_sw', 'HW vs SW, same init (NPC 1)'),
                ('F_sw', 'F_sw_alt', 'SW vs SW, different init'), ('F_sw', 'F_sw_eps', 'SW vs SW, min_plasticity 0.1 (Python float)')]


def bit_agreement(Pa, Pb, TLa=None, TLb=None, dim=None):
    """Fraction of equal weight bits between two bit-packed (rows, U) arrays; also over units trained in either."""
    rows, U = Pa.shape; dim = dim or rows * 8
    Wa = vc.unpack_weights(Pa, (dim, U)); Wb = vc.unpack_weights(Pb, (dim, U)); eq = Wa == Wb
    out = dict(all=float(eq.mean()))
    if TLa is not None and TLb is not None:
        tr = (np.asarray(TLa) > 0) | (np.asarray(TLb) > 0)
        out['trained'] = float(eq[:, tr].mean()) if tr.any() else math.nan
    return out


def weight_agreement(tree, folds, cases=((5, 'step'), (1, 'step'), (10, 'step'), (5, 'seq'))):
    """Per fold: mean over the repeats common to both arms of the bit agreement of the final-session weights."""
    out = dict(note='final-session weights, per repeat, averaged within fold; SW vs SW pairs are the noise reference (§11.3, A5)',
               by_case={})
    files = {}
    def z(f, arm):
        p = tree.path(f, f'arms/{arm}_weights.npz')
        if (f, arm) not in files:
            if not os.path.exists(p):
                raise MissingInput(f'EOC_f{f}/arms/{arm}_weights.npz')
            files[(f, arm)] = np.load(p); tree.read.add(p)
        return files[(f, arm)]
    for K, mode in cases:
        ns = vf.n_sessions(mode, C['N_NEW']); res = {}
        for A_, B_, label in WEIGHT_PAIRS:
            fa = {'all': [], 'trained': []}
            for f in folds:
                za, zb = z(f, A_), z(f, B_); reps = []
                for rep in range(C['R_PRIMARY']):
                    k = vf.weight_key(rep, K, mode, ns - 1)
                    if k in za.files and k in zb.files:
                        tla = za[k + '_TL'] if k + '_TL' in za.files else None
                        tlb = zb[k + '_TL'] if k + '_TL' in zb.files else None
                        reps.append(bit_agreement(za[k], zb[k], tla, tlb))
                if not reps:
                    raise MissingInput(f'EOC_f{f}: no common weight keys {A_}/{B_} K={K} {mode}')
                fa['all'].append(float(np.mean([r['all'] for r in reps])))
                fa['trained'].append(float(np.nanmean([r.get('trained', math.nan) for r in reps])) if any('trained' in r for r in reps) else math.nan)
            res[f'{A_}|{B_}'] = dict(label=label, per_fold=fa, mean_all=float(np.mean(fa['all'])),
                                     mean_trained=float(np.nanmean(fa['trained'])) if np.any(np.isfinite(fa['trained'])) else math.nan)
        hw = np.array(res['F|F_sw']['per_fold']['all']); alt = np.array(res['F_sw|F_sw_alt']['per_fold']['all'])
        eps = np.array(res['F_sw|F_sw_eps']['per_fold']['all'])
        res['hw_sw_minus_sw_alt'] = corrected_ci(hw - alt); res['hw_sw_minus_sw_eps'] = corrected_ci(hw - eps)
        out['by_case'][f'K{K}_{mode}'] = res
    return out


def secondary_break_even(fam_rho, gate_open, step=0.005):
    """G5 audit B-M4 (§11.1): per secondary test, the smallest rho > rho0 (and largest rho < rho0) on a 0.005 grid at which
    its Holm verdict (whole family recomputed at that rho) differs from the verdict at rho0."""
    if not gate_open:
        return dict(note='Holm family not tested (gate closed): no break-even rho')
    grid = np.round(np.arange(0, 0.951, step), 3); rho0 = C['RHO0']
    verd = {float(g): vc.holm(fam_rho(float(g))) for g in grid}
    v0 = vc.holm(fam_rho(rho0)); out = {}
    for k in v0:
        up = [g for g in grid if g > rho0 and verd[float(g)][k] != v0[k]]
        dn = [g for g in grid if g < rho0 and verd[float(g)][k] != v0[k]]
        out[k] = dict(verdict_at_rho0='rejected' if v0[k] else 'not rejected', break_even_rho_up=float(up[0]) if up else None,
                      break_even_rho_down=float(dn[-1]) if dn else None,
                      label='dependence-sensitive' if (up and up[0] <= C['ROBUST_RHO_MAX']) or dn else 'robust')
    out['grid_step'] = step
    return out


# ------------------------------------------------------------------ §11.3, §11.9, §11.10 (G5 audit B-M4)
def predict_classes_check(tree, folds, strict=False):
    """Agreement of the custom first-index readout with akida predict_classes, written per row by fscil_chip_v7 on every
    hardware arm (F, F1, C10, CR, F_file) and every DONE fold; the producer aborts below 1.0 (REAUDIT m11). Missing arm
    files and rows without the key are listed (PREFREEZE MINOR-2); strict mode refuses either, or any value != 1.0."""
    per, vals, missing_arms, keyless = {}, [], [], []
    for f in folds:
        for arm in HW_ARMS_PC:
            if not tree.has(f, f'arms/{arm}.json'):            # DONE folds have every arm (validator); V6 re-run trees only F
                missing_arms.append(f'f{f}/{arm}'); continue
            runs = tree.load(f, f'arms/{arm}.json')['runs']
            v = [r['predict_classes_agree'] for r in runs if 'predict_classes_agree' in r]
            if len(v) != len(runs):
                keyless.append(dict(fold_arm=f'f{f}/{arm}', n_rows=len(runs), n_without_key=len(runs) - len(v)))
            if v:
                per[f'f{f}/{arm}'] = dict(n_rows=len(v), min=float(min(v))); vals += v
    if strict and (missing_arms or keyless or not vals or any(x != 1.0 for x in vals)):
        raise Refuse(f'predict_classes check incomplete or failed: missing {missing_arms}, keyless {keyless}, '
                     f'min {min(vals) if vals else None}')
    if not vals:
        return dict(available=False, note='no predict_classes_agree field in any hardware row', missing_arms=missing_arms)
    v = np.array(vals, float)
    return dict(available=True, folds=sorted(folds), n_rows=len(v), mean=float(v.mean()), min=float(v.min()),
                all_equal_1=bool(np.all(v == 1.0)), n_fold_arm=len(per), per_fold_arm=per, missing_arms=missing_arms,
                rows_without_key=keyless, complete=not missing_arms and not keyless)


HW_ARMS_PC = ('F', 'F1', 'C10', 'CR', 'F_file')


ARGMAX_PAIRS = WEIGHT_PAIRS


def argmax_agreement(tree, folds, K=5):
    """HW vs SW group-max argmax agreement (same init) against SW vs SW references, from the saved final step-session
    test_30 scores (key r{rep}_K{K}_acq); first-index argmax over all 40 groups; all rows and new-class rows; fold means."""
    res = {}; cache = {}
    def z(f, arm):
        if (f, arm) not in cache:
            p = tree.path(f, f'arms/{arm}_scores.npz')
            if not os.path.exists(p):
                raise MissingInput(f'EOC_f{f}/arms/{arm}_scores.npz')
            cache[(f, arm)] = np.load(p); tree.read.add(p)
        return cache[(f, arm)]
    for A_, B_, label in ARGMAX_PAIRS:
        fa, fn = [], []
        for f in folds:
            y = np.load(tree.path(f, 'feat/f_clite.npz'))['yte']; isn = y >= C['N_BASE']
            za, zb = z(f, A_), z(f, B_); ag_all, ag_new = [], []
            for rep in range(C['R_PRIMARY']):
                k = vf.score_key(rep, K, 'acq')
                if k in za.files and k in zb.files:
                    ea = za[k].astype(np.float32).argmax(1) == zb[k].astype(np.float32).argmax(1)
                    ag_all.append(ea.mean()); ag_new.append(ea[isn].mean())
            if not ag_all:
                raise MissingInput(f'EOC_f{f}: no common score keys {A_}/{B_} K{K}')
            fa.append(float(np.mean(ag_all))); fn.append(float(np.mean(ag_new)))
        res[f'{A_}|{B_}'] = dict(label=label, per_fold_all=fa, per_fold_new_rows=fn, mean_all=float(np.mean(fa)), mean_new_rows=float(np.mean(fn)))
    for ref in ('F_sw|F_sw_alt', 'F_sw|F_sw_eps'):
        for part in ('all', 'new_rows'):
            res[f'F|F_sw_minus_{ref}_{part}'] = corrected_ci(np.array(res['F|F_sw'][f'per_fold_{part}']) - np.array(res[ref][f'per_fold_{part}']))
    res['note'] = f'K{K} step final session, test_30, first-index argmax over all 40 groups (device rule); descriptive (§11.3)'
    return res


def joint_summary(tree, folds):
    """§11.9 D-JOINT: <root>/JOINT/joint_reference.json (v7_joint_reference.py), G_f slices of the DONE folds."""
    j = tree.load_root('JOINT/joint_reference.json', missing_ok=True)
    if j is None:
        return dict(available=False, note='not available (JOINT/joint_reference.json missing)')
    out = dict(available=True, ceil=j.get('ceil'), n_train_per_class=j.get('n_train_per_class'), by_fold={},
               label='joint/upper reference: uses the new-class images in training; never part of the incremental comparison')
    pick = lambda e: {k: 100 * e[k]['exp'] for k in ('base', 'new', 'all') if k in e} | ({'HA': 100 * e['HA']['exp']} if 'HA' in e else {})
    for f in folds:
        sl = (j.get('folds') or {}).get(str(f)) or (j.get('folds') or {}).get(f)
        if sl:
            out['by_fold'][str(f)] = dict(head=pick(sl['head']), ncm_binary=pick(sl['ncm_binary']))
    for who in ('head', 'ncm_binary'):
        vals = [v[who] for v in out['by_fold'].values()]
        if vals:
            out[f'{who}_mean'] = {k: float(np.mean([v[k] for v in vals if k in v])) for k in vals[0]}
        if 'all40' in j and who in j['all40']:
            out[f'{who}_all40'] = 100 * j['all40'][who]['all']['exp']
    return out


def efficiency(tree, folds):
    """§11.10 D-EFF: per-session on-chip (and software) fit seconds from {ARM}_timing.json; fold-0 per-sample slope from
    F_fit_timing.json (points n in {25, 125, 400, 800}). Host-dependent runtime; descriptive."""
    out = dict(per_arm={}, label='runtime, host-dependent (P7); descriptive')
    for arm in vf.CHIP_ARMS:
        cases = {}
        for f in folds:
            p = tree.path(f, f'arms/{arm}_timing.json')
            if not os.path.exists(p):
                continue
            tree.read.add(p)
            for r in json.load(open(p)):
                cases.setdefault(f"K{r['K']}_{r['mode']}", {}).setdefault(f, []).append(r['fit_s'])
        if cases:
            out['per_arm'][arm] = {cs: dict(mean_s_per_session=np.mean([np.mean(v, 0) for v in byf.values()], 0).tolist(), n_folds=len(byf))
                                   for cs, byf in cases.items()}
    if not out['per_arm']:
        out['per_arm'] = None; out['note'] = 'no *_timing.json found'
    p = tree.path(0, 'arms/F_fit_timing.json') if 0 in folds else None
    if p and os.path.exists(p):
        tree.read.add(p); pts = json.load(open(p))['points']
        n = np.array([q['n'] for q in pts], float); t = np.array([q['fit_s'] for q in pts], float)
        slope, icpt = np.polyfit(n, t, 1)
        out['fit_timing_fold0'] = dict(mean_s_by_n={str(int(k)): float(t[n == k].mean()) for k in sorted(set(n))},
                                       slope_s_per_sample=float(slope), intercept_s=float(icpt), n_points=len(pts))
    else:
        out['fit_timing_fold0'] = dict(available=False, note='F_fit_timing.json (fold 0) not available')
    return out


# ------------------------------------------------------------------ strict JSON output (no NaN / Infinity tokens)
def _nf(x):
    return isinstance(x, float) and not math.isfinite(x)


def _nfstr(x):
    return 'nan' if math.isnan(x) else ('inf' if x > 0 else '-inf')


def strict_json(o):
    """NaN/+-inf -> null; in a dict a sibling '<key>_nonfinite' holds 'nan' / 'inf' / '-inf'; for a list, the sibling
    holds {index: string}. Numpy scalars and arrays are converted first. The result passes json.dumps(allow_nan=False)."""
    if isinstance(o, np.ndarray):
        o = o.tolist()
    elif isinstance(o, (np.floating,)):
        o = float(o)
    elif isinstance(o, (np.integer,)):
        o = int(o)
    elif isinstance(o, np.bool_):
        o = bool(o)
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if isinstance(v, np.ndarray):
                v = v.tolist()
            elif isinstance(v, np.floating):
                v = float(v)
            if isinstance(v, (list, tuple)) and any(_nf(x) or isinstance(x, np.floating) and not np.isfinite(x) for x in v):
                v = [float(x) if isinstance(x, np.floating) else x for x in v]
            elif not _nf(v):
                v = strict_json(v)
            if _nf(v):
                out[k] = None; out[f'{k}_nonfinite'] = _nfstr(v)
            elif isinstance(v, (list, tuple)) and any(_nf(x) for x in v):
                out[k] = [None if _nf(x) else strict_json(x) for x in v]
                out[f'{k}_nonfinite'] = {str(i): _nfstr(x) for i, x in enumerate(v) if _nf(x)}
            else:
                out[k] = v
        return out
    if isinstance(o, (list, tuple)):
        return [None if _nf(x) else strict_json(x) for x in [strict_json(y) if not _nf(y) else y for y in o]]
    return o


def write_strict(path, obj):
    vc.atomic_write(path, lambda p: open(p, 'w').write(json.dumps(strict_json(obj), indent=1, allow_nan=False)))


# ------------------------------------------------------------------ descriptive tables
def curve_5q(tree, folds, spec, shot='acq'):
    """Per repeat: per-session Acc(all)/base/new/HA, PD = Acc(session 0) - Acc(last), Avg.Acc = mean over sessions,
    Avg.HA = mean HA over the incremental sessions (Li et al. 2026, DTAC §5.3); averaged within fold, then over folds."""
    rel, ro = spec; per_fold = []
    for f in folds:
        rs = tree.runs(f, rel, 5, 'seq', shot); vals = []
        for rep, r in sorted(rs.items()):
            ss = [s['test30'][ro] for s in r['sessions']]
            acc = [100 * e['all']['exp'] for e in ss]; base = [100 * e['base']['exp'] for e in ss]
            new = [100 * e['new']['exp'] if 'new' in e else math.nan for e in ss]; ha = [100 * e['HA']['exp'] if 'HA' in e else math.nan for e in ss]
            vals.append(dict(acc=acc, base=base, new=new, HA=ha, PD=acc[0] - acc[-1], AvgAcc=float(np.mean(acc)), AvgHA=float(np.nanmean(ha[1:]))))
        with warnings.catch_warnings():                 # session 0 has no new classes: an all-NaN column is expected
            warnings.simplefilter('ignore', RuntimeWarning)
            per_fold.append({k: (np.nanmean([v[k] for v in vals], 0) if isinstance(vals[0][k], list) else float(np.mean([v[k] for v in vals])))
                             for k in vals[0]})
    return per_fold


def five_q(tree, folds):
    specs = {arm: ((f'arms/{arm}.json', 'seen'), sm) for arm, (_, _, sm, _) in vf.CHIP_ARMS.items()}   # every chip arm (seen)
    specs['F_masked'] = (CHIP_F_MASKED, 'acq')
    for hf, (_, sm) in vf.HOST_FILES.items():                                                          # every host head
        for hd in sorted(tree.runs(folds[0], f'host/{hf}.json', 5, 'seq', sm)[0]['sessions'][-1]['test30']):
            specs[f'{hf}:{hd}'] = ((f'host/{hf}.json', hd), sm)
    specs['ncm_aug'], specs['ncm_plain'] = (NCM_AUG, 'acq'), (NCM_PLAIN, 'acq')
    curves = {k: curve_5q(tree, folds, sp, sm) for k, (sp, sm) in specs.items()}
    out = {}
    for k, pf in curves.items():
        out[k] = {m: (np.mean([p[m] for p in pf], 0).tolist() if m in ('acc', 'base', 'new', 'HA') else float(np.mean([p[m] for p in pf])))
                  for m in pf[0]}
    out['F_minus_ncm_aug'] = {m: corrected_ci(np.array([p[m] for p in curves['F']]) - np.array([p[m] for p in curves['ncm_aug']]))
                              for m in ('PD', 'AvgAcc', 'AvgHA')}
    out['definitions'] = 'PD = Acc(all, session 0) - Acc(all, last session); Avg.Acc over all sessions; Avg.HA over sessions 1..5 (DTAC eq. 11)'
    return out


def tables(tree, folds):
    out = {'chip': {}, 'host': {}}
    cases = vf.CASES
    for arm, (kind, R, sm, rule) in vf.CHIP_ARMS.items():
        for ro in vf.CHIP_READOUTS:
            for K, mode in cases:
                for t in vf.TESTS:
                    out['chip'][f'{arm}|{ro}|K{K}_{mode}|{t}'] = {
                        nm: float(np.mean(single(tree, folds, (f'arms/{arm}.json', ro), p, K, mode, sm, t)))
                        for nm, p in (('base', BASE), ('new', NEW), ('all', ALL), ('HA', HA))}
    for hf, (R, sm) in vf.HOST_FILES.items():
        heads = sorted(tree.runs(folds[0], f'host/{hf}.json', 5, 'step', sm)[0]['sessions'][-1]['test30'])
        for hd in heads:
            for K, mode in cases:
                for t in vf.TESTS:
                    out['host'][f'{hf}|{hd}|K{K}_{mode}|{t}'] = {
                        nm: float(np.mean(single(tree, folds, (f'host/{hf}.json', hd), p, K, mode, sm, t)))
                        for nm, p in (('base', BASE), ('new', NEW), ('all', ALL), ('HA', HA))}
    out['note'] = 'mean over folds of fold means (points), final session; descriptive; tuned heads are descriptive (D-HOST)'
    return out


def subclass_map(man):
    """{type: XML subclass} from a v7_make_manifests.py manifest (classes[type]['subclass']; G5 audit B-M1)."""
    return {t: c.get('subclass') for t, c in (man.get('classes') or {}).items() if c.get('subclass') is not None}


def per_type(tree, folds, nb, strict=False):
    """Per-type new-class accuracy (chip F seen vs NCM(aug), K5, test_30) from per_class, with type names and subclasses from
    the manifests. Covariate flag per NEW TYPE: it shares its XML subclass with at least one base type of its fold."""
    rows, ch, ho, flags = [], [], [], []
    for f in folds:
        man = tree.load_root(f'manifests/EOC_f{f}.json')
        new_t = man['new_types']; sub = subclass_map(man)
        if strict and (not sub or any(t not in sub for t in list(new_t) + list(man['base_types']))):
            raise Refuse(f'manifests/EOC_f{f}.json: subclass map empty or incomplete (classes[type][subclass])')
        def pc(spec):
            rs = tree.runs(f, spec[0], 5, 'step', 'acq')
            return {cls: 100 * np.mean([r['sessions'][-1]['test30'][spec[1]]['per_class'][str(cls)] for r in rs.values()])
                    for cls in range(nb, nb + len(new_t))}
        a, b = pc(CHIP_F), pc(NCM_AUG)
        ch.append([a[k] for k in sorted(a)]); ho.append([b[k] for k in sorted(b)])
        base_sub = {sub.get(t) for t in man.get('base_types', [])} - {None}
        for j, t in enumerate(new_t):
            fl = sub.get(t) in base_sub if sub.get(t) is not None else None
            rows.append(dict(fold=f, type=t, subclass=sub.get(t), shares_subclass_with_base=fl,
                             chip_F=a[nb + j], host_ncm_aug=b[nb + j], diff=a[nb + j] - b[nb + j]))
            flags.append(fl)
    return rows, (np.array(ch), np.array(ho)), flags


# ------------------------------------------------------------------ the analysis
def analyze(tree, folds, failed, opts):
    c, r0, rho0 = C['CHANCE'], C['R0'], C['RHO0']; strict = (not opts.get('synthetic', False)) or opts.get('strict', False)
    S = dict(n_folds_done=len(folds), folds_done=folds, folds_failed=failed, chance=c, r0=r0, rho0=rho0, level=C['LEVEL'],
             primary_endpoint='K5 step, final session, test_30, acquisition shots, F (seen readout, exact ties) vs NCM(aug)')
    completed = len(folds) >= MIN_FOLDS
    S['status'] = 'completed' if completed else 'confirmatory analysis not completed'
    if len(folds) < 2:
        raise Refuse('fewer than 2 DONE folds: nothing can be estimated')

    def sect(fn):
        try:
            return fn()
        except MissingInput as e:
            if strict:
                raise
            return dict(unavailable=str(e))

    # ---- primary, co-primary, S5
    R = C['R_PRIMARY'] if strict else None
    a, b = paired(tree, folds, CHIP_F, NCM_AUG, NEW, require_R=R)
    ha_a, ha_b = paired(tree, folds, CHIP_F, NCM_AUG, HA, require_R=R)
    if strict:
        for f in folds:                                 # chip and host saw identical shots (c1 U2(ii))
            rc = tree.runs(f, CHIP_F[0], 5, 'step', 'acq'); rh = tree.runs(f, NCM_AUG[0], 5, 'step', 'acq')
            if any(rc[r]['shots'] != rh[r]['shots'] for r in rc):
                raise Refuse(f'EOC_f{f}: F and host_aug K5 shots differ')
    s_new, s_ha = fset(a, b, c), fset(ha_a, ha_b, c)
    s5a = vc.s5a(b - c)
    h1 = single(tree, folds, NCM_AUG, NEW, K=1)
    t5b = vc.corrected_t(b - h1); s5b = dict(mean_K5_minus_K1=t5b['mean'], p=t5b['p_greater'], holds=bool(t5b['p_greater'] < C['ALPHA_S5B']))
    region = vc.region(s_new, s_ha, s5a['holds']) if completed else 'NC'
    hw = s_new['half_width']
    prec = dict(half_width=hw, imprecise=bool(not math.isfinite(hw) or hw > C['IMPRECISE_HALF_WIDTH']), rule='half-width > 0.30 or unbounded -> imprecise')
    try:
        pj = json.load(open(POWER_JSON)); prec['expected_median_half_width'] = {k: v['hw_median'] for k, v in pj['precision_target']['by_scaling'].items()}
        prec['power_json_sha256'] = vc.sha256_file(POWER_JSON); prec['planning_default'] = pj['precision_target']['planning_default']
    except Exception:
        if strict:                                      # G5 audit B minor 8: no placeholder fallback in a real run
            raise Refuse(f'power.json unreadable: {POWER_JSON}')
        prec['expected_median_half_width'] = A3_PLACEHOLDERS; prec['note'] = 'power.json unreadable: A3 placeholders shown (synthetic only)'
    S['primary'] = dict(theta_new=s_new, theta_HA=s_ha, chip_new_fold=a.tolist(), host_new_fold=b.tolist(), chip_HA_fold=ha_a.tolist(),
                        host_HA_fold=ha_b.tolist(), S5a=s5a, S5b=s5b, assay_sensitivity=s5b['holds'], region=region,
                        set_in_points=dict(host_above_chance=float(np.mean(b - c)),
                                           LB_pts=s_new['LB'] * float(np.mean(b - c)), UB_pts=s_new['UB'] * float(np.mean(b - c))),
                        precision=prec, D7_1_deficit=bool(s_new['kind'] == 'bounded' and s_new['UB'] < 1),
                        I7_1_inferior=bool(s_new['kind'] == 'bounded' and s_new['UB'] < r0),
                        smallest_passing_margin=(1 - s_new['LB']) if s_new['kind'] == 'bounded' else None)
    rho = rho_analysis(a, b, ha_a, ha_b, c, region)
    if opts.get('primary_only'):
        rho['variance_components_row'] = sect(lambda: variance_components(tree, folds, CHIP_F, NCM_AUG, NEW))
        S['rho'] = rho
        return S, decision_of(S, rho, None, None, None, completed)

    # ---- key secondaries (A1, S8)
    ks = {}
    def keysec(name, fn):
        def run():
            ka, kb, kha, khb = fn(); sn, sh = fset(ka, kb, c), fset(kha, khb, c)
            # §11.1 (PREFREEZE MAJOR-A): region at every rho of the grid; S5(a) stays the primary endpoint's (host b), as at rho0
            rbr = {str(r): (region_at(ka, kb, kha, khb, b, c, r) if completed else 'NC') for r in C['RHO_GRID']}
            return dict(theta_new=sn, theta_HA=sh, region=vc.region(sn, sh, s5a['holds']) if completed else 'NC',
                        region_by_rho=rbr, chip_new_fold=ka.tolist(), host_new_fold=kb.tolist())
        ks[name] = sect(run)
    keysec('meanK510', lambda: paired(tree, folds, CHIP_F, NCM_AUG, NEW, Ks=(5, 10)) + paired(tree, folds, CHIP_F, NCM_AUG, HA, Ks=(5, 10)))
    keysec('device', lambda: paired(tree, folds, CHIP_F, NCM_AUG, DEVICE_NEW, NEW) + paired(tree, folds, CHIP_F, NCM_AUG, DEVICE_HA, HA))
    keysec('masked', lambda: paired(tree, folds, CHIP_F_MASKED, NCM_AUG, NEW) + paired(tree, folds, CHIP_F_MASKED, NCM_AUG, HA))
    keysec('F1', lambda: paired(tree, folds, ('arms/F1.json', 'seen'), NCM_AUG, NEW) + paired(tree, folds, ('arms/F1.json', 'seen'), NCM_AUG, HA))
    ks_regions = {k: v['region'] for k, v in ks.items() if 'region' in v}
    S['key_secondaries'] = dict(results=ks, sentence=r19_sentence(region, ks_regions) if completed else None,
                                rule='R19: one sentence naming every key secondary whose region differs from the primary region')

    # ---- secondary family (Holm m = 4, A4) and mechanism clause (R8, A5)
    def fam_inputs():
        aa, ab = paired(tree, folds, CHIP_F, NCM_AUG, ALL)
        p71 = tost(aa - ab, C['TOST_DELTA'])
        c10, hp = paired(tree, folds, ('arms/C10.json', 'seen'), NCM_PLAIN, NEW)
        hwv, swv = paired(tree, folds, CHIP_F, ('arms/F_sw.json', 'seen'), NEW)
        sw4, h4 = paired(tree, folds, ('arms/F_sw.json', 'seen'), NCM_AUG, NEW)
        p73 = band_iut(hwv, swv, c, C['HWSW_BAND'])
        return dict(p={'S7.1': p71['p'], 'S7.2': ni_p(c10, hp, r0, c), 'S7.3': p73['p'], 'S7.4': p_greater(h4 - sw4)},
                    detail={'S7.1': dict(test='TOST F - NCM(aug), Acc(all), K5, +-2 points', **p71, diffs=(aa - ab).tolist()),
                            'S7.2': dict(test='C10 vs NCM(plain), new, K5, NI at r0', set=fset(c10, hp, c)),
                            'S7.3': dict(test='F (HW) vs F_sw, new, K5, band [0.9, 1/0.9], IUT', **p73, set=fset(hwv, swv, c)),
                            'S7.4': dict(test='F_sw deficit vs NCM(aug), new, K5, one-sided (H0 theta_sw >= 1)', set=fset(sw4, h4, c))})
    fi = sect(fam_inputs)
    gate_open = completed and s5a['holds']
    reason = 'confirmatory analysis not completed' if not completed else 'S5(a) does not hold'
    if 'unavailable' in fi:                            # synthetic trees only (strict mode raises): NaN p -> never rejected
        fam = secondary_family({k: math.nan for k in ('S7.1', 'S7.2', 'S7.3', 'S7.4')}, gate_open, reason)
        for k in fam:
            fam[k]['detail'] = dict(unavailable=fi['unavailable'])
    else:
        fam = secondary_family(fi['p'], gate_open, reason)
        for k in fam:
            fam[k]['detail'] = fi['detail'][k]
    def hwsw():
        F, Fs = paired(tree, folds, CHIP_F, ('arms/F_sw.json', 'seen'), NEW)
        _, Fa = paired(tree, folds, ('arms/F_sw.json', 'seen'), ('arms/F_sw_alt.json', 'seen'), NEW)
        _, Fe = paired(tree, folds, ('arms/F_sw.json', 'seen'), ('arms/F_sw_eps.json', 'seen'), NEW)
        out = hwsw_systematic(F, Fs, Fa, Fe)
        gap = float(np.mean(b - a)); step = float(np.mean(Fs - F))
        out.update(gap_host_minus_chip=gap, step_sw_minus_hw=step, hw_share_of_gap=(step / gap) if gap > 0 else None)
        return out
    hs = sect(hwsw)
    if 'unavailable' in hs:
        clause, why = None, 'HW-SW inputs unavailable'
    else:
        clause, why = mechanism_clause(region, fam, hs['hw_share_of_gap'], hs['systematic'] and hs['mean_hw_minus_sw'] < 0)
    S['secondary_family'] = dict(gate='S5(a) only (A4)', gate_open=gate_open, tests=fam, alpha=C['ALPHA_HOLM'], m=C['HOLM_M'])
    S['hw_sw'] = hs; S['mechanism'] = dict(clause=clause, reason=why)
    # secondary p across the rho grid (descriptive)
    if 'unavailable' not in fi:
        aa, ab = paired(tree, folds, CHIP_F, NCM_AUG, ALL); c10, hp = paired(tree, folds, ('arms/C10.json', 'seen'), NCM_PLAIN, NEW)
        hwv, swv = paired(tree, folds, CHIP_F, ('arms/F_sw.json', 'seen'), NEW); sw4, h4 = paired(tree, folds, ('arms/F_sw.json', 'seen'), NCM_AUG, NEW)
        def fam_rho(rr):
            return {'S7.1': tost(aa - ab, C['TOST_DELTA'], rr)['p'], 'S7.2': ni_p(c10, hp, r0, c, rr),
                    'S7.3': band_iut(hwv, swv, c, C['HWSW_BAND'], rr)['p'], 'S7.4': p_greater(h4 - sw4, rr)}
        rho['secondary_p_by_rho'] = {str(rr): fam_rho(rr) for rr in C['RHO_GRID']}
        rho['secondary_break_even_rho'] = secondary_break_even(fam_rho, gate_open)
    rho['variance_components_row'] = sect(lambda: variance_components(tree, folds, CHIP_F, NCM_AUG, NEW))
    S['rho'] = rho

    # ---- descriptive
    nb = C['N_BASE']
    pt = sect(lambda: per_type(tree, folds, nb, strict))
    jk = jackknife(a, b, ha_a, ha_b, c)
    S['diagnostics'] = diagnostics((a - c) - r0 * (b - c), a - b, None if isinstance(pt, dict) else pt[1],
                                   opts.get('boot_B', C['BOOT_B']), vc.BOOT_SEED, jk, c)
    if isinstance(pt, dict):
        S['per_type'] = pt
    else:
        rows, _, flags = pt
        dfl = [r['diff'] for r in rows if r['shares_subclass_with_base'] is True]
        dno = [r['diff'] for r in rows if r['shares_subclass_with_base'] is False]
        S['per_type'] = dict(rows=rows, subclass_covariate=dict(
            unit=f'new type ({len(rows)} types over {len(folds)} folds); flag = shares its XML subclass with a base type of its fold',
            n_flagged=len(dfl), n_unflagged=len(dno), n_unknown=sum(r['shares_subclass_with_base'] is None for r in rows),
            mean_chip_minus_host_flagged=float(np.mean(dfl)) if dfl else None,
            mean_chip_minus_host_unflagged=float(np.mean(dno)) if dno else None,
            difference_flagged_minus_unflagged=float(np.mean(dfl) - np.mean(dno)) if dfl and dno else None,
            label='descriptive covariate (S17); types share folds, so no test'))
    def decomp():
        steps = []
        for fld, path in (('new', NEW), ('base', BASE), ('HA', HA)):
            vals = [single(tree, folds, spec, path) for _, spec in DECOMP]
            for i in range(1, len(DECOMP)):
                steps.append(dict(field=fld, step=f'{DECOMP[i - 1][0]} -> {DECOMP[i][0]}', diff_ci=corrected_ci(vals[i] - vals[i - 1])))
            steps.append(dict(field=fld, step=f'{DECOMP[0][0]} -> {DECOMP[-1][0]} (total)', diff_ci=corrected_ci(vals[-1] - vals[0])))
        return dict(chain=[k for k, _ in DECOMP], steps=steps, note='paired fold differences, 95% corrected CI (rho0 = 0.125), K5 step final test_30')
    S['decomposition'] = sect(decomp)
    S['c0_sensitivity'] = dict(theta_new=fset(a, b, 0.0), theta_HA=fset(ha_a, ha_b, 0.0))
    def margins():
        rs = np.round(np.arange(0.50, 1.0001, 0.01), 2)
        aa, ab = paired(tree, folds, CHIP_F, NCM_AUG, ALL); ds = np.round(np.arange(0, 5.0001, 0.1), 1)
        tp = [tost(aa - ab, dd)['p'] for dd in ds]; passing = [float(dd) for dd, p in zip(ds, tp) if p < 0.05]
        return dict(r=rs.tolist(), p_new=[ni_p(a, b, r, c) for r in rs], p_HA=[ni_p(ha_a, ha_b, r, c) for r in rs],
                    tost_delta=ds.tolist(), tost_p=tp, smallest_passing_delta=passing[0] if passing else None,
                    smallest_passing_delta_frac_of_host_above_chance=(passing[0] / float(np.mean(ab - c))) if passing else None)
    S['margin_curves'] = sect(margins)
    def t45():
        a4, b4 = paired(tree, folds, CHIP_F, NCM_AUG, NEW, test='test45'); h4a, h4b = paired(tree, folds, CHIP_F, NCM_AUG, HA, test='test45')
        sn4 = fset(a4, b4, c); s54 = vc.s5a(b4 - c); reg4 = vc.region(sn4, fset(h4a, h4b, c), s54['holds'])
        same_sign = bool(np.sign(s_new['est'] - 1) == np.sign(sn4['est'] - 1))
        overlap = bool(max(s_new['LB'], sn4['LB']) <= min(s_new['UB'], sn4['UB'])) if (s_new['kind'] == 'bounded' and sn4['kind'] == 'bounded') else True
        return dict(theta_new=sn4, S5a=s54, region_descriptive=reg4, consistent=same_sign and overlap,
                    rule='consistent = same sign of theta_hat - 1 and overlapping 95% sets (S11)', label='descriptive (harder pool; not image-fresh, §1)')
    S['test45'] = sect(t45)
    S['tables'] = sect(lambda: tables(tree, folds))
    S['five_q'] = sect(lambda: five_q(tree, folds))
    def chipside():
        out = {}
        for arm in ('F', 'C10'):
            m = paired(tree, folds, (f'arms/{arm}.json', 'masked'), (f'arms/{arm}.json', 'seen'), NEW)
            out[f'{arm}_masked_minus_unmasked_new'] = corrected_ci(m[0] - m[1])
        neg = [sum(r['sessions'][-1]['test30']['masked'].get('n_all_neginf_rows', 0) for r in tree.runs(f, 'arms/F.json', 5, 'step', 'acq').values())
               for f in folds]
        out['F_masked_all_neginf_rows_per_fold'] = neg                       # A11.4 flag
        tp = []
        for f in folds:
            rs = tree.runs(f, 'arms/F.json', 5, 'step', 'acq')
            if all('trained_per_class' in r for r in rs.values()):
                tp.append(np.mean([r['trained_per_class'] for r in rs.values()], 0).tolist())
        out['F_trained_units_per_class_K5'] = tp or None
        nb_c, nb_h = paired(tree, folds, CHIP_F, NCM_AUG, ('new_to_base_mass',))
        out['new_to_base_mass'] = dict(chip_F=nb_c.tolist(), host_ncm_aug=nb_h.tolist(), diff_ci=corrected_ci(nb_c - nb_h))
        return out
    S['chip_side'] = sect(chipside)
    S['weight_agreement'] = sect(lambda: weight_agreement(tree, folds))
    S['argmax_agreement'] = sect(lambda: argmax_agreement(tree, folds))
    S['predict_classes'] = predict_classes_check(tree, folds, strict)
    S['joint_reference'] = joint_summary(tree, folds)
    S['efficiency'] = efficiency(tree, folds)
    S['post_run_power'] = postrun_power(a, b, c, s_new)
    S['post_run_power']['winners_curse'] = winners_curse(s_new, fam if gate_open else None)
    if not opts.get('no_scores'):
        S['scores'] = sect(lambda: score_analyses(tree, folds, nb, C['N_NEW']))
    return S, decision_of(S, rho, ks, fam, clause, completed)


def decision_of(S, rho, ks, fam, clause, completed):
    p = S['primary']; region = p['region']
    d = dict(status=S['status'], n_folds_done=S['n_folds_done'], folds_failed=S['folds_failed'], region=region,
             primary=dict(est=p['theta_new']['est'], LB=p['theta_new']['LB'], UB=p['theta_new']['UB'], kind=p['theta_new']['kind'],
                          half_width=p['precision']['half_width']),
             imprecise=p['precision']['imprecise'], robust_label=rho['robust_label'] if completed else None,
             mechanism_clause=clause, key_secondary_sentence=S.get('key_secondaries', {}).get('sentence'),
             S5a=p['S5a']['holds'], S5b=p['S5b']['holds'], assay_sensitivity=p['S5b']['holds'])
    d['title_row'] = title_row(d)
    return d


# ------------------------------------------------------------------ entry point
def fold_status(root):
    done, failed, bad = [], [], []
    for f in range(C['N_FOLDS']):
        fd = vf.fold_dir(root, f); D, F_ = os.path.exists(f'{fd}/DONE'), os.path.exists(f'{fd}/FAILED')
        if D and not F_:
            done.append(f)
        elif F_ and not D:
            failed.append(f)
        else:
            bad.append((f, 'both DONE and FAILED' if D else 'neither DONE nor FAILED'))
    return done, failed, bad


def done_check(root, folds, shas):
    for f in folds:
        fd = vf.fold_dir(root, f) + os.sep
        rec = (json.load(open(f'{fd}DONE')) or {}).get('sha256') or {}
        for p, h in shas.items():
            if p.startswith(fd):
                rel = p[len(fd):]
                if rec.get(rel) != h:
                    raise Refuse(f'EOC_f{f}/{rel}: SHA-256 differs from (or is missing in) the DONE record')


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--synthetic', action='store_true'); ap.add_argument('--root'); ap.add_argument('--out-dir')
    ap.add_argument('--freeze-file'); ap.add_argument('--freeze-repo'); ap.add_argument('--primary-only', action='store_true')
    ap.add_argument('--boot-B', type=int); ap.add_argument('--no-scores', action='store_true')
    ap.add_argument('--strict', action='store_true', help='tests: apply the real-run integrity checks to a synthetic tree')
    a = ap.parse_args(argv); t0 = time.time()
    test_only = [a.root, a.out_dir, a.freeze_file, a.freeze_repo, a.primary_only or None, a.boot_B, a.no_scores or None, a.strict or None]
    if not a.synthetic and any(x is not None for x in test_only):
        raise Refuse('--root, --out-dir, --freeze-*, --primary-only, --boot-B, --no-scores and --strict are for --synthetic tests only')
    if a.synthetic:
        if not a.root or not a.out_dir:
            raise Refuse('--synthetic needs --root and --out-dir')
        root, out = os.path.abspath(a.root), os.path.abspath(a.out_dir)
        if root == os.path.abspath(vc.RUNS) or out == os.path.abspath(EVID):
            raise Refuse('--synthetic must not use the real runs_v7 root or the evidence folder')
        if a.freeze_file:
            try:
                vc.verify_freeze(a.freeze_file, a.freeze_repo or root)
            except vc.FreezeError as e:
                raise Refuse(f'freeze check failed: {e}')
    else:
        root, out = vc.RUNS, EVID
        try:
            vc.verify_freeze(script=os.path.abspath(__file__))
        except vc.FreezeError as e:
            raise Refuse(f'freeze check failed: {e}')
    done, failed, bad = fold_status(root)
    if bad:
        raise Refuse('fold markers incomplete: ' + '; '.join(f'EOC_f{f}: {w}' for f, w in bad))
    tree = Tree(root)
    opts = dict(synthetic=a.synthetic, primary_only=a.primary_only, boot_B=a.boot_B if a.boot_B is not None else C['BOOT_B'],
                no_scores=a.no_scores, strict=a.strict)
    S, D = analyze(tree, done, failed, opts)
    S['synthetic'] = D['synthetic'] = bool(a.synthetic)
    S['decision'] = D
    strict = (not a.synthetic) or a.strict
    if strict:
        shas = {p: vc.sha256_file(p) for p in sorted(tree.read)}
        done_check(root, done, shas)                    # G5 audit B minor 9: every fold file read == its DONE record
        S['inputs_sha256'] = {os.path.relpath(p, vc.REPO if not a.synthetic else root): h for p, h in shas.items()}
        S['done_hash_check'] = 'every file read under a fold matched the SHA-256 recorded in its DONE'
    else:
        S['inputs'] = sorted(os.path.relpath(p, root) for p in tree.read)
    S, D = strict_json(S), strict_json(D)               # strict JSON: no NaN / Infinity tokens
    write_strict(f'{out}/summary_EOC.json', S); write_strict(f'{out}/decision.json', D)
    vc.write_meta(f'{out}/summary_EOC.json', os.path.abspath(__file__), sys.argv if argv is None else ['v7_aggregate.py'] + list(argv),
                  time.time() - t0, dict(synthetic=bool(a.synthetic)))
    print(f'{out}/summary_EOC.json'); print(f'{out}/decision.json')
    return S, D


def main():
    try:
        run()
    except (Refuse, MissingInput) as e:                 # a missing input in a real run is a refusal, never a partial summary
        print(f'v7_aggregate refused: {type(e).__name__}: {e}', file=sys.stderr); return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
