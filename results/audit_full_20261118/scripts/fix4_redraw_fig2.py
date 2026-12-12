"""Council round 2 (Editor 4): redraw Figure 2 (v7_frontier) with the corrected legend / chance label only.

No analysis is rerun: draw() of exp/v7_posthoc.py is called on the SAVED docs/paper/evidence/v7_posthoc/frontier.json.
The old draw() (exp/v7_posthoc.pre_council.py) and the new draw() are both rendered from the same file; every plotted
Line2D (x, y data, style), the axis limits and the text strings are extracted and compared. The only permitted
differences are the two strings changed (legend label of F1_sw, chance label). The new figure is then written to
docs/paper/figures/v7_frontier.{pdf,png}; the old artwork is kept in scripts/fix4_fig2_backup/.
Run: /home/umut/DEV/neuromorphic/venv/bin/python docs/paper/evidence/audit_full_20261118/scripts/fix4_redraw_fig2.py
"""
import importlib.util, json, os, sys, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp')
FR = json.load(open(f'{REPO}/docs/paper/evidence/v7_posthoc/frontier.json'))
SCR = os.path.dirname(os.path.abspath(__file__))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def capture(mod, figpath):
    mod.FIG = figpath
    held = {}
    real_close = plt.close
    plt.close = lambda fig=None: held.setdefault('fig', fig)
    try:
        info = mod.draw(FR)
    finally:
        plt.close = real_close
    fig = held['fig']; ax = fig.axes[0]
    lines = [(np.asarray(l.get_xdata(), float), np.asarray(l.get_ydata(), float), l.get_color(), str(l.get_linestyle()),
              l.get_linewidth(), l.get_marker()) for l in ax.lines]
    texts = sorted(t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text())
    out = dict(lines=lines, texts=texts, xlim=ax.get_xlim(), ylim=ax.get_ylim(), size=tuple(fig.get_size_inches()), info=info)
    real_close(fig)
    return out


old = capture(load(f'{REPO}/exp/v7_posthoc.pre_council.py', 'v7_old'), f'{SCR}/fix4_scratch_old')
new = capture(load(f'{REPO}/exp/v7_posthoc.py', 'v7_new'), f'{REPO}/docs/paper/figures/v7_frontier')

assert len(old['lines']) == len(new['lines']), 'line count differs'
npts = 0
for a, b in zip(old['lines'], new['lines']):
    assert np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1], equal_nan=True), 'plotted data differ'
    assert a[2:] == b[2:], 'line style differs'
    npts += a[0].size
assert old['xlim'] == new['xlim'] and old['ylim'] == new['ylim'] and old['size'] == new['size']
# plotted series equal the saved frontier.json series (threshold-averaged curves and default points)
k = 0
for nm in ['continuous NCM(aug)', 'binary NCM(aug)', 'binary prototype(aug)', 'F1_sw', 'F chip', 'F_sw']:   # FIG_STYLE order
    ta = FR['series'][nm]['threshold_averaged']; dp = FR['series'][nm]['default_point']
    # first two lines are the chance axhline/axvline
    xb, yb = new['lines'][2 + 2 * k][0], new['lines'][2 + 2 * k][1]
    assert np.array_equal(xb, np.asarray(ta['base'])) and np.array_equal(yb, np.asarray(ta['new']))
    assert new['lines'][3 + 2 * k][0][0] == dp['base'] and new['lines'][3 + 2 * k][1][0] == dp['new']
    k += 1
only_old = sorted(set(old['texts']) - set(new['texts'])); only_new = sorted(set(new['texts']) - set(old['texts']))
assert only_old == ['chance 2.5% (grey lines: base, new)', 'rule, 1 unit/class (F1_sw)'], only_old
assert only_new == ['chance 2.5% (40-way; grey lines)', 'rule, 1 neuron/class (F1_sw)'], only_new
for ext in ('pdf', 'png'):
    p = f'{SCR}/fix4_scratch_old.{ext}'
    if os.path.exists(p):
        os.remove(p)
md5 = {e: hashlib.md5(open(f'{REPO}/docs/paper/figures/v7_frontier.{e}', 'rb').read()).hexdigest() for e in ('pdf', 'png')}
print(f'lines compared: {len(new["lines"])}, points compared: {npts}; all plotted data and styles identical')
print('text changed:', only_old, '->', only_new)
print('font sizes (pt):', new['info']['text_sizes_pt'], 'width cm:', new['info']['width_cm'])
print('new artwork md5:', md5)
