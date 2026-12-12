"""Fill the frozen ADDENDUM §7.3/§8 templates (parsed from the frozen protocol text) with the VERIFIER's numbers and compare
with the sentences in analysis_v8c.json. Run: python -I sentences.py <repo_root>"""
import sys, json, re
R = sys.argv[1]
add = open(f'{R}/docs/paper/evidence/v8c/ADDENDUM_V8C.md', encoding='utf-8').read().splitlines()
row = lambda h: next(l for l in add if l.startswith(f'| {h} |') and l.count('"') >= 2)
quoted = lambda l: re.findall(r'"([^"]+)"', l)
V = json.load(open(f'{R}/docs/paper/evidence/v8c/verify_postrun_scripts/recompute_out.json'))
A = json.load(open(f'{R}/docs/paper/evidence/v8c/results/analysis_v8c.json'))
f2 = lambda x: f'{x:.2f}'
def fill(t, X, d, a, b):
    return t.replace('X points', f'{f2(X)} points').replace('difference d', f'difference {f2(d)}').replace('by d points', f'by {f2(d)} points') \
            .replace('interval a to b', f'interval {f2(a)} to {f2(b)}')
ok = 0; n = 0
def chk(name, exp, got):
    global ok, n
    n += 1; ok += exp == got; print(('MATCH ' if exp == got else 'DIFFER') + ' ' + name); 
    if exp != got: print('  expected:', exp, '\n  got     :', got)
fam = V['family']
for h in ('H6', 'H1', 'H3'):
    v = fam[h]; t = quoted(row(h))[0 if v['holm_rejected'] else 1]
    chk(h, fill(t, abs(v['mean']), v['mean'], v['lo'], v['hi']), A['family']['tests'][h]['sentence'])
chk('H6+H1', A['family']['tests']['H6']['sentence'] + ' ' + A['family']['tests']['H1']['sentence'], A['family']['sentence_H6_with_H1'])
h7 = V['descriptive']['H7']; t7 = quoted(row('H7 (descriptive)'))[0 if h7['hi'] < 0 else 1]
chk('H7', fill(t7, abs(h7['mean']), h7['mean'], h7['lo'], h7['hi']), A['descriptive']['H7_descriptive_Fsep_sw_minus_sameW_proto_ausuc']['sentence'])
h5 = V['H5']; q5 = quoted(row('H5 (descriptive)')); assert h5['region'] in ('S', 'A')
chk('H5', q5[3].replace('θ', f2(h5['theta_new']['est'])).replace('by LB', f"by {f2(h5['theta_new']['LB'])}"), A['descriptive']['H5_K10']['sentence'])
# abstract (§8): head + core(H6 and H1 confirmed) + tail(H3 confirmed after first core)
hd = next(l for l in add if 'Head: "' in l); head = re.search(r'Head: "(.*?)…"', hd).group(1)
cr = next(l for l in add if 'H6 and H1 confirmed:' in l); core = re.search(r'"… (.*?)";', cr).group(1)
tl = next(l for l in add if l.strip().startswith('Tail: H3 confirmed')); tail = re.search(r'H3 confirmed: "(.*?)" after', tl).group(1)
v6, v1, v3 = fam['H6'], fam['H1'], fam['H3']
assert v6['holm_rejected'] and v1['holm_rejected'] and v3['holm_rejected']
core = core.replace('X6 points, a6 to b6', f"{f2(abs(v6['mean']))} points, {f2(v6['lo'])} to {f2(v6['hi'])}").replace('X1 points, a1 to b1', f"{f2(abs(v1['mean']))} points, {f2(v1['lo'])} to {f2(v1['hi'])}")
tail = tail.replace('X3 points, a3 to b3', f"{f2(abs(v3['mean']))} points, {f2(v3['lo'])} to {f2(v3['hi'])}")
chk('abstract', head + core + tail, A['family']['abstract_sentence'])
print(f'sentences checked {n}, matching {ok}')
