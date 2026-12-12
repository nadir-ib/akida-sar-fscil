"""Evrensel/olumsuz niceleyici tarayicisi.

Tur 7 ve 8'in dersi: her "no / every / all / only / never / any / none" ifadesi, YAZILDIGI
ANDA karsi ornek aranarak dogrulanmali. Uc kez ayni kaliba dusuldugu icin bu artik bir not
degil, kosulabilir bir kontrol.

Betik ONAYLAMAZ. Yalnizca niceleyici tasiyan her cumleyi cikarir ve her biri icin karsi
ornek arandigina dair bir kayit ister. Kayit dosyasi: docs/paper/quantifier_log.md
"""
import re, sys, os, argparse, json, hashlib

Q = r'\b(no|not|none|never|nothing|nowhere|every|each|all|any|only|always|entirely|' \
    r'without|cannot|neither|nor)\b'

ap=argparse.ArgumentParser()
ap.add_argument('path'); ap.add_argument('--log', default='docs/paper/quantifier_log.md')
ap.add_argument('--json', action='store_true')
A=ap.parse_args()

text=open(A.path).read()
body='\n'.join(l for l in text.split('\n') if not l.lstrip().startswith('#'))
sents=[x.strip() for x in re.split(r'(?<=[.!?])\s+', ' '.join(body.split())) if x.strip()]

hits=[]
for i,s in enumerate(sents):
    found=sorted({m.group(1).lower() for m in re.finditer(Q, s, re.I)})
    if found: hits.append({'n':i+1,'quantifiers':found,'sentence':s})

logged=set()
if os.path.exists(A.log):
    for m in re.finditer(r'^- \[(x| )\]\s+`([0-9a-f]{12})`', open(A.log).read(), re.M):
        if m.group(1)=='x': logged.add(m.group(2))

def key(s): return hashlib.sha256(s.encode()).hexdigest()[:12]
for h in hits: h['key']=key(h['sentence']); h['checked']=h['key'] in logged

if A.json:
    print(json.dumps(hits, indent=1)); sys.exit(0)

unchecked=[h for h in hits if not h['checked']]
stale=sorted(logged - {h['key'] for h in hits})
print(f"{os.path.basename(A.path)}: {len(sents)} cumle, {len(hits)} niceleyici tasiyan cumle, "
      f"{len(unchecked)} karsi ornek araması KAYITSIZ, {len(stale)} BAYAT kayit")
if stale:
    print(f"\n  BAYAT (cumle yeniden yazilmis, denetimi artik hicbir seye karsilik gelmiyor):")
    for k in stale: print(f"    {k}")
for h in unchecked:
    print(f"\n  [{h['key']}] {'/'.join(h['quantifiers'])}")
    print(f"    {h['sentence'][:150]}")
sys.exit(1 if unchecked else 0)
