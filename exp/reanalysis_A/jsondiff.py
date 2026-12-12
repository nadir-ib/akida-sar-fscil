"""Recursive numeric diff of two JSON trees: count of leaves, number differing, max abs diff, and the first examples."""
import json, sys, math
def walk(a, b, p, acc):
    if isinstance(a, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b: acc['struct'].append(p + '/' + str(k)); continue
            walk(a[k], b[k], p + '/' + str(k), acc)
    elif isinstance(a, list):
        if len(a) != len(b): acc['struct'].append(p); return
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f'{p}[{i}]', acc)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        acc['n'] += 1; d = abs(a - b)
        if d > 0 or (isinstance(a, float) and math.isnan(a) != math.isnan(b)):
            acc['ndiff'] += 1; acc['max'] = max(acc['max'], d)
            if len(acc['ex']) < 8: acc['ex'].append((p, a, b))
    else:
        acc['n'] += 1
        if a != b: acc['ndiff'] += 1; acc['ex'].append((p, a, b)) if len(acc['ex']) < 8 else None
def diff(a, b, skip=()):
    acc = dict(n=0, ndiff=0, max=0.0, ex=[], struct=[])
    walk({k: v for k, v in a.items() if k not in skip}, {k: v for k, v in b.items() if k not in skip}, '', acc); return acc
if __name__ == '__main__':
    a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    r = diff(a, b, skip=tuple(sys.argv[3].split(',')) if len(sys.argv) > 3 else ())
    print(json.dumps(r, indent=1, default=str))
