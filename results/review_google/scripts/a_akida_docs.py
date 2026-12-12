"""Print akida docstrings related to edge learning (no device opened)."""
import akida, inspect
print('akida', akida.__version__, akida.__file__)
for name in ('AkidaUnsupervised', 'Model', 'FullyConnected', 'Layer'):
    o = getattr(akida, name, None)
    if o is None: continue
    print('=' * 20, name); print(o.__doc__)
    for a in dir(o):
        if any(k in a.lower() for k in ('plastic', 'compet', 'learn', 'fit', 'compile', 'threshold', 'num_weights')):
            d = getattr(getattr(o, a), '__doc__', None)
            print('---', name + '.' + a); print(d)
