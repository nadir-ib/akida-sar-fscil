import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np, akida
from akida import Model, InputData, FullyConnected, AkidaUnsupervised
dev = akida.devices()[0]
print("device:", dev.desc if hasattr(dev,'desc') else dev, "NPs:", len(dev.mesh.nps) if hasattr(dev,'mesh') else '?')

def probe(nchan, units, W, input_bits):
    try:
        m = Model()
        m.add(InputData(input_shape=(1,1,nchan), input_bits=input_bits, name='in'))
        m.add(FullyConnected(units=units, name='edge', activation=False))
        m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=5, learning_competition=0.1))
        m.map(dev, hw_only=True)
        seq = m.sequences[0]
        nnp = sum(len(p.layers) for p in seq.passes) if hasattr(seq,'passes') else -1
        return f"OK  comps={len(m.sequences[0].program) if False else ''} stats_ok"
    except Exception as e:
        return "FAIL: " + str(e).split('\n')[0][:160]

for nchan in (512, 1024, 2048, 4096):
    for ib in (1, 2, 4):
        print(f"chan={nchan:5d} bits={ib} units=50 W=30 -> {probe(nchan,50,30,ib)}")
