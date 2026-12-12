import os,sys,json
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from cnn2snn import quantize, quantize_layer, convert, set_akida_version, AkidaVersion
SGF=int(sys.argv[1]); W=int(sys.argv[2]) if len(sys.argv)>2 else 30
SG='spikegen_relu'
R=lambda **kw: layers.ReLU(max_value=3.75,**kw)
m=keras.Sequential([
    keras.Input((128,128,1)),
    layers.Conv2D(32,3,strides=2,padding='same',use_bias=False), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(64,3,padding='same',use_bias=False), layers.MaxPool2D(padding='same'),
        layers.BatchNormalization(), R(),
    layers.SeparableConv2D(128,3,padding='same',use_bias=False), layers.MaxPool2D(padding='same'),
        layers.BatchNormalization(), R(),
    layers.SeparableConv2D(256,3,padding='same',use_bias=False), layers.MaxPool2D(padding='same'),
        layers.BatchNormalization(), R(),
    layers.SeparableConv2D(512,3,padding='same',use_bias=False), layers.GlobalAvgPool2D(keepdims=True),
        layers.BatchNormalization(), R(),
    layers.SeparableConv2D(SGF,3,padding='same',use_bias=False,name='spikegen'),
        layers.BatchNormalization(), R(name=SG),
    layers.Flatten(), layers.Dense(5,use_bias=False)])
with set_akida_version(AkidaVersion.v1):
    q=quantize(m,weight_quantization=4,activ_quantization=4,input_weight_quantization=8)
    q=quantize_layer(q,SG,1)
    ak=convert(q)
import akida
from akida import FullyConnected, AkidaUnsupervised
dev=akida.devices()[0]
out={'sg_filters':SGF,'W':W,'keras_params':int(m.count_params())}
try:
    ak.map(dev,hw_only=True)
    from tracker import Tracker
    cc={str(k).split('.')[-1]:v for k,v in ak.component_count.items()}
    layers_info=[]
    for l in ak.layers:
        names=list(l.get_variable_names())
        wv={n:l.get_variable(n) for n in names if 'weight' in n.lower()}
        nw=int(sum(v.size for v in wv.values())) if wv else 0
        wb=getattr(l.parameters,'weights_bits',None) or 8
        layers_info.append({'name':l.name,'n_weights':nw,'bytes':nw*wb/8,
                            'in':list(l.input_dims),'out':list(l.output_dims),
                            'nps':len(l.mapping.nps) if getattr(l.mapping,'nps',None) is not None else None})
    out['dense_model']={'components':sum(cc.values()),'component_count':cc,
        'device_nps':len(dev.mesh.nps),'passes':len(ak.sequences[0].passes),
        'program_bytes':len(ak.sequences[0].program) if ak.sequences[0].program else None,
        'footprint_bytes':sum(l['bytes'] for l in layers_info),'layers':layers_info}
except Exception as e:
    out['dense_model']={'FAIL':str(e).split('\n')[0][:300]}
try:
    ak.pop_layer()
    ak.add(FullyConnected(name='edge',units=50,activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=5,learning_competition=0.1))
    ak.map(dev,hw_only=True)
    cc={str(k).split('.')[-1]:v for k,v in ak.component_count.items()}
    out['edge_model']={'components':sum(cc.values()),'component_count':cc,
        'passes':len(ak.sequences[0].passes),
        'program_bytes':len(ak.sequences[0].program) if ak.sequences[0].program else None,
        'edge_nps':len(ak.layers[-1].mapping.nps) if getattr(ak.layers[-1].mapping,'nps',None) is not None else None}
    # timing
    X=(np.random.rand(64,128,128,1)*255).astype('uint8')
    import time
    ak.forward(X[:8])
    t=time.perf_counter(); ak.forward(X); dt=time.perf_counter()-t
    out['edge_model']['throughput_img_s']=len(X)/dt
except Exception as e:
    out['edge_model']={'FAIL':str(e).split('\n')[0][:300]}
print("RESULT "+json.dumps(out))
