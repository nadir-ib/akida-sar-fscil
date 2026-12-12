import os,sys,json,time
os.environ["TF_USE_LEGACY_KERAS"]="1"; os.environ["CUDA_VISIBLE_DEVICES"]="0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
rd=sys.argv[1]; ARCH=sys.argv[2] if len(sys.argv)>2 else 'resnet50'
d=np.load(rd+'/arrays.npz')
Xtr,ytr,Xva,yva,Xte,yte=d['Xtr'],d['ytr'],d['Xva'],d['yva'],d['Xte'],d['yte']
nc=int(ytr.max()+1)
def prep(X):
    X=X.astype('float32')
    if X.ndim==3: X=X[...,None]
    return np.repeat(X,3,-1)
Xtr3,Xva3,Xte3=prep(Xtr),prep(Xva),prep(Xte)
# same augmentation family as ours: random shift +-8 px, 2 extra copies
rng=np.random.default_rng(1)
def shift(X):
    o=np.empty_like(X)
    for i in range(len(X)):
        dx,dy=rng.integers(-8,9,2); o[i]=np.roll(np.roll(X[i],dy,0),dx,1)
    return o
Xa=np.concatenate([Xtr3,shift(Xtr3),shift(Xtr3)]); ya=np.concatenate([ytr]*3)
base=dict(resnet50=keras.applications.ResNet50, resnet101=keras.applications.ResNet101,
          densenet121=keras.applications.DenseNet121, effb0=keras.applications.EfficientNetB0)[ARCH]
pp=dict(resnet50=keras.applications.resnet50.preprocess_input,
        resnet101=keras.applications.resnet.preprocess_input,
        densenet121=keras.applications.densenet.preprocess_input,
        effb0=lambda x:x)[ARCH]
b=base(include_top=False,weights='imagenet',input_shape=(128,128,3),pooling='avg')
inp=keras.Input((128,128,3)); x=layers.Lambda(pp)(inp); x=b(x)
x=layers.Dropout(0.3)(x); out=layers.Dense(nc)(x)
m=keras.Model(inp,out)
m.compile(keras.optimizers.Adam(1e-4),keras.losses.SparseCategoricalCrossentropy(from_logits=True),['accuracy'])
cb=[keras.callbacks.EarlyStopping('val_accuracy',patience=15,restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau('val_accuracy',factor=0.5,patience=6,min_lr=1e-6)]
t0=time.time()
m.fit(Xa,ya,batch_size=32,validation_data=(Xva3,yva),epochs=80,verbose=0,callbacks=cb)
tt=time.time()-t0
r={'run':os.path.basename(rd),'arch':ARCH,'params':int(m.count_params()),
   'val':float(m.evaluate(Xva3,yva,verbose=0)[1]),'test':float(m.evaluate(Xte3,yte,verbose=0)[1]),
   'train_s':tt,'n_train':int(len(Xtr))}
print("JSON "+json.dumps(r))
