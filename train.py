"""Spatial block cross-validation: every group has its own out-of-fold predictions."""
from pathlib import Path
import csv,hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import LeaveOneGroupOut
from volume import features,predict
from collect import load,rank,file,BASE,verify

out=Path(__file__).resolve().parent/'results'
def run():
    out.mkdir(exist_ok=True)
    blocks=load()
    keys=rank(blocks)[:32]
    assert len(keys)==20
    verify(keys)
    samples=[]; matrices=[]
    for i,k in enumerate(keys):
        b=file(k).read_bytes()
        assert len(b)==128**3
        # Merge points mapping to the same voxel and drop conflicts.
        vox={}
        for z,y,x,v,name in blocks[k]: vox.setdefault((z,y,x),set()).add(v)
        loc=[(*p,next(iter(s))) for p,s in sorted(vox.items()) if len(s)==1]
        a=np.array(loc)
        cached=file(k).with_suffix('.npz')
        digest=hashlib.sha256(b).hexdigest()
        revision=hashlib.sha256((Path(__file__).with_name('volume.py').read_bytes()+a.tobytes()+digest.encode())).hexdigest()
        if cached.exists() and str(np.load(cached)['revision'])==revision:
            xx=np.load(cached)['x']
        else:
            idx=tuple(a[:,:3].T)
            volume=np.frombuffer(b,dtype='u1').reshape((128,)*3)
            xx=np.column_stack([channel[idx] for channel in features(volume)])
            np.savez(cached,x=xx,revision=revision)
        matrices.append(xx)
        samples.extend((i,*r) for r in loc)
        print(i,len(a),'samples',flush=True)
    x=np.vstack(matrices).astype('f8')
    s=np.array(samples)
    y=s[:,-1]
    # Group touching blocks, to avoid evaluation along the same local scribble.
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.distance import cdist
    _,labels=connected_components((cdist(keys,keys,'chebyshev')<=1).astype(int),directed=False)
    groups=labels[s[:,0]]
    def fit(X,y,g):
        local=np.bincount(g)
        weights=1/np.sqrt(local[g])
        weights/=weights.mean()
        return LogisticRegression(C=.4,max_iter=2000,solver='lbfgs',class_weight='balanced').fit(X,y,sample_weight=weights)
    pred=np.zeros(len(y))
    for tr,va in LeaveOneGroupOut().split(x,y,groups):
        pred[va]=fit(x[tr],y[tr],groups[tr]).predict_proba(x[va])[:,1]
    # A more severe distribution shift: hold out entire depth bands, excluding
    # training blocks whose Z interval is within 256 voxels of any test block.
    z=np.asarray([k[0] for k in keys])[s[:,0]]
    band=np.digitize(z,[80,100,120])
    shifted=np.full(len(y),np.nan)
    for i in np.unique(band):
        va=band==i
        tr=(np.abs(z[:,None]-np.unique(z[va])).min(1)>2)&(~va)
        assert set(groups[va]).isdisjoint(groups[tr])
        shifted[va]=fit(x[tr],y[tr],groups[tr]).predict_proba(x[va])[:,1]
    assert np.isfinite(shifted).all()
    model=fit(x,y,groups)
    np.savez(out/'weights.npz',coef=model.coef_[0],bias=model.intercept_[0])
    with (out/'blocks.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['block','fold','z_start','y_start','x_start','n','ink','raw_auc','oof_auc','url','sha256'])
        for i,k in enumerate(keys):
            m=s[:,0]==i
            scores=[roc_auc_score(y[m],p[m]) if len(np.unique(y[m]))==2 else '' for p in [x[:,0],pred]]
            writer.writerow([i,labels[i],*(v*128 for v in k),m.sum(),y[m].sum(),*scores,BASE+'/'.join(map(str,k)),hashlib.sha256(file(k).read_bytes()).hexdigest()])
    with (out/'predictions.csv').open('w') as f:
        writer=csv.writer(f); writer.writerow(['block','local_z','local_y','local_x','target','intensity_z','held_out_score','z_band','z_band_score'])
        writer.writerows([*rec,raw,p,b,zz] for rec,raw,p,b,zz in zip(samples,x[:,0],pred,band,shifted))
    print('samples, positive, groups:',len(y),sum(y),len(set(groups)))
    for kind,prob in [('z-intensity',x[:,0]),('OOF multiscale',pred),('Z bands',shifted)]:
        print(kind,'pooled AUC, AP:',round(roc_auc_score(y,prob),5),round(average_precision_score(y,prob),5))
        each=[roc_auc_score(y[s[:,0]==i],prob[s[:,0]==i]) for i in range(len(keys)) if len(set(y[s[:,0]==i]))==2]
        print('mean within-block AUC, n:',round(np.mean(each),5),len(each))
    test=np.fromfile(file(keys[0]),'u1').reshape((128,)*3)
    with np.load(out/'weights.npz') as z:
        yy=predict(test,z)
        idx=tuple(s[s[:,0]==0,1:4].T)
        delta=np.abs(yy[idx]-model.predict_proba(matrices[0])[:,1]).max()
        print('dense vs sparse max error',delta)
        assert delta<1e-4
if __name__=='__main__':run()
