"""Dense CPU inference on independent physical cubes. Input axis order is Z,Y,X."""
from pathlib import Path
import argparse,itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

def features(volume):
    # Use only the current crop. Local contrast and morphological statistics are isotropic.
    a=np.asarray(volume,dtype=np.float32)
    center=float(a.mean())
    scale=max(float(a.std()),1e-6)
    a=(a-center)/scale
    yield a
    for sigma,rad in ((.8,2),(1.6,4),(3.2,8)):
        smooth=ndi.gaussian_filter(a,sigma,radius=rad)
        var=ndi.gaussian_filter(a*a,sigma,radius=rad)-smooth*smooth
        std=np.sqrt(np.maximum(var,0)+.01)
        yield smooth
        yield std
        yield (a-smooth)/std
        grad=np.gradient(smooth)
        yield np.sqrt(sum(g*g for g in grad))
        yield ndi.laplace(smooth)*sigma*sigma
        del grad
    for w in (3,7):
        yield ndi.maximum_filter(a,size=w)-a
        yield a-ndi.minimum_filter(a,size=w)

def predict(cube,params):
    coef=params['coef']
    y=np.full(cube.shape,float(params['bias']),dtype=np.float32)
    for i,x in enumerate(features(cube)):
        y+=x*np.float32(coef[i])
    assert i+1==len(coef)
    return expit(y,out=y)

def tiled(a,dst,params,um,z0=0,z1=None,side=128):
    if z1 is None: z1=a.shape[0]
    if not (0<um and 0<=z0<z1<=a.shape[0] and side*um<=2500 and side>=32):
        raise ValueError('Bad z-range or crop width')
    # Fixed halo and overlapping input, central valid predictions own each output voxel once.
    step=side-20
    shape=a.shape
    if min(shape)<2:raise ValueError('Expected at least two samples per axis')
    if tuple(dst.shape)!=(z1-z0,*shape[1:]):
        raise ValueError('Output shape does not match requested range')
    def segments(n,lo,hi):
        # Partition each full axis once, then intersect with the requested interval.
        # Merge neighboring cores if clamping to a boundary gives the same input.
        parts=[]
        for i in range((lo//step)*step,hi,step):
            origin=max(0,min(i-10,n-side))
            left=max(lo,i)
            right=min(hi,i+step)
            if parts and parts[-1][2]==origin:
                parts[-1]=(parts[-1][0],right,origin)
            else:
                parts.append((left,right,origin))
        return parts
    axes=[segments(n,lo,hi) for n,lo,hi in zip(shape,(z0,0,0),(z1,*shape[1:]))]
    for pieces in itertools.product(*axes):
        at,end,start=zip(*pieces)
        inp=tuple(slice(s,min(s+side,n)) for s,n in zip(start,shape))
        patch=np.asarray(a[inp])
        if not np.isfinite(patch).all(): raise ValueError('Nonfinite CT')
        pred=predict(patch,params) if np.ptp(patch)>0 else np.zeros_like(patch,dtype=np.float32)
        roi=tuple(slice(v-s,e-s) for v,e,s in zip(at,end,start))
        target=tuple(slice(v-s,e-s) for v,e,s in zip(at,end,(z0,0,0)))
        dst[target]=pred[roi]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('target',type=Path)
    p.add_argument('--um',required=True,type=float)
    p.add_argument('--weights',type=Path,default=Path(__file__).parent/'results/weights.npz')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int)
    c=p.parse_args()
    if c.target.exists():raise FileExistsError(c.target)
    if c.source.suffix=='.npy': a=np.load(c.source,mmap_mode='r',allow_pickle=False)
    else:
        import zarr
        a=zarr.open_array(str(c.source),mode='r')
    if len(a.shape)!=3:raise ValueError('Use an array path, e.g. vol.zarr/0')
    z1=a.shape[0] if c.stop is None else c.stop
    assert 0<=c.start<z1<=a.shape[0] and 0<c.um<=2500/128
    shape=(z1-c.start,*a.shape[1:])
    if c.target.suffix=='.npy':
        dst=np.lib.format.open_memmap(c.target,mode='w+',dtype='f4',shape=shape)
    else:
        import zarr
        dst=zarr.open_array(str(c.target),mode='w-',dtype='f4',shape=shape,chunks=(108,)*3)
        dst.attrs.update({'axes':'zyx','source_z_start':c.start,'voxel_um':c.um})
    with np.load(c.weights,allow_pickle=False) as weights:
        tiled(a,dst,weights,c.um,c.start,z1)
