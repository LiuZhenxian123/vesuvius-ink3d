"""No network or real source scans needed."""
import sys,subprocess,tempfile
from pathlib import Path
import numpy as np
import zarr
from volume import tiled,predict
ROOT=Path(__file__).parent.resolve()
rng=np.random.default_rng(23)
a=rng.integers(0,256,(149,35,51),dtype='u1')
with np.load(ROOT/'results/weights.npz') as w:
    full=np.full(a.shape,np.nan,dtype='f4')
    tiled(a,full,w,9.362)
    assert np.isfinite(full).all() and 0<=full.min()<=full.max()<=1
    roi=np.empty_like(full[52:139])
    tiled(a,roi,w,9.362,52,139)
    np.testing.assert_array_equal(roi,full[52:139])
    tiled(a[:128],full[:128].copy(),w,9.362)
    cube=a[:128].copy()
    pred=np.empty_like(cube,dtype='f4')
    tiled(cube,pred,w,9.362)
    np.testing.assert_array_equal(pred,predict(cube,w))
    for um in (0,20):
        try: tiled(a,full,w,um)
        except ValueError: pass
        else: raise AssertionError('invalid pitch')
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    np.save(d/'a.npy',a)
    zarr.save(str(d/'a.zarr'),a)
    for s,t in [('a.npy','b.zarr'),('a.zarr','b.npy')]:
        subprocess.run([sys.executable,str(ROOT/'volume.py'),str(d/s),str(d/t),
                        '--um','9.362','--start','52','--stop','139'],check=True)
        out=np.load(d/t) if t.endswith('.npy') else zarr.load(str(d/t))
        np.testing.assert_array_equal(roi,out)
print('Dense, tiled, sliced, physical limits and NPY/Zarr checks passed.')
