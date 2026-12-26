"""Fixed-weight inference smoke test on two evaluation scrolls. No fitting, labels or evaluation scores."""
from pathlib import Path
import numpy as np,hashlib,csv,json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from volume import predict
ROOT=Path(__file__).resolve().parent
sources=['PHerc0125/volumes/20250821151825','PHerc0211/volumes/20250821151803']
def test(src):
    base='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'+src+'-9.362um-1.2m-113keV-masked.zarr/0/'
    meta=json.loads(urlopen(base+'.zarray',timeout=20).read())
    assert meta['chunks']==[128]*3 and meta['dtype']=='|u1' and meta['compressor'] is None
    z,y,x=meta['shape']
    coords=(int(.76*z)//128,int(.55*y)//128,int(.55*x)//128)
    assert coords[0]*128>2*z/3
    url=base+'/'.join(map(str,coords))
    data=ROOT/'data'
    data.mkdir(exist_ok=True)
    dest=data/(src.split('/')[0]+'_check.u8')
    if not dest.exists():dest.write_bytes(urlopen(url,timeout=100).read())
    cube=np.fromfile(dest,dtype='u1').reshape((128,)*3)
    assert np.ptp(cube)>0
    with np.load(ROOT/'results/weights.npz') as params:
        out=predict(cube,params)
    assert out.shape==cube.shape and np.isfinite(out).all() and 0<=out.min()<=out.max()<=1
    return url,hashlib.sha256(cube.tobytes()).hexdigest(),out.size,format(float(out.std()),'.6f')
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool: rows=list(pool.map(test,sources))
    with (ROOT/'results/transfer.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['url','sha256','output_voxels','score_std']);w.writerows(rows)
    print(rows)
