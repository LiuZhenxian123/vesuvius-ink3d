"""Select CT blocks on PHercParis4 outside all 13 competition scrolls.
Source https://huggingface.co/buckets/scrollprize/datasets/tree/ink_paris4_3d_4.8um_gambiarra
"""
from pathlib import Path
import json, time, csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from os import environ
from hashlib import sha256

PREFIX='https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_paris4_3d_4.8um_gambiarra/'
BASE='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/'
root=Path(environ.get('SCRIBBLE_DATA',Path(__file__).resolve().parent))
def load():
    dst=root/'scribble.json'
    if not dst.exists(): dst.write_bytes(urlopen(PREFIX+'paris4_ink_scribbles.vc3d.json',timeout=90).read())
    if sha256(dst.read_bytes()).hexdigest()!='1bf04b8ebf457286c88e627b575a30f8bb35b3a5953874b52f70ffdd185b7be1':
        raise ValueError('Scribble data changed. Check the original revision before training.')
    obj=json.loads(dst.read_text())
    assert obj['vc_open_data_coordinate_space']=='PHercParis4/20260411134726@L0'
    blocks=defaultdict(list)
    for t in obj['collections'].values():
        for key,v in t['points'].items():
            p=[round((x+.5)/4-.5) for x in v['p'][::-1]]
            loc=tuple(x%128 for x in p)
            if min(loc)<10 or max(loc)>=118: continue
            blocks[tuple(x//128 for x in p)].append((*loc,int(t['name']=='ink'),t['name']+'_'+key))
    return blocks
def rank(blocks):
    def score(key):
        n=sum(r[3] for r in blocks[key])
        return (min(n,len(blocks[key])-n),len(blocks[key]),key)
    return sorted((k for k in blocks if score(k)[0]>=4),key=score,reverse=True)
def file(k):
    return root/'data'/('_'.join(map(str,k))+'.u8')
def verify(keys):
    with (Path(__file__).parent/'results/blocks.csv').open() as f:
        expected={r['url']:r['sha256'] for r in csv.DictReader(f)}
    actual={BASE+'/'.join(map(str,k)):sha256(file(k).read_bytes()).hexdigest() for k in keys}
    if expected!=actual:
        raise ValueError('Mismatch against release CT manifest')
def fetch(k):
    path=file(k)
    url=BASE+'/'.join(map(str,k))
    if path.exists() and path.stat().st_size==128**3: return True
    for i in range(3):
        try:
            b=urlopen(url,timeout=45).read()
            assert len(b)==128**3
            path.write_bytes(b)
            print(k,len(b),sha256(b).hexdigest()[:10],flush=True)
            return True
        except Exception as ex:
            print(k,type(ex).__name__,flush=True)
            time.sleep(i+1)
    return False
if __name__=='__main__':
    (root/'data').mkdir(exist_ok=True)
    blocks=load()
    keys=rank(blocks)[:32]
    print('selected',len(keys),'interior points',sum(len(blocks[k]) for k in keys),flush=True)
    with ThreadPoolExecutor(4) as ex: print('downloaded',sum(ex.map(fetch,keys)))
    verify(keys)
