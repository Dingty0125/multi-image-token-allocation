"""Extract unsigned neighbor variation from *only* the two cached image columns.

The manifest is a private list of row locations and ordered image digests.
No model, OCR, question column, answer or preferred page is read here.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse, io, json, os, re

SIZE=(672,896)
REPO='jasberr/MP-DocVQA'
REV='3e070b8632f856d5d4f6b34f329b1be947bdaeb3'
COLUMNS=['image_1','image_2']
SHA=r'[0-9a-f]{64}'
NAMES=[f'data/val-{i:05d}-of-00029.parquet' for i in range(29)]


def file_digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify_request(d):
    assert set(d)=={'version','assets','pairs'} and d['version']==1
    files=d['assets']
    assert sorted(files)==NAMES
    assert sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==\
        '41b1032dbe3629a27bc213c94292d77251aad562a2283d7e094e65f55f56234a'
    for meta in files.values():
        assert set(meta)=={'size','sha256'} and type(meta['size']) is int and meta['size']>0
        assert re.fullmatch(SHA,meta['sha256'])
    seen=set()
    need=defaultdict(dict)
    assert len(d['pairs'])==184
    for i,(name,index,pages) in enumerate(d['pairs']):
        assert name in files and type(index) is int and index>=0 and index not in need[name]
        assert len(pages)==2 and all(re.fullmatch(SHA,k) for k in pages)
        assert tuple(pages) not in seen
        seen.add(tuple(pages))
        need[name][index]=(i,pages)
    return need


def variation(gray):
    """Totals along columns and rows, in integer gray-scale units."""
    import numpy as np
    from PIL import ImageChops
    assert gray.mode=='L' and min(gray.size)>1
    z=np.asarray(gray,dtype=np.int16)
    a=[int(np.sum(np.abs(np.diff(z,axis=j)),dtype=np.int64)) for j in (1,0)]
    w,h=gray.size
    b=[]
    for x,y in ((1,0),(0,1)):
        left,right=gray.crop((0,0,w-x,h-y)),gray.crop((x,y,w,h))
        hist=ImageChops.difference(left,right).histogram()
        assert len(hist)==256 and sum(hist)==(w-x)*(h-y)
        b.append(sum(k*n for k,n in enumerate(hist)))
    assert a==b
    return a


def measure(raw):
    from PIL import Image,ImageOps
    with Image.open(io.BytesIO(raw)) as im:
        x=ImageOps.exif_transpose(im).convert('RGB')
        canvas=ImageOps.pad(x,SIZE,method=Image.Resampling.BICUBIC,color='white',centering=(.5,.5))
    assert canvas.size==SIZE and canvas.mode=='RGB'
    gray=canvas.convert('L')
    return dict(input=sha256(raw).hexdigest(),rgb=sha256(canvas.tobytes()).hexdigest(),
                gray=sha256(gray.tobytes()).hexdigest(),axes=variation(gray))


def fetch(path,targets):
    import pyarrow.parquet as pq
    t=pq.ParquetFile(path)
    first=0
    for batch in t.iter_batches(batch_size=4,columns=COLUMNS,use_threads=False):
        assert batch.schema.names==COLUMNS
        for j in range(len(batch)):
            if first+j in targets:
                raw=[batch.column(k)[j].as_py()['bytes'] for k in (0,1)]
                assert all(isinstance(v,bytes) and v for v in raw)
                yield first+j,raw
        first+=len(batch)
    assert first==t.metadata.num_rows


def run(work,path):
    import PIL,numpy,pyarrow
    request=json.loads(path.read_bytes())
    need=verify_request(request)
    root=work/'assets'/REPO/REV
    verified={}
    for file,meta in sorted(request['assets'].items()):
        f=root/file
        assert f.stat().st_size==meta['size'] and file_digest(f)==meta['sha256']
        verified[file]=meta['sha256']
    result=[None]*len(request['pairs'])
    unique={}
    for file,targets in sorted(need.items()):
        for off,blobs in fetch(root/file,targets):
            i,hashes=targets[off]
            pair=[measure(s) for s in blobs]
            assert [v['input'] for v in pair]==hashes and result[i] is None
            for v in pair:assert unique.setdefault(v['input'],v)==v
            result[i]=pair
    assert all(row is not None for row in result)
    return dict(version=1,source=file_digest(Path(__file__)),request=file_digest(path),verified=verified,
                size=SIZE,versions={'Pillow':PIL.__version__,'numpy':numpy.__version__,'pyarrow':pyarrow.__version__},
                columns=COLUMNS,unique_pages=len(unique),pairs=result)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    a=p.parse_args()
    out=a.work/'page_pixels.json'
    r=run(a.work,a.work/'page_requests.json')
    payload=(json.dumps(r,sort_keys=True,allow_nan=False)+'\n').encode()
    if not out.exists():
        with out.open('xb') as f:f.write(payload)
    assert out.read_bytes()==payload
    print('Verified',len(r['verified']),'shards',len(r['pairs']),'pairs',r['unique_pages'],'distinct pages')
    print(r['versions'],file_digest(out))
