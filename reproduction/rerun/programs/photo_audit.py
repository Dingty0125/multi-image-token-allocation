"""Audit val JPEGs without writing extracted images."""
from pathlib import Path
from collections import Counter
import hashlib,io,zipfile,json,os
from PIL import Image
from coco_public import DB,ROOT,valid
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    os.umask(0o077)
    z='val2017.zip'
    assert valid(ROOT/z,DB['files'][z])
    source=Path('photo_data/index.json').read_bytes()
    info=json.loads(source)['photos']
    rows={}
    with zipfile.ZipFile(ROOT/z) as f:
        names=[a.filename for a in f.infolist() if not a.is_dir()]
        assert len(names)==len(set(names))==len(info)==5000
        assert set(names)=={'val2017/'+v['file'] for v in info.values()}
        for i,v in info.items():
            raw=f.read('val2017/'+v['file'])
            with Image.open(io.BytesIO(raw)) as img:
                assert img.format=='JPEG' and img.size==(v['w'],v['h'])
                exif=img.getexif().get(274,1)
                img.load()
                rgb=sha(img.convert('RGB').tobytes())
                rows[i]=dict(w=img.width,h=img.height,bytes=len(raw),exif=exif,sha=sha(raw),rgb=rgb)
    print('EXIF',Counter(v['exif'] for v in rows.values()),flush=True)
    print('unique',*(len({v[k] for v in rows.values()}) for k in ('sha','rgb')),flush=True)
    obj=dict(index=sha(source),audit=sha(Path(__file__).read_bytes()),archive=DB['files'][z],photos=rows)
    out=Path('photo_audit')
    out.mkdir(exist_ok=True)
    with (out/'index.json').open('x') as f:json.dump(obj,f,sort_keys=True,allow_nan=False)
    print('PASS',sha((out/'index.json').read_bytes()),flush=True)
if __name__=='__main__':main()
