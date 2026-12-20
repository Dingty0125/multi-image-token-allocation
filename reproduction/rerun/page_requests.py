"""Make a private pixel request and verify the resulting page-only measurements."""
import argparse,json,os,re
from pathlib import Path
from . import page_pixels as px
from .score import read,digest,selection,check_modules
from .inputs import SOURCES

INPUT='page_requests.json'
OUTPUT='page_pixels.json'


def inventory(work):
    check_modules()
    index=work/'mp_data/index.json'
    data=read(index)
    assert digest(index)==read(work/'mppeval3/spec.json')['index']
    db=data['dataset']
    assert db==dict(repo=px.REPO,revision=px.REV,split='val',files=SOURCES['mp']['files'])
    return selection(data['rows'],False,0,0),db['files']


def request(work):
    parts,assets=inventory(work)
    pairs=[]
    assert len(parts)==173
    for p in parts:
        for g in p['galleries']:
            assert all(t['pages']==g['pages'] for t in g['items'])
            file,idx=min((t['file'],t['index']) for t in g['items'])
            pairs.append([file,idx,g['pages']])
    d=dict(version=1,assets=assets,pairs=pairs)
    px.verify_request(d)
    return d


def create(work):
    x=request(work)
    dest=work/INPUT
    if not dest.exists():
        with dest.open('x') as f:f.write(json.dumps(x,sort_keys=True,allow_nan=False)+'\n')
    assert read(dest)==x
    print('Ordered pairs',len(x['pairs']),digest(dest))


def validate(work):
    target=request(work)
    assert read(work/INPUT)==target
    z=read(work/OUTPUT)
    assert set(z)=={'version','source','request','verified','size','versions','columns','unique_pages','pairs'}
    assert z['request']==digest(work/INPUT) and z['version']==1
    assert z['source']==digest(Path(px.__file__))
    assert z['columns']==px.COLUMNS and z['size']==list(px.SIZE)
    assert z['verified']=={k:v['sha256'] for k,v in target['assets'].items()}
    assert set(z['versions'])=={'Pillow','numpy','pyarrow'}
    w,h=px.SIZE
    seen={}
    for (_,_,pages),pair in zip(target['pairs'],z['pairs'],strict=True):
        for k,child in zip(pages,pair,strict=True):
            assert set(child)=={'input','rgb','gray','axes'} and k==child['input']
            assert seen.setdefault(k,child)==child
            for s in ('rgb','gray'):assert re.fullmatch(px.SHA,child[s])
            a,b=child['axes']
            assert type(a)==type(b)==int and 0<=a<=255*h*(w-1) and 0<=b<=255*w*(h-1)
    assert len(seen)==z['unique_pages']
    return z


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('create','verify'))
    p.add_argument('--work',type=Path,default=Path('work'))
    a=p.parse_args()
    if a.action=='create':create(a.work)
    else:
        z=validate(a.work)
        print('Checked',z['unique_pages'],'pages',z['versions'],digest(a.work/OUTPUT))
