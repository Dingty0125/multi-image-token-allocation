"""Validated, public source for physical PDF reads. No network is used while running models."""
from hashlib import sha1,sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,os
import document_assets as public

# The distributed GitHub documents 96 and 98 are byte-identical. The HF pointer
# for 98 has the same SHA-256 as 96 but a length inconsistent with those bytes.
# Public issue 13 and the separate revision flag a corpus defect at 98.
GITHUB='d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384'
COPY='8d875010469e2c0ba6349122597cfd9ed537cb5e'
PHONE='0322b63e1aa0b578b27a9746f2bb0eb86da733d5'
ROOT='https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/'+GITHUB+'/data/documents/'
SOURCES=public.FILES
assert SOURCES[96][3]==SOURCES[98][3] and SOURCES[96][1]!=SOURCES[98][1]
assert SOURCES[72][1:]==SOURCES[76][1:] and SOURCES[120][0]=='mi_phone.pdf'


def blob(b):
    return sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()


def load(root,i):
    raw=public.confirmed(root,SOURCES[96 if i==98 else i])
    if i in (96,98):
        assert sha256(raw).hexdigest()==SOURCES[i][3] and blob(raw)==COPY
    if i==120:assert blob(raw)==PHONE
    return raw


def checked_inputs(root):
    wanted=[k[2] for k in public.needed(root)]
    assert len(wanted)==len(set(wanted))==123
    ids=[i for i,z in enumerate(SOURCES) if z[2] in wanted]
    assert len(ids)==124 and {72,76,96,98,120}<=set(ids)
    return ids


def acquire(root,from_github=False):
    root.mkdir(parents=True,exist_ok=True)
    assert public.obtain(root,public.TABLE)
    files=[x for x in public.needed(root) if x[2] not in (SOURCES[98][2],SOURCES[120][2])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        done=list(pool.map(lambda x:public.obtain(root,x),files))
    assert len(files)==121 and all(done)
    phone=public.take(root,SOURCES[120])
    if not phone.exists() and from_github:
        import requests
        resp=requests.get(ROOT+'mi_phone.pdf',timeout=(20,90))
        resp.raise_for_status()
        raw=resp.content
        assert public.matches(raw,SOURCES[120]) and blob(raw)==PHONE
        with phone.open('xb') as f:f.write(raw)
    if not phone.exists():raise FileNotFoundError('provide the pinned mi_phone.pdf or pass --phone-github')
    seen={}
    for i in checked_inputs(root):
        b=load(root,i)
        seen.setdefault(sha256(b).hexdigest(),[]).append(i)
    assert sorted(g for g in seen.values() if len(g)>1)==[[72,76],[96,98]]
    print('COMPLETE source digests',len(seen))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--phone-github',action='store_true')
    args=parser.parse_args()
    acquire(args.root,args.phone_github)
