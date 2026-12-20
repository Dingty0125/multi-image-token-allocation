"""CPU inventory for PDF content identities and nominal label mapping."""
import argparse,json,os,time
from collections import defaultdict
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import PIL,pymupdf
from document_source import checked_inputs,public
from document_pdf import inspect


def save(path,payload):
    body=(json.dumps(payload,sort_keys=True,separators=(',',':'))+'\n').encode()
    if path.exists():assert path.read_bytes()==body
    else:
        with path.open('xb') as f:f.write(body)
    print('COMPLETE',path,len(body),sha256(body).hexdigest())


def run(root,out,workers):
    source=public.roster(root);ids=checked_inputs(root)
    start=time.monotonic()
    with mp.get_context('spawn').Pool(processes=workers,maxtasksperchild=10) as pool:
        res=[]
        for item in pool.imap(inspect,[(root,i) for i in ids]):
            res.append(item)
            print('file',item['index'],len(res),len(ids),len(item['pages']),round(time.monotonic()-start,2),flush=True)
    assert len(res)==124
    active=[g for g in res if len(source[g['index']]['questions'])>=2]
    assert len(active)==121
    full=defaultdict(list);known=defaultdict(set);objects=defaultdict(list)
    for g in res:
        i=g['index']
        pages=tuple(z[0] for z in g['pages'])
        full[pages].append(i)
        objects[g['sha']].append(i)
        for y,b in g['pages']:known[y,b].add(i)
    print('duplicate documents',[t for t in objects.values() if len(t)>1],flush=True)
    print('duplicate pixels',[t for t in full.values() if len(t)>1],flush=True)
    cross=[(k[1],sorted(s)) for k,s in known.items() if len(set(tuple(p) for p,v in full.items() if s.intersection(v)))>1]
    print('other shared pages',len(cross),cross[:3],flush=True)
    print('pages',sum(len(t['pages']) for t in active),'pairs',sum(len(t['pages'])*len(source[t['index']]['questions']) for t in active),
          'max',max(len(t['pages']) for t in active),flush=True)
    for adjust in (1,0):
        bad=[(g['index'],r['labels'][0]) for g in active for r in source[g['index']]['questions']
             if not (0<=r['labels'][0]-adjust<len(g['pages']))]
        print('offset',adjust,'invalid nominal',len(bad),len(set(i for i,y in bad)),flush=True)
    def digest(n):return sha256(Path(n+'.py').read_bytes()).hexdigest()
    payload=dict(files=res,versions={'pymupdf':pymupdf.__version__,'pillow':PIL.__version__},
                 code={n:digest(n) for n in ('document_assets','document_source','document_pdf','document_inventory')})
    save(out,payload)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2,choices=(1,2,3,4))
    args=p.parse_args()
    run(args.root,args.out,args.workers)
