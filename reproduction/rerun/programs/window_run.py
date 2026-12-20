"""Matched two-question windows, original triples and fixed external selector prompts."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse,json,os,time
import torch,transformers
from vtc import data
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from mp_index import DB,iterate
from mp_design import PROMPT
from mp_run import resize
from probe import save_json,fingerprint
from native_pairs2 import read
from window_design import READERS,BLOCKS,ROUTE,project,digest,schedule,ancestry,size
from window_selector import choose,verify_double,reversed_pages
from window_reader import read_display,linked,legacy


FILES=('balanced_design','balanced_pack','ordinary_proof3','window_design','window_proof',
       'window_selector','window_reader','window_run')


def links(deps,mode,index):
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    hashes={}
    sources={}
    for key in deps:
        cfg=Path(key)/'spec.json'
        parent=read(cfg)
        assert parent['versions']==versions and parent['index']==fingerprint(index)
        hashes[key]=fingerprint(cfg)
        for name,v in parent['sources'].items():
            assert name==Path(name).name and sources.setdefault(name,v)==v
    for f in FILES:
        name=f+'.py'
        if name not in sources:sources[name]=fingerprint(name)
    for name,v in sources.items():
        root=Path(data.__file__).parent if name in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(root/name)==v
    checkpoints=dict(data.REVISIONS)
    if mode=='smol2':
        from smol_inputs import REPO,REV
        checkpoints[REPO]=REV
        assert read(Path('mppsms/spec.json'))['manifest']==fingerprint('SmolVLM2.json')
    return dict(versions=versions,sources=sources,parents=hashes,revisions=checkpoints,origin=hashes[deps[0]])


def material(groups,probes):
    chosen=[r for part in groups for g in part['galleries'] for r in g['items']]+probes
    needed={k for part in groups for g in part['galleries'] for k in g['pages']}
    by_file=defaultdict(dict)
    for r in chosen:
        assert by_file[r['file']].setdefault(r['index'],r)==r
    images={};body={}
    for raw,text,blobs in iterate(by_file):
        r=project(raw)
        assert r==by_file[r['file']][r['index']]
        assert text.strip() and r['qsha']==sha256(text.encode()).hexdigest()
        assert r['qid'] not in body
        body[r['qid']]=text
        for k,v in zip(r['pages'],blobs,strict=True):
            if k in needed:
                assert sha256(v).hexdigest()==k and images.setdefault(k,v)==v
    assert needed==set(images) and set(body)=={q['qid'] for q in chosen}
    return images,body


def donors_check(rows):
    if not rows:return
    assert len(rows)==32
    for j,r in enumerate(rows):
        q=read(Path('mpdev3')/f'{j:04d}.json')
        assert q['qid']==r['qid'] and q['doc']==r['doc'] and q['n']==r['n']


def reader(mode,cache):
    if mode=='smol2':
        from smol_engine import Smol
        e=Smol()
        e.image_id=e.net.config.image_token_id
    else:e=Engine(root_for(cache,MODELS[mode]))
    assert e.net.config.text_config._attn_implementation=='sdpa' and len(e.eos)>0
    return e


def job(part,idx,spec,blobs,texts,probes,e,trace):
    smoke=spec['smoke'];select=spec['select'];panel=spec['treatment']
    previous={}
    def prior(key):
        name=Path(key)/f'{idx:04d}.json'
        previous[key]=fingerprint(name)
        x=read(name)
        assert x['key']==part['key']
        return x
    if panel=='double':
        primary='mpp'+spec['source'][2:]
        old=prior(primary)
        old_probe=prior(spec['source'])
        assert old_probe['parent']==previous[primary]
    if not select:
        route=prior(spec['source'])
        assert len(route['galleries'])==len(part['galleries'])
        if panel=='window' and smoke:old=prior('mppsm'+spec['model'][0])
    rows=[]
    for j,g in enumerate(part['galleries']):
        trace.update(gallery=j,stage='prepare')
        images=[resize(blobs[t]) for t in g['pages']]
        queries=[texts[t['qid']] for t in g['items']]
        if select:
            out=choose(e,images,queries,probes,panel,smoke,trace)
            if panel=='double':
                trace['stage']='legacy'
                assert old['galleries'][j]['pages']==g['pages']
                assert verify_double(out,old_probe['galleries'][j],old['galleries'][j])
        else:
            smol=spec['model']=='smol2'
            out=read_display(e,images,queries,panel,smol,smoke,trace)
            trace['stage']='link'
            assert linked(out,route['galleries'][j],spec['model'])
            if panel=='window' and smoke and not j:
                trace['stage']='legacy'
                assert old['galleries'][0]['pages']==g['pages']
                assert legacy(out,old['galleries'][0],smol)
        rows.append(out)
    if panel=='window' and select:
        trace['stage']='permutation'
        assert reversed_pages(*rows)
    return dict(key=part['key'],order=digest(part),parents=previous,galleries=rows)


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--source',required=True)
    parser.add_argument('--model',choices=tuple(READERS.values()),required=True)
    parser.add_argument('--split',choices=('dev','eval'),required=True)
    parser.add_argument('--treatment',choices=tuple(BLOCKS),required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--offset',type=int,default=0)
    a=parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    panel=a.treatment
    mode=a.model
    smoke=a.smoke
    assert a.split==('dev' if smoke else 'eval') and a.limit==int(smoke) and a.offset==0
    select=not a.source.startswith(ROUTE[panel])
    name,deps=ancestry(panel,smoke,mode[0],select)
    assert a.source==deps[0] and a.out.name==name
    index=Path('mp_data/index.json')
    info=read(index)
    assert info['dataset']==DB and all(fingerprint(k)==v for k,v in info['sources'].items())
    groups,probes,hit=schedule(info['rows'],panel,smoke)
    del info
    donors_check(probes)
    parent=links(deps,mode,index)
    totals=size(panel,smoke,groups,select)
    if not select:
        prior=read(Path(a.source)/'spec.json')
        assert prior['order']==digest(groups) and prior['donors']==digest(probes)
        assert prior['select'] and prior['treatment']==panel and prior['model']=='3b'
        assert prior['smoke']==smoke and prior['selector']==PROMPT
    e=reader(mode,a.cache)
    spec=dict(model=mode,source=a.source,dataset='mp',treatment=panel,split=a.split,smoke=smoke,
              offset=a.offset,limit=a.limit,select=select,index=fingerprint(index),order=digest(groups),
              donors=digest(probes),collision=hit,selector=PROMPT,cap=32,eos=sorted(e.eos),
              backend='default_sdpa',**parent,**totals)
    a.out.mkdir(exist_ok=True)
    path=a.out/'spec.json'
    if path.exists():assert read(path)==spec
    else:save_json(path,spec)
    print('config',fingerprint(path),json.dumps(totals),flush=True)
    todo=[]
    for i,g in enumerate(groups):
        f=a.out/f'{i:04d}.json'
        if f.exists():
            record=read(f)
            assert record['key']==g['key'] and record['order']==digest(g)
            for k,v in record['parents'].items():
                assert k in deps and v==fingerprint(Path(k)/f.name)
        else:todo.append((i,g,f))
    torch.cuda.reset_peak_memory_stats(e.device)
    if todo:
        blobs,texts=material([p for i,p,f in todo],probes if select else [])
        donors=[texts[v['qid']] for v in probes] if select else []
        start=time.perf_counter()
        for done,(i,part,dest) in enumerate(todo,1):
            tic=time.perf_counter()
            trace=dict(block=i)
            try:row=job(part,i,spec,blobs,texts,donors,e,trace)
            except Exception as err:
                trace['exception']=type(err).__name__
                save_json(a.out.parent/f'{a.out.name}-{i:04d}-{time.time_ns()}-failure.json',trace)
                raise
            save_json(dest,dict(**row,seconds=time.perf_counter()-tic))
            elapsed=time.perf_counter()-start
            print(json.dumps(dict(block=i+1,total=len(groups),seconds=round(elapsed,2),
                   remaining=round(elapsed*(len(todo)-done)/done),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
