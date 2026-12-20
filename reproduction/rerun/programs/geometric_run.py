"""Two frozen readers with fixed spatial ranks and the original 3B preview."""
from pathlib import Path
import argparse,json,os,time
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from polar3 import inputs
from polar_design3 import inventory
from geometric_design import masks,CAP
from geometric_pack import block


def read(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['phdev3','pcdev3','pheval3','pceval3','rktrain3'],required=True)
    p.add_argument('--model',choices=['3b','smol2'],required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke) and ('dev' in a.source)==a.smoke
    prior=Path(a.source)
    path=prior/'spec.json'
    parent=read(path)
    assert not parent['smoke'] and parent['model']=='3b' and parent['revisions']==data.REVISIONS
    assert parent['offset']==parent['limit']==0
    split=parent['split'];smol=a.model=='smol2'
    dataset='photo' if a.source.startswith('ph') else 'cord'
    pairs,stats,index=inventory('.',dataset,split)
    assert stats==parent['stats'] and index==parent['index'] and len(pairs)==parent['blocks']
    if a.smoke:pairs=pairs[:1]
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda)
    assert versions.items()<=parent['versions'].items()
    sources=dict(parent['sources'])
    for f,v in list(sources.items()):
        assert f==Path(f).name
        where=Path(data.__file__).parent if f in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(where/f)==v
    additional={}
    names=['geometric_run','geometric_design','geometric_pack','spatial_priority','fraction_design',
           'neighbor_reader','retained_bank','ordinary_proof3','coverage_reader','coverage_design','natural_design',
           'mass_design','one_gallery','chart_vision','bundle_pack','cord_pack','polar3','polar_design3','probe']
    if smol:
        from smol_engine import Smol
        from smol_inputs import REPO,REV
        names.extend(['smol_inputs','smol_engine','alt_smol'])
        additional=dict(repo=REPO,revision=REV,manifest=fingerprint('SmolVLM2.json'),longest_edge=768)
    for name in names:
        file=name+'.py'
        h=fingerprint(file)
        assert sources.setdefault(file,h)==h
    e=Smol() if smol else Engine(root_for(a.cache,MODELS[a.model]))
    if smol:e.image_id=e.net.config.image_token_id
    design=masks(dataset,smol)
    spec=dict(model=a.model,split=split,limit=a.limit,offset=0,source=a.source,origin=fingerprint(path),
              selector='3b',dataset=dataset,smoke=a.smoke,settings=design,cap=CAP,eos=sorted(e.eos),
              blocks=len(pairs),questions=8*len(pairs),index=index,stats=stats,backend='math',
              versions=versions,sources=sources,**additional)
    a.out.mkdir(exist_ok=True)
    file=a.out/'spec.json'
    if file.exists():assert read(file)==spec
    else:save_json(file,spec)
    print('config',fingerprint(file),'questions',spec['questions'],flush=True)
    gallery=inputs(pairs,dataset)
    tic=time.perf_counter();done=0
    for i,(uid,items) in enumerate(pairs):
        f=a.out/f'{i:04d}.json'
        src=prior/f.name;sig=fingerprint(src)
        if f.exists():
            z=read(f)
            assert uid==z['key'] and z['parent']==sig
            continue
        start=time.perf_counter()
        old=read(src)
        assert old['key']==uid and old['uids']==[x['uid'] for x in items]
        images=[gallery[x['uid']] for x in items]
        words=[{k:x[k] for k in (('query','q') if dataset=='photo' else ('query',))} for x in items]
        record={name:old[name] for name in ('weights','value')}
        record['orders']=[dict(flip=feed['flip'],prompts=[dict(user=v['user'],pack=v['pack'])
                          for v in feed['prompts']]) for feed in old['orders']]
        views=block(e,dataset,images,words,record,design,smol,a.smoke)
        save_json(f,dict(key=uid,parent=sig,views=views,seconds=time.perf_counter()-start))
        dt=time.perf_counter()-tic
        done+=1
        print(json.dumps(dict(block=i+1,total=len(pairs),seconds=round(dt,2),
                   remaining=round(dt/done*(len(pairs)-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
