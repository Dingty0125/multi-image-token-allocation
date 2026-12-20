"""Offline single-GPU experiment on native two-page galleries. Every setting precedes grading."""
from pathlib import Path
from collections import defaultdict
import time,torch,transformers,json,os,argparse
from vtc import data,engine,diversity
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from native_pairs_design import selection,subset,RULES,COUNTS
from native_pairs_pack import gallery
from mp_index import iterate,DB
from mp_design import PROMPT
from probe import fingerprint,save_json

def read(f):return json.loads(f.read_bytes())

def load_docs(blocks):
    chosen=subset(blocks)
    index=defaultdict(dict)
    for r in chosen:index[r['file']][r['index']]=r
    blobs={};bodies={}
    for r,q,raw in iterate(index):
        assert r==index[r['file']][r['index']]
        assert r['qid'] not in bodies and q.strip()
        bodies[r['qid']]=q
        for k,img in zip(r['pages'][:2],raw[:2],strict=True):
            assert blobs.setdefault(k,img)==img
    assert len(chosen)==len(bodies)
    return blobs,bodies

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b','smol2'),required=True)
    p.add_argument('--split',choices=('dev','eval'),required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077);torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.smoke==(a.split=='dev')
    f=Path('mp_data/index.json')
    obj=read(f);assert obj['dataset']==DB
    assert all(fingerprint(k)==v for k,v in obj['sources'].items())
    blocks=selection(obj['rows'],a.smoke,a.offset,a.limit)
    assert blocks
    smol=a.model=='smol2'
    names=('native_pairs2','coverage_design','native_pairs_pack','native_pairs_design','retained_bank','coverage_reader',
        'mp_vision','mp_run','mp_index','mp_public','mp_design','query_page','one_gallery',
        'cord_pack','bundle_pack','spatial_priority','mass_design','natural_design','probe','cord_design',
        'bundle_design','design')
    revisions=dict(data.REVISIONS);extra={}
    if smol:
        from smol_engine import Smol
        from smol_inputs import REPO,REV
        revisions[REPO]=REV
        extra.update(manifest=fingerprint('SmolVLM2.json'),longest_edge=768)
        names+=('smol_engine','smol_inputs','alt_smol')
    sources=[Path(n+'.py') for n in names]+[Path(m.__file__) for m in (data,engine,diversity)]
    cfg=dict(mirror=fingerprint(Path(os.environ['ARIS_WORK'])/'ops/mirror.py'),dataset='mp-pairs',split=a.split,model=a.model,smoke=a.smoke,offset=a.offset,
        limit=a.limit,blocks=len(blocks),galleries=sum(len(b['galleries']) for b in blocks),
        questions=len(subset(blocks)),rules=RULES,counts=COUNTS,index=fingerprint(f),backend='math',
        max_answer=32,selector=PROMPT,primary='3b',revisions=revisions,sources={v.name:fingerprint(v) for v in sources},
        versions=dict(torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name()),**extra)
    a.out.mkdir(exist_ok=True)
    dest=a.out/'spec.json'
    if dest.exists():assert read(dest)==json.loads(json.dumps(cfg))
    else:save_json(dest,cfg)
    print(json.dumps(cfg),flush=True)
    jobs=[]
    for i,group in enumerate(blocks):
        path=a.out/f'{i:04d}.json'
        if path.exists():assert read(path)['key']==group['key']
        else:jobs.append((path,group))
    start=time.perf_counter()
    blobs,bodies=load_docs([g for _,g in jobs])
    print('read',len(blobs),len(bodies),round(time.perf_counter()-start,2),flush=True)
    eng=Smol() if smol else Engine(root_for(a.cache,MODELS[a.model]))
    if smol:eng.image_id=eng.net.config.image_token_id
    go=time.perf_counter();n=0;total=len(bodies)
    for i,(path,group) in enumerate(jobs):
        t=time.perf_counter()
        def fail(x):
            dst=path.with_name('mismatch_'+path.name)
            if not dst.exists():save_json(dst,dict(key=group['key'],detail=x))
        galleries=[]
        for g in group['galleries']:
            imgs=[blobs[pid] for pid in g['pages']]
            queries=[(r['qid'],bodies[r['qid']]) for r in g['items']]
            if a.smoke:
                assert len(queries)==1
                test=('synthetic','What is the title of the second page?')
                item=gallery(eng,imgs,queries+[test],smol,True,fail)
                reused=item['questions'].pop()
                assert reused['user_sha']!=item['questions'][0]['user_sha']
                clean=gallery(eng,imgs,[test],smol,True,fail)
                fresh=clean['questions'][0]
                assert clean['plan']==item['plan'] and clean['kv']==item['kv']
                assert fresh['pack']==reused['pack'] and fresh['question_sha']==reused['question_sha']
                if reused['main']!=fresh['main']:
                    fail(dict(stage='fresh',saved=reused['main'],new=fresh['main']))
                    raise ValueError('new question and fresh rendering disagree')
                item['dev_check']=dict(qsha=fresh['question_sha'],words=fresh['words'],identical=True,
                        reused=reused['main'],fresh=fresh['main'],checks=[reused['check'],fresh['check']])
            else:item=gallery(eng,imgs,queries,smol,False,fail)
            galleries.append(dict(pages=g['pages'],**item));n+=len(queries)
        save_json(path,dict(key=group['key'],galleries=galleries,seconds=time.perf_counter()-t))
        elapsed=time.perf_counter()-go
        print(json.dumps(dict(block=i+1,total_blocks=len(jobs),questions=n,total=total,seconds=round(elapsed,2),
            remaining=round(elapsed/n*(total-n)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    assert n==total
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

