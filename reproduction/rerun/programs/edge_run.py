"""Label-free boundary exchanges on both images. Selection is performed only offline."""
from pathlib import Path
import json,os,torch,time,re,transformers,argparse
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from native_pairs2 import load_docs
from native_pairs_design import selection,subset
from mp_index import DB
from polar3 import inputs
from polar_design3 import inventory
from edge_design import setting
from edge_pack import with_photos,with_documents
def read(p):return json.loads(Path(p).read_bytes())

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--source',required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--screen',type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077);torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke)
    assert re.fullmatch(r'(p[hc](dev|eval)|mpp(sm|eval))[37]',a.source)
    mp=a.source.startswith('mpp');root=Path(a.source)
    orig=read(root/'spec.json');model=orig['model']
    assert model==a.source[-1]+'b' and orig['revisions']==data.REVISIONS
    assert orig['smoke']==(a.smoke and mp) and not orig['offset'] and orig['limit']==int(a.smoke and mp)
    assert orig['split']==('dev' if a.smoke else 'eval')
    for f,h in orig['sources'].items():
        assert re.fullmatch('[a-z0-9_]+[.]py',f)
        directory=Path(data.__file__).parent if f in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(directory/f)==h
    if mp:
        meta=read('mp_data/index.json')
        assert fingerprint('mp_data/index.json')==orig['index'] and meta['dataset']==DB
        assert all(fingerprint(f)==h for f,h in meta['sources'].items())
        cohort=selection(meta['rows'],a.smoke,0,a.limit)
        assert len(cohort)==orig['blocks']
        jobs=[(c['key'],c['galleries']) for c in cohort]
        total=len(subset(cohort));src='mp';n=768
    else:
        src=orig['source'];n=384
        jobs,stats,h=inventory('.',src,orig['split'])
        assert orig['blocks']==len(jobs) and orig['stats']==stats and orig['index']==h
        if a.smoke:jobs=jobs[:1]
        total=8*len(jobs)
    files=('edge_run','edge_pack','edge_design','neighbor_reader','retained_bank','coverage_reader','coverage_design',
           'natural_design','mass_design','polar_design3','polar3','one_gallery','chart_vision','mp_vision',
           'mp_run','mp_design','mp_index','mp_public','native_pairs2','native_pairs_design','native_pairs_pack',
           'spatial_priority','query_page','probe','cord_pack','bundle_pack')
    ver=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert all(orig['versions'][k]==v for k,v in ver.items())
    spec=dict(source=a.source,model=model,dataset=src,split=orig['split'],offset=0,limit=a.limit,
        settings=setting(n),n=n,smoke=a.smoke,backend='math',
        blocks=len(jobs),questions=total,versions=ver,cap=32 if mp else 24,
        sources={f+'.py':fingerprint(Path(f+'.py')) for f in files},origin=fingerprint(root/'spec.json'))
    if a.screen is not None:
        assert re.fullmatch(r'e2[hcd](sm|eval)[37]',str(a.screen))
        assert read(a.screen/'spec.json')==spec
        spec.update(screen=str(a.screen),sealed=fingerprint(a.screen/'spec.json'),
                    blocks_sha=[fingerprint(a.screen/f'{i:04d}.json') for i in range(len(jobs))])
    print(json.dumps(spec),flush=True)
    a.out.mkdir(exist_ok=True)
    f=a.out/'spec.json'
    if f.exists():assert read(f)==spec
    else:save_json(f,spec)
    if mp:blobs,questions=load_docs(cohort)
    else:imgs=inputs(jobs,src)
    e=Engine(root_for(a.cache,MODELS[model]))
    start=time.perf_counter();completed=0;done=0
    for i,(uid,data0) in enumerate(jobs):
        name=f'{i:04d}.json';path=a.out/name
        parent=read(root/name);h=fingerprint(root/name)
        assert uid==parent['key']
        qty=sum(len(g['items']) for g in data0) if mp else 8
        if path.exists():
            x=read(path);assert x['key']==uid and x['parent']==h
            completed+=qty;continue
        def fail(detail):
            where=a.out/('mismatch_'+name)
            if not where.exists():save_json(where,dict(key=uid,detail=detail))
        previous=None
        if a.screen is not None:
            old=read(a.screen/name)
            assert old['key']==uid and old['parent']==h
            previous=old['galleries']
        t=time.perf_counter()
        if mp:
            galleries=[]
            for j,(g,b) in enumerate(zip(data0,parent['galleries'],strict=True)):
                assert b['pages']==g['pages']
                cases=[(r['qid'],questions[r['qid']]) for r in g['items']]
                chunk=with_documents(e,[blobs[f] for f in g['pages']],cases,b,a.smoke,fail,None if previous is None else previous[j])
                galleries.append(chunk)
        else:
            galleries=with_photos(e,src,[imgs[r['uid']] for r in data0],data0,parent,a.smoke,fail,previous)
        save_json(path,dict(key=uid,parent=h,galleries=galleries,seconds=time.perf_counter()-t))
        done+=qty;completed+=qty;dt=time.perf_counter()-start
        print(json.dumps(dict(block=i+1,total_blocks=len(jobs),seconds=round(dt,2),questions=completed,total=total,
            remaining=round(dt/done*(total-completed)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    assert completed==total
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
