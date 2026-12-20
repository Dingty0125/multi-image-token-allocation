"""Each run is an independent batch-one reader. Only input embeddings are resident."""
from pathlib import Path
import argparse,json,time,os,torch,transformers
from vtc.data import MODELS,REVISIONS,root_for,grid_image
from vtc.engine import Engine
from probe import save_json,fingerprint
from native_pairs2 import load_docs
from mp_design import tasks,cue,H,W
from mp_run import resize
from implicit_design import cases
from block_cost import run
from block_cost_design import NUM,OUTPUT,METHODS

def get(f):return json.loads(f.read_bytes())
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--split',choices=('dev',),required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077);torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke)
    n=1 if a.smoke else NUM
    x=Path('mp_data/index.json')
    charts=cases(a.cache,'dev',n,0)
    documents=tasks(get(x)['rows'],'dev',0,n)
    blobs,strings=load_docs([dict(galleries=[dict(items=[v['row']])]) for v in documents])
    assert len(charts)==len(documents)==n
    files=('block_cost_run','block_cost','block_cost_design','twoblock_core','twoblock_design',
           'observed_pack','retained_bank','coverage_reader','chart_vision','native_pairs2','native_pairs_design',
           'mp_design','mp_run','mp_index','implicit_design','bundle_design','one_gallery','cord_pack','probe')
    ver=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    cfg=dict(model=a.model,split='dev',roles=METHODS,limit=a.limit,offset=a.offset,smoke=a.smoke,
        blocks=2*n,output=OUTPUT,index=fingerprint(x),versions=ver,revisions=REVISIONS,
        sources={f+'.py':fingerprint(f+'.py') for f in files})
    print(json.dumps(cfg),flush=True)
    a.out.mkdir(exist_ok=True)
    dest=a.out/'spec.json'
    if dest.exists():assert get(dest)==json.loads(json.dumps(cfg))
    else:save_json(dest,cfg)
    e=Engine(root_for(a.cache,MODELS[a.model]))
    start=time.perf_counter()
    for j in range(2*n):
        file=a.out/f'{j:04d}.json'
        if file.exists():continue
        i=j%n
        if j<n:
            uid,hw,items=charts[i]
            pics=[grid_image(t.image()) for t in items]
            prompt=items[0].prompt()
        else:
            item=documents[i];uid=item['key'];row=item['row']
            hw=H,W;pics=[resize(blobs[r]) for r in row['pages'][:2]]
            prompt=cue(strings[row['qid']])
        data=run(e,pics,prompt,hw,a.smoke,i)
        save_json(file,dict(key=uid,corpus='charts' if j<n else 'mp',**data))
        print(json.dumps(dict(block=j+1,total=2*n,seconds=time.perf_counter()-start)),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
