"""Two domains, audited public inputs, no downloads or foreign evaluation server."""
import os,time,argparse,json,io,zipfile
from pathlib import Path
import torch,numpy,transformers
from PIL import Image,ImageOps
from vtc import data,engine,diversity
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from probe import fingerprint,save_json
from cord import load_images
from polar_design3 import inventory,sha,layout
from polar_run3 import run

def inputs(blocks,source):
    if source=='cord':
        return load_images([(g,[{k:v for k,v in r.items() if k!='query'} for r in rows],[]) for g,rows in blocks])
    h,w=layout(source)
    out={}
    with zipfile.ZipFile('assets/coco2017/val2017.zip') as z:
        for key,rows in blocks:
            for row in rows:
                payload=z.read('val2017/'+row['file'])
                assert sha(payload)==row['digest']
                with Image.open(io.BytesIO(payload)) as im:
                    img=ImageOps.exif_transpose(im).convert('RGB')
                    out[row['uid']]=ImageOps.pad(img,(w*28,h*28),method=Image.Resampling.BICUBIC,
                                            color=(255,255,255),centering=(.5,.5))
    return out

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=('3b','7b'),required=True)
    p.add_argument('--source',choices=('cord','photo'),required=True)
    p.add_argument('--split',choices=('dev','eval','train'),required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert min(a.limit,a.offset)>=0
    if a.smoke:assert 1<=a.limit<=2 and a.split=='dev'
    os.umask(0o077)
    torch.set_num_threads(2)
    allrows,stats,hashes=inventory('.',a.source,a.split)
    blocks=allrows[a.offset:a.offset+a.limit] if a.limit else allrows[a.offset:]
    assert blocks
    src=[Path(__file__)]+[Path(__file__).with_name(f+'.py') for f in
        ('polar_run3','polar_design3','menu_design','menu_score','one_gallery','query_page','mp_design','chart_vision',
        'cord','cord_public','cord_index','cord_pack','cord_design','cord_probe','bundle_pack','bundle_design','probe','design')]
    src.extend(Path(x.__file__) for x in [engine,data,diversity])
    cfg=dict(split=a.split,source=a.source,model=a.model,smoke=a.smoke,limit=a.limit,offset=a.offset,blocks=len(blocks),
             stats=stats,index=hashes,sources={x.name:fingerprint(x) for x in src},revisions=data.REVISIONS,
             policy=dict(positions=384,preview=48,early=288,split=144,max_answer=24),
             versions=dict(torch=torch.__version__,numpy=numpy.__version__,transformers=transformers.__version__,
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()))
    a.out.mkdir(exist_ok=True)
    name=a.out/'spec.json'
    if name.exists():assert json.loads(name.read_bytes())==cfg
    else:save_json(name,cfg)
    print(json.dumps(cfg),flush=True)
    gallery=inputs(blocks,a.source)
    eng=Engine(root_for(a.cache,MODELS[a.model]))
    t0=time.perf_counter();done=0
    for i,(key,rows) in enumerate(blocks):
        f=a.out/f'{i:04d}.json'
        if f.exists():
            old=json.loads(f.read_bytes())
            assert old['key']==key and old['uids']==[v['uid'] for v in rows]
            continue
        tic=time.perf_counter()
        body=run(eng,[gallery[r['uid']] for r in rows],a.source,rows,a.smoke)
        save_json(f,dict(key=key,**body,seconds=time.perf_counter()-tic))
        done+=1;tm=time.perf_counter()-t0
        if done<=3 or done%4==0 or i==len(blocks)-1:
            print(json.dumps(dict(block=i+1,total=len(blocks),seconds=round(tm,2),remaining=round(tm/done*(len(blocks)-i-1)),
                             peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
