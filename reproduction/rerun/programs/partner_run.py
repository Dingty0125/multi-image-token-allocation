"""One fixed shape, two possible partners. Compare merged tensors without running a text decoder."""
from pathlib import Path
import argparse,os,time,json
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from cord_pack import bits
from polar3 import inputs
from polar_design3 import inventory


def read(p):return json.loads(p.read_bytes())


def compare(x,y):
    assert x.shape==y.shape and len(x.shape)==2 and len(x)==384
    assert x.dtype==y.dtype==torch.bfloat16
    a=x.double()
    b=y.double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert (a.norm(dim=1)>1.e-10).all() and (b.norm(dim=1)>1.e-10).all()
    c=torch.nn.functional.cosine_similarity(a,b,dim=1,eps=1.e-12)
    diff=x.contiguous().view(torch.int16)!=y.contiguous().view(torch.int16)
    n=int(diff.sum())
    left,right=bits(x),bits(y)
    same=left==right
    assert (n==0)==same
    return dict(left=left,right=right,same=same,changed=n,sites=int(diff.any(1).sum()),
                max_abs=float((a-b).abs().max()),min_cos=float(c.min()))


def check(e,photos,base,smoke,state):
    a,b=[z['meta'] for z in base['galleries']]
    assert a['separate']==base['value']==b['separate'][::-1]
    assert a['joint']==b['joint'][::-1]
    state.update(stage='pixels')
    p=[e.pixels(im) for im in photos]
    assert len(p)==2 and all(v[2]==(24,16) and v[1].tolist()==[[1,48,32]] for v in p)
    merged=torch.cat([v[0] for v in p])
    grid=torch.cat([v[1] for v in p])
    assert grid.dtype==torch.int64 and grid.shape==(2,3) and merged.dtype==torch.float32
    assert bits(merged)==a['pixels'] and bits(torch.cat([v[0] for v in p[::-1]]))==b['pixels']
    state.update(stage='singles')
    solo=[e.encode(v).features.reshape(384,-1) for v in p]
    assert all(v.shape==(384,2048) for v in solo)
    state.update(singles=[bits(x) for x in solo],expected_singles=a['separate'])
    assert state['singles']==state['expected_singles']
    def paired(i,j):
        pixels=torch.cat([p[i][0],p[j][0]])
        assert torch.equal(torch.cat([p[i][1],p[j][1]]),grid)
        assert pixels.shape==merged.shape and pixels.dtype==merged.dtype and pixels.stride()==merged.stride()
        assert torch.equal(pixels[:len(pixels)//2],p[i][0]) and torch.equal(pixels[len(pixels)//2:],p[j][0])
        features=e.net.get_image_features(pixels,grid)
        assert len(features)==2 and all(f.shape==solo[0].shape for f in features)
        return features,bits(pixels)
    state.update(stage='joint')
    joint,pix=paired(0,1)
    state.update(features=list(map(bits,joint)),expected=a['joint'])
    assert pix==a['pixels'] and state['features']==state['expected']
    assert all(v.dtype==torch.bfloat16 for v in list(joint)+solo)
    same=[paired(i,i) for i in (0,1)]
    state.update(stage='duplicates',duplicates=[list(map(bits,q[0])) for q in same])
    terms=[]
    for i in (0,1):
        z,_=same[i]
        terms.append(dict(partner=compare(joint[i],z[i]),slots=compare(z[0],z[1]),
                          layout=compare(solo[i],joint[i])))
    if smoke:
        state.update(stage='repeat')
        assert pix==bits(merged) and state['singles']==[bits(e.encode(v).features.reshape(384,-1)) for v in p]
        for i,j,ref in [(0,1,(joint,pix)),(0,0,same[0]),(1,1,same[1])]:
            z,px=paired(i,j)
            assert px==ref[1] and list(map(bits,z))==list(map(bits,ref[0]))
    return dict(pair=pix,grid=bits(grid),shape=list(grid.shape),sites=384,
                ordered_pixels=[bits(v[0]) for v in p],dimension=solo[0].shape[1],
                repeated=smoke,duplicates=[q[1] for q in same],comparisons=terms)


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions are required')
    start=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=('ezsm3','eztrain3'),required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.smoke==(a.source=='ezsm3') and a.offset==0 and a.limit==int(a.smoke)
    split='dev' if a.smoke else 'train'
    tasks,stats,index=inventory('.','cord',split)
    if a.smoke:tasks=tasks[:1]
    src=Path(a.source)
    s=read(src/'spec.json')
    assert len(tasks)==s['blocks']==(1 if a.smoke else 186) and s['stats']==stats
    assert s['index']==index and s['model']=='3b' and s['smoke']==a.smoke and s['split']==split
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert s['versions']==versions and s['source']==('rksm3' if a.smoke else 'rktrain3')
    old=Path(s['source'])/'spec.json'
    assert read(old)['revisions']==data.REVISIONS and fingerprint(old)==s['origin']
    assert {'cord_pack.py','polar3.py','engine.py','data.py','probe.py','encoding_run.py'}<=s['sources'].keys()
    files={}
    for name,h in s['sources'].items():
        assert name==Path(name).name
        d=Path(data.__file__).parent if name in ('engine.py','diversity.py','data.py') else Path('.')
        files[name]=fingerprint(d/name)
        assert files[name]==h
    files['partner_run.py']=fingerprint(Path(__file__))
    e=Engine(root_for(a.cache,MODELS['3b']))
    backend=e.net.model.visual.config._attn_implementation
    assert backend=='sdpa' and e.net.config.text_config.hidden_size==2048
    spec=dict(model='3b',split=split,dataset='cord',offset=0,limit=a.limit,smoke=a.smoke,
              blocks=len(tasks),questions=0,images=2*len(tasks),versions=versions,backend=backend,
              source=a.source,origin=fingerprint(src/'spec.json'),sources=files,index=index,stats=stats,
              modes=['partner','slots','layout'],dtype='bfloat16',grid=[1,48,32])
    a.out.mkdir(exist_ok=True)
    dest=a.out/'spec.json'
    if dest.exists():assert read(dest)==spec
    else:save_json(dest,spec)
    print('config',fingerprint(dest),'images',spec['images'],flush=True)
    images=inputs(tasks,'cord')
    torch.cuda.reset_peak_memory_stats(e.device)
    setup=time.perf_counter()-start
    tick=time.perf_counter()
    done=0
    for b,(uid,pair) in enumerate(tasks):
        path=a.out/f'{b:04d}.json'
        parent=fingerprint(src/path.name)
        uids=[q['uid'] for q in pair]
        if path.exists():
            old=read(path)
            assert old['parent']==parent and old['key']==uid and old['uids']==uids
            continue
        state=dict(block=b)
        begin=time.perf_counter()
        try:
            ref=read(src/path.name)
            assert ref['uids']==uids and ref['key']==uid
            obj=check(e,[images[k] for k in uids],ref,a.smoke,state)
        except Exception as exc:
            state.update(error=type(exc).__name__)
            save_json(a.out.parent/f'{a.out.name}-{b:04d}-{time.time_ns()}-failure.json',state)
            raise
        torch.cuda.synchronize()
        save_json(path,dict(key=uid,uids=uids,parent=parent,setup=setup,seconds=time.perf_counter()-begin,**obj))
        done+=1
        secs=time.perf_counter()-tick
        print(json.dumps(dict(block=b+1,total=len(tasks),seconds=round(secs,2),setup=round(setup,2),
              remaining=round(secs/done*(len(tasks)-b-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
