"""First-step diagnostic for the pre-specified development masks. No answer grading."""
from pathlib import Path
import json,os,argparse
import torch,transformers
from torch.nn.attention import sdpa_kernel,SDPBackend
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from receipt_rates import load,get_inputs
from polar_design3 import inventory,layout
from polar3 import inputs
from one_gallery import One
from retained_bank import Bank,offsets
from mixed_design import design,PAIRS
from encoding_run import joint
from probe import fingerprint,save_json
from cord_pack import bits


def sim(x,y):
    assert x.ndim==y.ndim==2 and x.shape==y.shape
    a=x.float()
    b=y.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    c=torch.nn.functional.cosine_similarity(a,b)
    assert torch.isfinite(c).all()
    return [dict(cos=float(v),max_abs=float((u-w).abs().max()),first=[int(u.argmax()),int(w.argmax())])
            for u,w,v in zip(a,b,c,strict=True)]


def prefill(e,p):
    d=e.prefill(p)[0].float()
    with sdpa_kernel(SDPBackend.MATH):m=e.prefill(p)[0].float()
    return d,m


def inputs_equal(p,q,ix):
    assert len(p)==len(q)==2
    assert torch.equal(p[0],q[0][ix]) and torch.equal(p[1],q[1][:,ix])


def study(e,b,config,tag,bank,d,m,full):
    masks=config['images']
    s=slice(3*PAIRS.index(tag),3*PAIRS.index(tag)+3)
    ids=masks[s]
    assert bank.choices==ids
    rules=config['schedule']
    act=rules['outputs']
    ix=rules['anchors']
    assert ix==[0,3,6]
    index,bias,_=offsets(bank.tags,384,[act[i] for i in ix],None)
    assert index.tolist()==[0,1,2] and not bias.count_nonzero()
    physical=b.sparse(ids)
    inputs_equal(physical,full,s)
    a=bank.run(b,act,1,True)[2]
    reverse=bank.run(b,act[::-1],1,True)[2]
    assert torch.equal(a,reverse.flip(0))
    f=a[ix].float()
    t,u=prefill(e,physical)
    refs=dict(split=f,triple=t,three_math=u,combined=d[s],combined_math=m[s])
    tests={}
    for n,(i,x) in enumerate(refs.items()):
        for j,y in list(refs.items())[n+1:]:
            tests[i+'-'+j]=sim(x,y)
    flags=sorted({k for r in tests.values() for k,v in enumerate(r) if v['cos']<=.99 or v['first'][0]!=v['first'][1]})
    single={}
    for k in flags:
        inp=b.sparse([ids[k]])
        inputs_equal(inp,physical,slice(k,k+1))
        h,r=prefill(e,inp)
        single[str(k)]={name:[sim(x[k:k+1],value)[0] for value in (h,r)] for name,x in refs.items()}
    return dict(tag=tag,tests=tests,single=single,x=bits(physical[0]),positions=bits(physical[1]),
                hashes={n:bits(x) for n,x in refs.items()})


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert not a.out.exists() and os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    e=Engine(root_for(a.cache,MODELS['7b']))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    parents={}
    sources={}
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    from vtc import data
    for name in ('rksm7','rksm3','ezsm7'):
        path=Path(name)/'spec.json'
        prev=load(path)
        assert prev['split']=='dev' and prev['smoke'] and prev['model']==name[-1]+'b' and versions==prev['versions']
        parents[name]=fingerprint(path)
        for src,h in prev['sources'].items():
            root=Path(data.__file__).parent if src in ('engine.py','data.py','diversity.py') else Path('.')
            assert Path(src).name==src and fingerprint(root/src)==sources.setdefault(src,h)==h
    assert prev['parents']=={n:v for n,v in parents.items() if n!='ezsm7'}
    for name in ('mixed_diagnosis.py','mixed_design.py','mixed_pack.py','mixed_run.py'):sources[name]=fingerprint(name)
    tasks,counts,index=inventory('.','cord','dev')
    assert counts==prev['stats'] and index==prev['index']
    tasks=tasks[:1]
    images=inputs(tasks,'cord')
    uid,pair=tasks[0]
    views=load(Path('ezsm7/0000.json'))
    old=load(Path('rksm7/0000.json'))
    assert old['key']==uid==views['key']
    assert views['parents']=={k:fingerprint(Path(k)/'0000.json') for k in prev['parents']}
    pics=[images[r['uid']] for r in pair]
    words=[dict(uid=r['uid'],query=r['query']) for r in pair]
    enc,prompts,info=get_inputs(e,pics,words,True,False)
    assert info['value']==old['value']==views['value'] and info['weights']==old['weights']
    records=[]
    for f,step in enumerate((1,-1)):
        imgs=pics[::step]
        val=enc[::step]
        target=views['galleries'][f]
        _,features,meta=joint(e,imgs,prompts[0][1],val,True)
        assert meta==target['meta']
        configs=design([v[1].tolist() for v in val])
        assert [v['images'][:3] for v in configs]==target['masks']
        banks={}
        for j,q in prompts:
            b=One(e,features,*layout('cord'),q,imgs,True)
            assert b.checks==target['answers'][j]['pack'] and b.user==old['orders'][f]['prompts'][j]['user']
            for v in configs:
                masks=v['images']
                full=b.sparse(masks)
                d,m=prefill(e,full)
                for i,tag in enumerate(PAIRS):
                    if not j:banks[v['k'],tag]=Bank(e,b,masks[i*3:i*3+3])
                    rec=study(e,b,v,tag,banks[v['k'],tag],d,m,full)
                    records.append(dict(f=f,j=j,k=v['k'],**rec))
            print('complete',f,j,flush=True)
    assert len(records)==64
    save_json(a.out,dict(parents=parents,sources=sources,versions=versions,records=records))
    print('COMPLETE',fingerprint(a.out),flush=True)


if __name__=='__main__':main()
