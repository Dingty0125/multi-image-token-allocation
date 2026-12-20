"""Development-only 7B RI diagnostic on all 48 native unweighted anchors."""
import argparse,os
from pathlib import Path
import torch
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar_design3 import inventory,layout
from polar3 import inputs
from one_gallery import One
from encoding_run import joint
from ri_design import priority,design,menu,R_KEYS,REPEATED
from ri_pack import query_features,mask_hex
from retained_bank import Bank,offsets
from mixed_diagnosis import prefill,inputs_equal,sim
from cord_pack import bits


def check(e,b,v,base):
    tags=menu(v['k'])
    assert tuple(v['images'])==tags and base['schedule']==v['schedule']
    assert all(v['images'][t]==base['images'][i] for t,i in REPEATED.items())
    ls=[v['images'][t] for t in tags]
    idx=[tags.index(t) for t in R_KEYS]
    assert idx==[8,11,12]
    masks=[ls[k] for k in idx]
    batch=b.sparse(ls)
    direct=b.sparse(masks)
    inputs_equal(direct,batch,idx)
    d,m=prefill(e,batch)
    bank=Bank(e,b,masks)
    assert bank.choices==masks
    plan=v['schedule']
    anchors=plan['anchors']
    actions=plan['outputs']
    assert anchors==[0,3,6]
    ix,h,_=offsets(bank.tags,384,[actions[j] for j in anchors],None)
    assert ix.tolist()==[0,1,2] and not h.count_nonzero()
    x=bank.run(b,actions,1,True)[2]
    rev=bank.run(b,actions[::-1],1,True)[2]
    assert torch.equal(x,rev.flip(0))
    t,u=prefill(e,direct)
    paths=dict(split=x[anchors].float(),triple=t,three_math=u,combined=d[idx],combined_math=m[idx])
    terms={}
    for c,(i,a) in enumerate(paths.items()):
        for j,y in list(paths.items())[c+1:]:
            terms[i+'-'+j]=sim(a,y)
    flags=sorted({c for r in terms.values() for c,z in enumerate(r) if z['cos']<=.99 or z['first'][0]!=z['first'][1]})
    single={}
    for c in flags:
        p=b.sparse([masks[c]])
        inputs_equal(p,direct,slice(c,c+1))
        refs=prefill(e,p)
        single[str(c)]={k:[sim(z[c:c+1],r)[0] for r in refs] for k,z in paths.items()}
    return dict(k=v['k'],masks={t:mask_hex(m) for t,m in v['images'].items()},rows=len(ls),
                tests=terms,single=single,x=bits(direct[0]),positions=bits(direct[1]),
                hashes={k:bits(z) for k,z in paths.items()})


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions required')
    from vtc import data
    import transformers
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert not a.out.exists() and os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    path=Path('rism7/spec.json')
    spec=load(path)
    assert spec['smoke'] and spec['model']=='7b' and spec['split']=='dev' and spec['blocks']==1
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert versions==spec['versions']
    assert set(spec['parents'])=={'rksm7','rksm3','ezsm7','mxsm7'}
    for name,h in spec['parents'].items():assert fingerprint(Path(name)/'spec.json')==h
    for name,h in spec['sources'].items():
        root=Path(data.__file__).parent if name in ('engine.py','data.py','diversity.py') else Path('.')
        assert Path(name).name==name and fingerprint(root/name)==h
    e=Engine(root_for(a.cache,MODELS['7b']))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    tasks,counts,index=inventory('.','cord','dev')
    assert counts==spec['stats'] and index==spec['index']
    tasks=tasks[:1]
    images=inputs(tasks,'cord')
    uid,pair=tasks[0]
    old=load(Path('rksm7/0000.json'))
    views=load(Path('mxsm7/0000.json'))
    assert uid==old['key']==views['key']
    assert views['parents']=={k:fingerprint(Path(k)/'0000.json') for k in spec['parents'] if k!='mxsm7'}
    pics=[images[r['uid']] for r in pair]
    words=[dict(uid=r['uid'],query=r['query']) for r in pair]
    enc,qs,info=get_inputs(e,pics,words,True,False)
    assert info['value']==old['value']==views['value'] and info['weights']==old['weights']
    records=[]
    for f,step in enumerate((1,-1)):
        imgs=pics[::step];v=enc[::step]
        target=views['galleries'][f]
        _,z,meta=joint(e,imgs,qs[0][1],v,True)
        assert meta==target['meta']
        visual=z.float().contiguous().cpu().numpy()
        sal=[p[1].tolist() for p in v]
        for j,q in qs:
            b=One(e,z,*layout('cord'),q,imgs,True)
            assert b.checks==target['answers'][j]['pack'] and b.user==old['orders'][f]['prompts'][j]['user']
            scores=priority(visual,query_features(e,b))
            for cfg,base in zip(design(sal,scores['scores']),target['configs'],strict=True):
                records.append(dict(f=f,j=j,**check(e,b,cfg,base)))
            print('complete',f,j,flush=True)
    assert len(records)==16
    save_json(a.out,dict(spec=fingerprint(path),versions=versions,program=fingerprint('ri_diagnosis.py'),records=records))
    print('COMPLETE',fingerprint(a.out),flush=True)


if __name__=='__main__':main()
