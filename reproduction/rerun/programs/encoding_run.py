"""Fixed routes and physical masks, alternate only the image-encoding layout."""
from hashlib import sha256
from pathlib import Path
import argparse,json,os,time
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar_design3 import inventory,layout
from polar3 import inputs
from cord_pack import bits
from bundle_pack import user_template
from one_gallery import One
from retained_bank import Bank
from ordinary_proof3 import official
from geometric_design import masks,CAP
from geometric_pack import evaluate,path as generate
from fraction_design import planner


def joint(e,imgs,prompt,enc,smoke):
    packed=e.proc(text=[user_template(e,prompt,2)],images=imgs,return_tensors='pt',padding=False,do_resize=False)
    pix=packed.pixel_values.to(e.device)
    grid=packed.image_grid_thw.to(e.device)
    orig=[e.pixels(img) for img in imgs]
    assert torch.equal(pix,torch.cat([x[0] for x in orig]))
    assert torch.equal(grid,torch.cat([x[1] for x in orig]))
    assert grid.tolist()==[[1,48,32]]*2
    views=e.net.get_image_features(pix,grid)
    assert len(views)==2
    if smoke:
        for inp,base in zip(orig,enc,strict=True):
            assert torch.equal(base[0],e.encode(inp).features.reshape_as(base[0]))
    inside=[v[0] for v in enc]
    a,b=torch.cat(inside),torch.cat(views)
    assert a.shape==b.shape and a.dtype==b.dtype==torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    z=torch.nn.functional.cosine_similarity(a.float(),b.float(),dim=1)
    cos=torch.nn.functional.cosine_similarity(a.double().flatten(),b.double().flatten(),dim=0)
    meta=dict(joint=list(map(bits,views)),separate=list(map(bits,inside)),pixels=bits(pix),
              ids=bits(packed.input_ids),cos=float(cos),site_min=float(z.min()),n_under=int((z<.999).sum()))
    return a,b,meta


def checked_official(e,imgs,prompt,solo,pair,full):
    logit=[]
    def collect(_m,_a,y):
        if not logit:logit.append(y.logits[:,-1].float().clone())
    hook=e.net.register_forward_hook(collect)
    try:
        op=official(e,imgs,prompt,False,pair,full,CAP)
    finally:
        hook.remove()
    assert op['exact_vision'] and op['top1'] and op['same']
    assert op['manual']==full['tokens']==op['generated']
    assert op['manual_x']==op['official_x']==bits(pair.x)
    raw=e.prefill((solo.x,solo.pos))[0].float()
    cos=float(torch.nn.functional.cosine_similarity(raw,logit[0]).item())
    return dict(stock=op,solo_cos=cos,solo_top=bool(raw.argmax()==logit[0].argmax()))


def view(e,imgs,enc,prompts,old,geometry,smoke,spatial):
    a,b,meta=joint(e,imgs,prompts[0][1],enc,smoke)
    weights=[x[1].tolist() for x in enc]
    salient=planner(weights)[::3]
    assert len(salient)==2
    prior=old['levels'][::3]
    assert len(prior)==2
    levels={'saliency':[]}
    for cfg,s,ref in zip(geometry['levels'],salient,prior,strict=True):
        assert s['k']==ref['k']==cfg['k'] and s['ids']==ref['ids']
        levels['saliency'].append({**cfg,'ids':s['ids']})
    if spatial:levels['spatial']=geometry['levels']
    choices=['joint','separate'] if smoke else ['joint']
    banks={}
    answers=[]
    for j,prompt in prompts:
        packed={name:One(e,values,*layout('cord'),prompt,imgs,smoke)
                for name,values in (('separate',a),('joint',b))}
        x,y=packed['separate'],packed['joint']
        assert x.checks==y.checks and torch.equal(x.ids,y.ids) and torch.equal(x.pos,y.pos)
        assert torch.equal(x.x[:,x.non],y.x[:,y.non])
        if not j:assert bits(y.ids)==meta['ids']
        text_sha=sha256(prompt.encode()).hexdigest()
        user=sha256(str(y.user).encode('ascii')).hexdigest()
        for ref in prior:
            q=ref['answers'][j]
            assert q['key']==j and q['prompt_sha']==text_sha and q['user_sha']==user and q['pack']==x.checks
        full={name:generate(e,1,(g.x,g.pos),smoke) for name,g in packed.items()}
        one={name:generate(e,2,g.sparse(geometry['one']),smoke) for name,g in packed.items()}
        stock=checked_official(e,imgs,prompt,x,y,full['joint']['answers'][0]) if smoke else {}
        if smoke:assert stock['solo_top']==(stock['stock']['generated'][0]==full['separate']['answers'][0]['tokens'][0])
        variants={}
        for name in choices:
            g=packed[name]
            result={}
            for mode,plans in levels.items():
                if not j:banks[name,mode]=[Bank(e,g,p['ids']) for p in plans]
                outputs=[evaluate(e,g,bank,p,smoke) for bank,p in zip(banks[name,mode],plans,strict=True)]
                if name=='separate' and mode=='saliency':
                    for out,ref in zip(outputs,prior,strict=True):
                        assert out['kv']==ref['kv'] and out['check']==ref['answers'][j]['check']
                        for v,w in zip(out['outputs'],ref['answers'][j]['outputs'],strict=True):
                            assert w.items()<=v.items()
                result[mode]=outputs
            variants[name]=result
        answers.append(dict(key=j,user_sha=user,prompt_sha=text_sha,pack=x.checks,full=full,one=one,
                           calibration=stock,variants=variants))
    return dict(meta=meta,masks=[v['ids'] for v in salient],answers=answers)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['rksm3','rksm7','rktrain3','rktrain7'],required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.limit==int(a.smoke) and a.offset==0 and a.smoke==('sm' in a.source)
    split='dev' if a.smoke else 'train'
    model=a.source[-1]+'b'
    detector=a.source[:-1]+'3'
    parents=list(dict.fromkeys((a.source,detector)))
    tasks,stats,index=inventory('.','cord',split)
    if a.smoke:tasks=tasks[:1]
    assert len(tasks)==(1 if a.smoke else 186)
    vers=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    previous={}
    files={}
    for key in parents:
        path=Path(key)/'spec.json'
        obs=load(path)
        assert obs['model']==key[-1]+'b' and obs['smoke']==a.smoke and obs['revisions']==data.REVISIONS
        assert obs['index']==index and obs['stats']==stats and obs['blocks']==len(tasks)
        assert obs['split']==split and obs['versions']==vers
        for name,v in obs['sources'].items():
            assert name==Path(name).name
            package=Path(data.__file__).parent if name in ('data.py','diversity.py','engine.py') else Path('.')
            assert fingerprint(package/name)==files.setdefault(name,v)==v
        previous[key]=fingerprint(path)
    if model=='7b':
        assert obs['model']=='3b'
        src=load(Path(a.source)/'spec.json')
        assert src['retriever']==detector and src['signal']==previous[detector]
    for name in ('neighbor_reader.py','encoding_run.py','geometric_pack.py','geometric_design.py',
                 'spatial_priority.py','ordinary_proof3.py'):
        files[name]=fingerprint(name)
    e=Engine(root_for(a.cache,MODELS[model]))
    spec=dict(model=model,source=a.source,origin=previous[a.source],retriever=detector,signal=previous[detector],
              parents=previous,limit=a.limit,offset=0,split=split,dataset='cord',smoke=a.smoke,
              blocks=len(tasks),questions=8*len(tasks),sources=files,versions=vers,settings=masks('cord',False),
              cap=CAP,modes=['saliency']+(['spatial'] if model=='3b' else []),eos=sorted(e.eos),index=index,stats=stats,backend='math')
    a.out.mkdir(exist_ok=True)
    path=a.out/'spec.json'
    if path.exists():assert load(path)==spec
    else:save_json(path,spec)
    print(json.dumps({k:v for k,v in spec.items() if k not in ('settings','sources')}),flush=True)
    print('config',fingerprint(path),flush=True)
    images=inputs(tasks,'cord')
    tic=time.perf_counter()
    done=0
    for i,(uid,pair) in enumerate(tasks):
        path=a.out/f'{i:04d}.json'
        refs={key:fingerprint(Path(key)/path.name) for key in parents}
        if path.exists():
            z=load(path)
            assert z['key']==uid and z['parents']==refs
            continue
        start=time.perf_counter()
        old=load(Path(a.source)/path.name)
        det=load(Path(detector)/path.name)
        assert uid==old['key']==det['key']
        assert old['detector']==(None if model=='3b' else refs[detector])
        imgs=[images[r['uid']] for r in pair]
        enc,prompts,info=get_inputs(e,imgs,pair,a.smoke,False)
        for key in ('uids','weights','value'):assert info[key]==old[key]
        assert info['uids']==det['uids']
        for x,y,z in zip(info['orders'],old['orders'],det['orders'],strict=True):
            assert x['preview']==y['preview'] and x['prompts']==y['prompts']
            assert x['flip']==y['flip']==z['flip']
            assert all(p['user']==q['user'] for p,q in zip(y['prompts'],z['prompts'],strict=True))
        galleries=[view(e,imgs[::step],enc[::step],prompts,old['galleries'][j],spec['settings'],a.smoke,model=='3b')
                   for j,step in enumerate((1,-1))]
        if a.smoke:
            assert galleries[0]['meta']['joint']==galleries[1]['meta']['joint'][::-1]
        save_json(path,dict(key=uid,parents=refs,uids=info['uids'],value=info['value'],galleries=galleries,
                            seconds=time.perf_counter()-start))
        done+=1
        elapsed=time.perf_counter()-tic
        print(json.dumps(dict(block=i+1,total=len(tasks),seconds=round(elapsed,2),
              remaining=round(elapsed/done*(len(tasks)-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

