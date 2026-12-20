"""Expand either receipt independently with the original preview and unchanged coefficient sums."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import time
import torch
import transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar_design3 import inventory,layout
from polar3 import inputs
from one_gallery import One
from bundle_pack import predict
from retained_bank import Bank
from neighbor_reader import traced
from growth_design import WIDTHS,N,CAP,recipe,masks,designs,access_plan


def controls(e,b,bank,rows,enabled,smoke):
    def one(prefix,actions,allow):
        logits=[]
        def run():
            y,c,z=prefix.run(b,actions,CAP,smoke,access=allow)
            if smoke:logits.append(z)
            return y,c
        return traced(e,run),logits
    main,first=one(bank,rows,enabled)
    anchor={}
    if smoke:
        ids=bank.choices
        reverse,second=one(bank,rows[::-1],enabled[::-1] if enabled else None)
        mirror=Bank(e,b,ids[::-1])
        remap=[[len(ids)-1-j,x,y] for j,x,y in rows]
        back,third=one(mirror,remap,enabled)
        del mirror
        assert len(first)==len(second)==len(third)==1
        error=(first[0]-second[0].flip(0)).abs().amax(1)
        permutation=(first[0]-third[0]).abs().amax(1)
        assert torch.isfinite(error).all() and torch.isfinite(permutation).all()
        single=[]
        gaps=[]
        for i,(j,x,y) in enumerate(rows):
            separate=Bank(e,b,[ids[j]])
            alone,seen=one(separate,[(0,x,y)],[enabled[i]] if enabled else None)
            assert alone['check']['active']==[main['check']['active'][i]]
            gaps.append(float((first[0][i]-seen[0][0]).abs().max()))
            single.extend(alone['answers'])
            del separate
        assert len(single)==len(rows)
        anchor=dict(reverse=reverse,mirror=back,single=single,
                    reverse_max_abs=error.tolist(),mirror_max_abs=permutation.tolist(),single_max_abs=gaps)
    return dict(outputs=main['answers'],check=main['check'],anchors=anchor),first


def display(e,imgs,enc,prompts,old,smoke):
    h,w=layout('cord')
    assert h*w==N and len(enc)==2
    values=torch.cat([v[0] for v in enc])
    weights=[v[1].tolist() for v in enc]
    levels=[]
    acl=access_plan(weights)
    for k in WIDTHS:
        ids=masks(weights,k)
        rules=recipe(k)
        rows=rules['actions']
        ref=old['levels'][3 if k==384 else 0]
        if k in (96,384):assert ref['k']==k and ref['ids']==ids
        bank=None
        answers=[]
        for (j,q),previous in zip(prompts,ref['answers'],strict=True):
            b=One(e,values,h,w,q,imgs,smoke)
            text=sha256(q.encode()).hexdigest()
            user=sha256(str(b.user).encode('ascii')).hexdigest()
            assert previous['key']==j and previous['prompt_sha']==text and previous['user_sha']==user
            assert previous['pack']==b.checks
            if bank is None:bank=Bank(e,b,ids)
            run,first=controls(e,b,bank,rows,None,smoke)
            if smoke and rules['anchors']:
                physical=b.sparse(ids)
                x=e.prefill(physical)[0].float()
                unweighted=first[0][rules['anchors']]
                cos=torch.nn.functional.cosine_similarity(x,unweighted)
                assert torch.isfinite(cos).all()
                direct=predict(e,physical,CAP)
                assert len(direct)==3
                run['anchors'].update(direct=direct,cos=cos.tolist(),top=(x.argmax(1)==unweighted.argmax(1)).tolist())
            if k==384:
                extra,_=controls(e,b,bank,[z['action'] for z in acl],[z['ids'] for z in acl],smoke)
                run['restricted']=extra
            answers.append(dict(key=j,user_sha=user,prompt_sha=text,pack=b.checks,**run))
        levels.append(dict(k=k,ids=ids,kv=bank.persist,answers=answers))
        del bank
    return dict(levels=levels,access=acl)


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
    for name in ('neighbor_reader.py','growth_run.py','growth_design.py'):
        files[name]=fingerprint(name)
    e=Engine(root_for(a.cache,MODELS[model]))
    spec=dict(model=model,source=a.source,origin=previous[a.source],retriever=detector,signal=previous[detector],
              parents=previous,limit=a.limit,offset=0,split=split,dataset='cord',smoke=a.smoke,
              blocks=len(tasks),questions=8*len(tasks),sources=files,versions=vers,settings=designs(),
              cap=CAP,eos=sorted(e.eos),index=index,stats=stats,backend='math')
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
        galleries=[display(e,imgs[::step],enc[::step],prompts,old['galleries'][j],a.smoke)
                   for j,step in enumerate((1,-1))]
        save_json(path,dict(key=uid,parents=refs,uids=info['uids'],value=info['value'],galleries=galleries,
                            seconds=time.perf_counter()-start))
        done+=1
        elapsed=time.perf_counter()-tic
        print(json.dumps(dict(block=i+1,total=len(tasks),seconds=round(elapsed,2),
              remaining=round(elapsed/done*(len(tasks)-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
