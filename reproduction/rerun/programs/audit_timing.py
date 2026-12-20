"""Timing of the two extra allocation comparisons, with an exact stopping record and a census."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import argparse,json,os,time
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar_design3 import inventory,layout,parse,score
from polar3 import inputs
from one_gallery import One
from retained_bank import Bank
from neighbor_reader import traced
from geometric_pack import evaluate,path as direct
from fraction_design import planner,schedule
from paired_sign import SignAudit
from audit_order import ORDER

LANES={'joint':['B','O0','O1'],'audit':['M0','M1','C0','C1']}
CAP=24


def stamp(e):
    torch.cuda.synchronize(e.device)
    return time.perf_counter_ns()


def advance(tests,net):
    for t,x in zip(tests,net,strict=True):
        if t.decision is None:t.observe(x)
    return [asdict(t.decision) if t.decision else None for t in tests]


def decode(e,b,bank,actions,smoke):
    logits=[]
    def go(rows):
        def step():
            answers,check,z=bank.run(b,rows,CAP,smoke)
            if smoke:logits.append(z)
            return answers,check
        return traced(e,step)
    out=go(actions)
    return out,(logits[0] if smoke else None)


def reverse(e,b,bank,actions,out,z):
    flip,logits=decode(e,b,bank,actions[::-1],True)
    assert out['answers']==flip['answers'][::-1] and torch.equal(z,logits.flip(0))
    assert out['check']==dict(flip['check'],active=flip['check']['active'][::-1])


def anchors(e,b,bank,f,plan,measured,logits):
    # A three-row, unit-coefficient call. At 384 these are exactly the timed rows.
    if plan['k']==384:
        assert measured['indices']==f['anchors']
        y={name:measured[name] for name in ('answers','check')}
        z=logits
    else:
        assert plan['k']==96 and measured['indices']!=f['anchors']
        acts=[f['outputs'][i] for i in f['anchors']]
        y,z=decode(e,b,bank,acts,True)
        reverse(e,b,bank,acts,y,z)
    physical=b.sparse(plan['ids'])
    ref=e.prefill(physical)[0].float()
    sim=torch.nn.functional.cosine_similarity(ref,z)
    assert sim.shape==(3,) and float(sim.min())>.99 and torch.isfinite(sim).all()
    replay=direct(e,3,physical,True)
    top=(ref.argmax(1)==z.argmax(1)).tolist()
    for same,a,c in zip(top,replay['answers'],y['answers'],strict=True):
        assert same==(a['tokens'][0]==c['tokens'][0])
    return dict(result=y,direct=replay,top=top,cos=sim.tolist(),measured=plan['k']==384)


def view(e,imgs,enc,questions,smoke):
    start=stamp(e)
    z=torch.cat([v[0] for v in enc])
    plans=planner([v[1].tolist() for v in enc])[::3]
    rows=[]
    calls={'joint':0,'audit':0}
    for plan in plans:
        k=plan['k']
        f=schedule(384,k)
        order=f['lookup']['fixed']
        chosen={label:[order[int(a[-1]) if len(a)>1 else 0][a[0]] for a in seq]
                for label,seq in LANES.items()}
        assert len(set(chosen['joint']+chosen['audit']))==7
        bank=None
        prompts=[]
        for j,text in questions:
            b=One(e,z,*layout('cord'),text,imgs,smoke)
            if bank is None:bank=Bank(e,b,plan['ids'])
            result={};kept={}
            for name,ix in chosen.items():
                acts=[f['outputs'][i] for i in ix]
                begin=stamp(e)
                y,logits=decode(e,b,bank,acts,smoke)
                cost=stamp(e)-begin
                assert cost>0
                calls[name]+=cost
                if smoke:kept[name]=logits
                result[name]=dict(indices=ix,ns=cost,**y)
            controls={};native={}
            if smoke:
                for name,ix in reversed(list(chosen.items())):
                    y,z0=decode(e,b,bank,[f['outputs'][i] for i in ix],True)
                    assert y.items()<=result[name].items() and torch.equal(z0,kept[name])
                for name,ix in chosen.items():
                    reverse(e,b,bank,[f['outputs'][i] for i in ix],result[name],kept[name])
                native=anchors(e,b,bank,f,plan,result['joint'],kept['joint'])
                controls=evaluate(e,b,bank,dict(schedule=f,ids=plan['ids']),True)
            prompts.append(dict(key=j,prompt_sha=sha256(text.encode()).hexdigest(),
                           user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
                           pack=b.checks,calls=result,control=controls,native=native))
        rows.append(dict(k=k,ids=plan['ids'],answers=prompts,kv=bank.persist))
        del bank
    span=stamp(e)-start
    return dict(levels=rows,times=dict(**calls,context=span-sum(calls.values()),total=span))


def read_pair(e,imgs,items,probe):
    start=stamp(e)
    words=[{k:t[k] for k in ('uid','query')} for t in items]
    enc,qs,info=get_inputs(e,imgs,words,probe,False)
    features=stamp(e)-start
    views=[view(e,imgs[::s],enc[::s],qs,probe) for s in (1,-1)]
    return info,qs,views,features


def grade(views,qs,labels,detector,prior,info):
    for tag in ['uids','value','weights']:assert info[tag]==prior[tag]
    v=[0,0]
    for f,g in enumerate(views):
        feed=detector['orders'][f]
        assert feed['flip']==f
        assert info['orders'][f]['prompts']==prior['orders'][f]['prompts']
        for i,level in enumerate(g['levels']):
            old=prior['galleries'][f]['levels'][i*3]
            assert level['ids']==old['ids'] and level['k']==old['k'] and level['kv']==old['kv']
            for (j,text),a,b in zip(qs,level['answers'],old['answers'],strict=True):
                assert all(a[k]==b[k] for k in ('key','prompt_sha','user_sha','pack'))
                task,cue,neg=parse(text)
                assert task=='cord' and neg==bool(j%2)
                x,y=feed['signals'][cue]['ll']['scores']
                slot=int(x>y if neg else x<y)
                target=labels[(j//2)^(j%2)]
                mc=a['calls']['audit']['answers']
                mark=[int(score('cord',mc[m+slot]['pred'],target)['correct']) for m in (0,2)]
                a['marked']=dict(slot=slot,net=mark[0]-mark[1])
                v[i]+=a['marked']['net']
    return v


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('must run with assertions enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['rksm3','rksm7','rktrain3','rktrain7'],required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    a=p.parse_args()
    os.umask(0o077)
    bootstrap=time.perf_counter_ns()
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
    for name in ('neighbor_reader.py','audit_timing.py','audit_order.py','paired_sign.py',
                 'geometric_design.py','geometric_pack.py','spatial_priority.py','ordinary_proof3.py'):
        files[name]=fingerprint(name)
    assert len(ORDER)==186 and sorted(ORDER)==list(range(186))
    assert len({k for k,_ in tasks})==len(tasks)
    position={u:i for i,(u,_) in enumerate(tasks)}
    keys=sorted(position)
    order=[0] if a.smoke else list(ORDER)
    e=Engine(root_for(a.cache,MODELS[model]))
    spec=dict(model=model,source=a.source,origin=previous[a.source],retriever=detector,signal=previous[detector],
              parents=previous,limit=a.limit,offset=0,split=split,dataset='cord',smoke=a.smoke,
              blocks=len(tasks),questions=8*len(tasks),sources=files,versions=vers,lanes=LANES,
              cap=CAP,eos=sorted(e.eos),index=index,stats=stats,backend='math',
              order=order,weights=384,widths=[96,384],columns=8,boundary=320)
    a.out.mkdir(exist_ok=True)
    path=a.out/'spec.json'
    if path.exists():assert load(path)==spec
    else:save_json(path,spec)
    print('config',fingerprint(path),'questions',spec['questions'],flush=True)
    images=inputs(tasks,'cord')
    if not a.smoke:
        warm=inventory('.','cord','dev')[0][:1]
        pics=inputs(warm,'cord')
        assert set(pics).isdisjoint(images)
        before=[pics[v['uid']] for v in warm[0][1]]
        read_pair(e,before,warm[0][1],False)
        del before,warm,pics
    torch.cuda.reset_peak_memory_stats(e.device)
    tic=stamp(e)
    print('setup_ns',tic-bootstrap,flush=True)
    tests=[SignAudit(len(tasks),8,8) for _ in range(2)]
    first=None;resumed=0;done=0
    for step,group in enumerate(order,1):
        uid=keys[group]
        i=position[uid]
        t,items=tasks[i]
        assert t==uid
        file=a.out/f'{i:04d}.json'
        if file.is_file():
            assert not done
            prev=load(file)
            assert prev['key']==uid and prev['step']==step and prev['group']==group
            assert prev['parents']=={k:fingerprint(Path(k)/file.name) for k in parents}
            saved=advance(tests,prev['net'])
            assert prev['decisions']==saved
            if all(prev['decisions']) and first is None:first=step
            resumed+=1
            continue
        start=stamp(e)
        imgs=[images[w['uid']] for w in items]
        info,qs,views,res=read_pair(e,imgs,items,a.smoke)
        read_end=stamp(e)
        refs={k:fingerprint(Path(k)/file.name) for k in parents}
        src=load(Path(a.source)/file.name)
        det=load(Path(detector)/file.name) if detector!=a.source else src
        assert uid==src['key']==det['key']
        assert src['uids']==det['uids']==info['uids']
        assert src['detector']==(None if detector==a.source else refs[detector])
        net=grade(views,qs,items,det,src,info)
        decisions=advance(tests,net)
        if all(decisions) and first is None:first=step
        end=stamp(e)
        stats=dict(total=end-start,features=res,grade=end-read_end,elapsed=end-tic,resumed=resumed,
                   setup=tic-bootstrap,peak=torch.cuda.max_memory_allocated())
        save_json(file,dict(key=uid,parents=refs,step=step,group=group,net=net,decisions=decisions,
                            uids=info['uids'],value=info['value'],views=views,times=stats))
        done+=1
        elapsed=(stamp(e)-tic)*1e-9
        print(json.dumps(dict(block=step,total=len(order),seconds=round(elapsed,2),first=first,
                   remaining=round(elapsed/done*(len(order)-step)),peak_MB=round(stats['peak']/1.e6))),flush=True)
    assert all(t.decision is not None for t in tests) and first is not None
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

