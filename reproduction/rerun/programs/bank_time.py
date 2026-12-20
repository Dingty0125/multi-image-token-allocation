"""Paired, counterbalanced fixed-decode sessions. Read two CPU images once per policy."""
import torch
from mp_design import H,W,PROMPT,cue
from one_gallery import One
from mp_run import resize
from session_core import Prefix,continuation
from session_time import Clock,encode_pair,pair
from window_design import digest
from bank_design import agenda
from bank_core import frame,extend,page,split,clock


def request(e,state,timer,t,text):
    q=text.strip()
    if t==1:
        masks=[sorted(a[:384]) for a in state.pop('ranks')]
        v=state.pop('v')
        state['pools']=[page(e,v,m,False) for m in masks]
        del v
    p=state['pools']
    signal=split(e,p,q)
    choice=signal['rank'][0]
    timer.mark('select'+str(t))
    parent=p[choice]
    x,pos=extend(e,parent,frame(e,cue(q))[1])
    timer.mark('pack'+str(t))
    pre=continuation(e,parent,x,pos)
    timer.mark('read'+str(t))
    tokens=e.decode(pre,4,fixed=True)
    assert tokens.shape==(1,4)
    return dict(choice=choice,score=signal['scores'],words=2*(23+signal['steps']),
                visual=768 if t==1 else 0,text=x.shape[1]+(32 if t==1 else 0)),tokens


def routed(e,images,queries):
    timer=Clock(e)
    state=encode_pair(e,images)
    timer.mark('vision')
    a,x=request(e,state,timer,1,queries[0])
    timer.mark('decode1')
    timer.live=torch.cuda.memory_allocated(e.device)
    assert tuple(state)==('pools',)
    roots=state['pools']
    saved=dict(features=0,scorer=0,reader=sum(p.size for p in roots),logits=sum(p.extra for p in roots),
               positions=sum(p.last.numel()*p.last.element_size() for p in roots))
    b,y=request(e,state,timer,2,queries[1])
    timer.mark('decode2')
    z=timer.report()
    for r,out in ((a,x),(b,y)):r['tokens']=out[0].tolist()
    return dict(method='A',visual=768,retained=saved,first=a,second=b,**z)


def check(e,images,questions):
    state=encode_pair(e,images)
    for j,order in enumerate(state['ranks']):
        mask=sorted(order[:384])
        parent=page(e,state['v'],mask,True)
        for prompt in (PROMPT,*(cue(q) for q in questions)):
            b=One(e,state['v'][j*768:(j+1)*768],H,W,prompt)
            x,p=b.sparse([[v-j*768 for v in mask]])
            parent.check(x,p)
            a,pos=extend(e,parent,frame(e,prompt)[1])
            assert torch.equal(x[:,400:],a) and torch.equal(p[:,:,400:],pos)
        parent.finish()


def timed(e,i,g,blobs,texts,trace):
    images=[resize(blobs[k]) for k in g['pages']]
    qs=[texts[r['qid']] for r in g['items']]
    assert len(qs)==len(images)==2
    start=clock()
    check(e,images,qs)
    if i==0:
        trace.update(stage='warm')
        routed(e,images,qs)
        pair(e,images,qs,'Wide','one')
    out=[]
    seen={}
    for rev,rep,key in agenda(i):
        trace.update(stage='timed',method=key,rev=rev,rep=rep)
        seq=qs[::-1] if rev else qs
        t=routed(e,images,seq) if key=='A' else pair(e,images,seq,'Wide','one')
        for field,p in zip(('first','second'),(rev,1-rev),strict=True):
            v=t[field]
            signature=[v[k] for k in ('tokens','score','choice')]
            assert seen.setdefault((key,p),signature)==signature
        out.append(dict(rev=rev,rep=rep,key=key,**t))
    return dict(rows=out,order=digest(g),warm=i==0,seconds=clock()-start)
