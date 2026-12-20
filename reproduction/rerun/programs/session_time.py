"""Synchronized, two-question, four-token development sessions on the same two CPU images."""
from pathlib import Path
import argparse,json,os,time
import torch
from mp_design import H,W,PROMPT,cue
from mp_index import DB
from mp_vision import vision
from mp_run import resize
from one_gallery import One
from cord_pack import encode,user_template
from query_page import likelihood
from probe import fingerprint,save_json
from native_pairs2 import read
from window_run import material,links,reader
from window_design import digest,rank
from session_design import METHODS,MENUS,STEPS,timed_order,profile_groups,ids_for
from session_core import scorer,ask,Prefix,continuation


class Clock:
    def __init__(self,e):
        self.dev=e.device
        torch.cuda.synchronize(self.dev)
        torch.cuda.reset_peak_memory_stats(self.dev)
        self.base=torch.cuda.memory_allocated(self.dev)
        self.ns={}
        self.last=time.perf_counter_ns()

    def mark(self,k):
        torch.cuda.synchronize(self.dev)
        now=time.perf_counter_ns()
        assert k==STEPS[len(self.ns)] and now>self.last
        self.ns[k]=now-self.last
        self.last=now

    def report(self):
        assert tuple(self.ns)==STEPS
        return dict(base=self.base,live=self.live,peak=torch.cuda.max_memory_allocated(self.dev),
                    end=torch.cuda.memory_allocated(self.dev),ns=self.ns,total=sum(self.ns.values()))


def encode_pair(e,images):
    encoded=[vision(e,img,False) for img in images]
    values=torch.cat([u[0] for u in encoded])
    weights=[u[1].tolist() for u in encoded]
    return dict(v=values,ranks=rank(weights,2))


def alone(e,pool,prompt):
    full=user_template(e,prompt,2)
    before,after=full.split(prompt)
    suffix=encode(e,prompt+after)
    a=encode(e,before)
    assert encode(e,full)==a+suffix and a.count(e.image_id)==2
    assert e.image_id not in suffix and len(a)-2==18
    ids=torch.tensor([suffix],device=e.device,dtype=torch.long)
    x=e.net.get_input_embeddings()(ids)
    pos=pool.last+torch.arange(1,len(suffix)+1,device=e.device)[None,None,:]
    assert int(pos[0,0,0])==18+2*max(H,W)
    return x,pos


def request(e,state,method,menu,timer,t,text):
    probe=words=0
    slot=None
    scores=None
    q=text.strip()
    if (method in ('Cached','Shared') and t==1) or method=='Short':
        per=96 if method=='Short' else 192
        ids=[sorted(v[:per]) for v in state['ranks']]
        sign=likelihood(e,state['v'],ids,H,W,q,PROMPT)
        assert sign['aligned']
        probe=sign['visual']
        words=sign['extra_text']
        scores=sign['scores']
        slot=sign['rank'][0]
    elif method in ('NewShort','Reserve'):
        if t==1:
            state['scorer']=scorer(e,state['v'],[sorted(v[:96]) for v in state['ranks']],False)
            probe=192
            words=2*(state['scorer'].n-96)
        sign=ask(e,state['scorer'],q)
        scores=sign['scores']
        slot=sign['rank'][0]
        words+=2*sign['steps']
    elif method in ('Shared','Cached'):
        slot=state['choice']
    if t==1 and method in ('Shared','Cached','Reserve'):state['choice']=slot
    hit=t==2 and (method in ('Cached','Wide') or (method=='Reserve' and slot==state['choice']))
    make=t==1 and method in ('Cached','Wide','Reserve')
    timer.mark('select'+str(t))
    prompt=cue(q)
    if hit:
        parent=state['reader']
        x,p=alone(e,parent,prompt)
        k=parent.n-18
        reader_text=x.shape[1]
    else:
        if method in ('Balanced','Wide'):
            k=576 if method=='Balanced' else 768
            ids=sorted(j for r in state['ranks'] for j in r[:k//2])
        else:
            k=288 if method=='NewShort' else 192 if method=='Reserve' and t==2 else 384
            ids=ids_for(state['ranks'],menu,slot,k)
        b=One(e,state['v'],H,W,prompt)
        x,p=b.sparse([ids])
        assert b.l-b.N==18 and x.shape[1]==len(b.non)+k
        reader_text=len(b.non)
    timer.mark('pack'+str(t))
    if make:
        cut=18+k
        parent=state['reader']=Prefix(e,x[:,:cut],p[:,:,:cut],inspect=False)
        pf=continuation(e,parent,x[:,cut:],p[:,:,cut:])
        if method in ('Cached','Wide'):
            del state['v'],state['ranks']
    elif hit:pf=continuation(e,parent,x,p)
    else:pf=e.prefill((x,p))
    timer.mark('read'+str(t))
    out=e.decode(pf,4,fixed=True)
    assert out.shape==(1,4)
    return dict(probe=probe,words=words,choice=slot,score=scores,reader=k,text=reader_text,
                reuse=hit,visual=probe+(0 if hit else k)),out


def persistent(state):
    def size(x):return x.numel()*x.element_size()
    features=size(state['v']) if 'v' in state else 0
    kept=dict(features=features,scorer=0,reader=0,logits=0,positions=0)
    for key in ('scorer','reader'):
        if key in state:
            saved=state[key]
            kept[key]=saved.size
            kept['logits']+=saved.extra
            kept['positions']+=size(saved.last)
    return kept


def pair(e,images,queries,method,menu):
    assert len(images)==len(queries)==2
    timer=Clock(e)
    state=encode_pair(e,images)
    timer.mark('vision')
    a,x=request(e,state,method,menu,timer,1,queries[0])
    timer.mark('decode1')
    timer.live=torch.cuda.memory_allocated(e.device)
    retained=persistent(state)
    b,y=request(e,state,method,menu,timer,2,queries[1])
    timer.mark('decode2')
    z=timer.report()
    for row,tokens in [(a,x),(b,y)]:row['tokens']=tokens[0].tolist()
    n=a['visual']+b['visual']
    assert n==(1152 if method in METHODS[:3] else 576 if method=='Reserve' and b['reuse'] else 768)
    return dict(method=method,menu=menu,visual=n,retained=retained,first=a,second=b,**z)


def validate(e,images,queries):
    # Outside the clock, check the text-only continuation against the complete retained sequence.
    state=encode_pair(e,images)
    src=[]
    for text in queries:
        b=One(e,state['v'],H,W,cue(text.strip()))
        src.append(b)
    wide=sorted(j for r in state['ranks'] for j in r[:384])
    for menu in MENUS:
        for ids in (wide,ids_for(state['ranks'],menu,0,384),ids_for(state['ranks'],menu,1,384)):
            x,p=src[0].sparse([ids])
            cut=18+len(ids)
            base=Prefix(e,x[:,:cut],p[:,:,:cut])
            for b in src:
                a,d=b.sparse([ids])
                base.check(a,d)
                z,v=alone(e,base,b.prompt)
                assert torch.equal(z,a[:,cut:]) and torch.equal(v,d[:,:,cut:])
                one=continuation(e,base,z,v)
                two=continuation(e,base,a[:,cut:],d[:,:,cut:])
                assert torch.equal(one[0],two[0])
                assert torch.equal(e.decode(one,4,fixed=True),e.decode(two,4,fixed=True))
            base.finish()


def document(e,i,g,blobs,texts,trace,warm):
    images=[resize(blobs[p]) for p in g['pages']]
    questions=[texts[t['qid']] for t in g['items']]
    trace.update(stage='independent')
    validate(e,images,questions)
    rows=[]
    memo={}
    trace.update(stage='warmup')
    if warm:
        for menu in MENUS:
            for method in METHODS:pair(e,images,questions,method,menu)
    for rep in range(2):
        for order in (0,1):
            for menu in MENUS[::(-1 if (i+rep+order)%2 else 1)]:
                for method in timed_order(i,menu,order,rep):
                    trace.update(stage='time',rep=rep,order=order,menu=menu,method=method)
                    result=pair(e,images,questions[::-1] if order else questions,method,menu)
                    key=(order,menu,method)
                    signature=(result['first'],result['second'],result['retained'])
                    assert memo.setdefault(key,signature)==signature
                    rows.append(dict(rep=rep,order=order,**result))
    assert len(rows)==56
    return dict(group=digest(g),rows=rows,warm=warm)


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--model',choices=('3b',),required=True)
    p.add_argument('--split',choices=('dev',),required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert args.offset==0 and args.limit==int(args.smoke) and args.source=='cssm3'
    assert args.out.name==('ctsm3' if args.smoke else 'ctdev3')
    index=Path('mp_data/index.json')
    info=read(index)
    assert info['dataset']==DB and all(fingerprint(k)==v for k,v in info['sources'].items())
    sample=profile_groups(info['rows'])
    groups=sample[:1] if args.smoke else sample
    del info
    meta=links([args.source],args.model,index)
    meta['sources']['session_time.py']=fingerprint('session_time.py')
    e=reader(args.model,args.cache)
    spec=dict(model=args.model,source=args.source,dataset='mp',treatment='session-time',split='dev',
              smoke=args.smoke,offset=0,limit=args.limit,index=fingerprint(index),order=digest(groups),
              cap=4,fixed=True,eos=sorted(e.eos),backend='default_sdpa',methods=list(METHODS),
              blocks=len(groups),sessions=len(groups)*56,**meta)
    args.out.mkdir(exist_ok=True)
    cfg=args.out/'spec.json'
    if cfg.exists():assert read(cfg)==spec
    else:save_json(cfg,spec)
    print('config',fingerprint(cfg),'sessions',spec['sessions'],flush=True)
    todo=[]
    for i,g in enumerate(groups):
        dst=args.out/f'{i:04d}.json'
        if dst.exists():assert read(dst)['group']==digest(g)
        else:todo.append((i,g,dst))
    torch.cuda.reset_peak_memory_stats(e.device)
    if todo:
        blobs,texts=material([dict(galleries=[g]) for _,g,_ in todo],[])
        start=time.perf_counter()
        for done,(i,g,dst) in enumerate(todo,1):
            t0=time.perf_counter()
            trace=dict(block=i)
            try:result=document(e,i,g,blobs,texts,trace,done==1)
            except Exception as err:
                trace['exception']=type(err).__name__
                save_json(args.out.parent/f'{args.out.name}-{i:04d}-{time.time_ns()}-failure.json',trace)
                raise
            save_json(dst,dict(**result,seconds=time.perf_counter()-t0))
            elapsed=time.perf_counter()-start
            print(json.dumps(dict(block=i+1,total=len(groups),seconds=round(elapsed,2),
                        remaining=round(elapsed*(len(todo)-done)/done),
                        peak_MB=round(max(t['peak'] for t in result['rows'])/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()

