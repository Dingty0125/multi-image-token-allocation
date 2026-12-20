"""Two original document pages, fixed-layout readouts and one scoped floating-point setting."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import math
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from cord_pack import bits
from mp_design import H,W,cue
from window_design import digest
from window_selector import question_key
from one_gallery import One
from operand_diagnostic import reduced,reduction
from tail_reader import Guard,originals,tensors
import fetch_design as d


def traced(e,body):
    """Record argmax separately because topk can break an exact tie in a different order."""
    path=[]
    sent=[]
    def before(module,args,kw):
        if path:
            y=kw['input_ids']
            assert y.shape==(len(path[-1][0]),1)
            sent.append((y[:,0]==path[-1][0]).all())
    def take(module,args,out):
        raw=out.logits[:,-1].detach().float()
        values,ids=raw.topk(2,dim=1)
        path.append((raw.argmax(1),ids,values,torch.isfinite(raw).all()))
    h1=e.net.register_forward_pre_hook(before,with_kwargs=True)
    h2=e.net.register_forward_hook(take)
    try:
        answers,check=body()
    finally:
        h2.remove()
        h1.remove()
    assert len(path)==len(sent)+1==max(a['generated'] for a in answers)
    assert torch.stack(sent+[v[-1] for v in path]).all()
    tok,top,logits=[torch.stack([t[j] for t in path],dim=1) for j in range(3)]
    gaps=logits[:,:,0]-logits[:,:,1]
    decoded=e.unpack(tok)
    streams=(answers,decoded,tok.tolist(),top.tolist(),logits.tolist(),gaps.tolist())
    for a,alt,t,z,v,g in zip(*streams,strict=True):
        assert all(a[k]==w for k,w in alt.items()) and a.get('margin',g[0])==g[0]
        n=a['generated']
        a.update(tokens=t[:n],top=z[:n],logits=v[:n],gaps=g[:n],margin=g[0])
    return dict(answers=answers,check=check)


class Checked(Guard):
    """Rebuild every suffix row from the requested two masses and the physical site map."""
    def call(self,mask,p,**kw):
        if self.after is not None:
            width=mask.shape[-1]
            if self.step==0:
                bias=[]
                labels=self.tags.tolist()
                for j,left,right in self.recipe:
                    ids=labels[j]
                    n=sum(0<=v<768 for v in ids)
                    def add(v):
                        if v<0:return 0.
                        amount,count=(left,n) if v<768 else (right,384-n)
                        return math.log(amount/count) if amount else -math.inf
                    bias.append([add(v) for v in ids]+[0.]*(width-self.cut))
                prior=torch.tensor(bias,dtype=torch.float32,device=mask.device)
                block=torch.ones((width-self.cut,width),device=mask.device,dtype=torch.bool).triu(self.cut+1)
                expect=prior[:,None,:].expand(-1,width-self.cut,-1).masked_fill(block,-math.inf)
                assert torch.equal(expect,mask[:,0])
                self.old=prior
            else:
                expected=torch.nn.functional.pad(self.old,(0,self.step))
                assert torch.equal(expected,mask[:,0,0])
        return super().call(mask,p,**kw)


def setting(required):
    assert reduced() is required and not torch.backends.cuda.matmul.allow_tf32
    return required


@contextmanager
def guarded(e,log):
    log.update(initial=setting(True),forwards=0)
    def verify(module,args):
        setting(False)
        log['forwards']+=1
    try:
        with reduction(False):
            log.update(reader=setting(False))
            hook=e.net.register_forward_pre_hook(verify)
            try:
                yield
                assert log['forwards']>0
            finally:
                hook.remove()
    finally:
        log.update(restored=setting(True))


def prepare(e,vectors,images,text,visible,stock):
    key=question_key(e,text)
    assert key==visible and H==32 and W==24
    assert len(vectors)==len(images)==2
    assert all(v.dtype==torch.bfloat16 and v.shape[0]==768 for v in vectors)
    prompt=cue(text.strip())
    b=One(e,torch.cat(vectors),H,W,prompt,list(images) if stock else images,stock)
    assert b.l==1554 and b.M==768 and b.N==1536 and b.pages==2
    assert b.vi.tolist()==[*range(15,783),*range(785,1553)]
    assert b.non.tolist()==[*range(15),783,784,*range(1553,b.ids.shape[1])]
    assert b.ids.shape[1]==b.r+5 and b.r==b.l+len(b.user)
    assert b.pos.shape==(3,1,b.ids.shape[1]) and b.pos.dtype==torch.int64
    assert b.x.dtype==torch.bfloat16 and torch.equal(b.x[0,b.vi],b.values)
    assert b.checks['end']==b.ids.shape[1]-1473
    record=dict(visible=key,pack=b.checks,input=bits(b.x),ids=bits(b.ids),width=b.values.shape[1],
                prompt=sha256(prompt.encode()).hexdigest(),
                user=sha256(str(b.user).encode('ascii')).hexdigest(),words=len(b.user))
    return b,record


class Copy:
    """X uses V's original marker/rotary layout. Only selected post-merger values change."""
    def __init__(self,b,ranks,winner,order):
        self.base=b
        masks,source=d.layouts(ranks,winner)
        self.choices=[masks[i] for i in order]
        self.where=originals(b,self.choices)
        self.visual=b.ids[0,self.where]==b.eng.image_id
        ids=torch.tensor([source[i] for i in order],device=b.device)
        self.vectors=b.values[ids]
        keep=torch.tensor(self.choices,device=b.device)
        self.changed=ids!=keep
        expected=[0,0,144,0]
        assert self.changed.sum(1).tolist()==[expected[j] for j in order]
        assert self.where.shape==(4,402) and (self.visual.sum(1)==384).all()
        assert torch.equal(self.where[self.visual].reshape(4,384),b.vi[keep])
        j=order.index(2)
        assert torch.equal(self.where[j],self.where[order.index(1)])
        self.proof=dict(mapping=digest([masks,source]),orig=bits(self.where),
                        change=bits(self.vectors[self.changed]),positions=bits(b.pos[:,0,self.where]))
        self.calls=0

    def __getattr__(self,name):
        return getattr(self.base,name)

    def sparse(self,choices):
        assert choices==self.choices
        x,p=self.base.sparse(choices)
        before=x[:,:402]
        assert torch.equal(p[:,:,:402],self.base.pos[:,0,self.where])
        assert torch.equal(p[:,:,402:],self.base.pos[:,:,1554:].expand(-1,4,-1))
        observed=before[self.visual].reshape_as(self.vectors)
        assert torch.equal(observed[~self.changed],self.vectors[~self.changed])
        z=x.clone()
        new=z[:,:402]
        new[self.visual]=self.vectors.flatten(0,1)
        assert torch.equal(new[self.visual],self.vectors.flatten(0,1))
        assert torch.equal(new[~self.visual],before[~self.visual])
        assert torch.equal(z[:,402:],x[:,402:])
        self.calls+=1
        return z,p


def generate(bank,b,actions):
    assert bank.after is None and bank.live is None
    bank.after=b.pos[:,:,b.l:]
    bank.step=0
    bank.recipe=actions
    first=[]
    def body():
        ans,c,z=bank.run(b,actions,d.LIMIT,smoke=True)
        first.append(z)
        return ans,c
    try:
        out=traced(b.eng,body)
        c=out['check']
        assert len(first)==1 and c['steps']==bank.step and c['cut']==402
        assert c['verified']==2*bank.depth and c['hooks']==bank.step*bank.depth
        assert len(out['answers'])==len(c['active'])==len(actions)
    finally:
        bank.after=None
    return out,first[0]


def reference(b,winner,ranks):
    """Independent raster pass. Check every packed vector and all three original coordinate axes."""
    ind={}
    for j,row in enumerate(ranks):
        for rank,p in enumerate(row):
            ind[768*j+p]=rank
    def row(k,l):
        return [i for i in range(1536) if ind[i]<(k if i//768==winner else l)]
    u=row(192,192)
    v=row(336,48)
    h=row(384,0)
    pool=[i for i in u if i//768==winner]
    donors=iter([t for i,t in enumerate(pool) if i%4 in (0,2,3)])
    stored=set(u)
    x=[p if p in stored else next(donors) for p in v]
    assert next(donors,None) is None and len(set(x))==240 and set(x)<=stored
    assert [u,v,v,h]==b.choices and digest([[u,v,v,h],[u,v,x,h]])==b.proof['mapping']
    compact,pos=b.sparse(b.choices)
    non=[*range(15),783,784,*range(1553,b.ids.shape[1])]
    vid=[*range(15,783),*range(785,1553)]
    for j,(where,src) in enumerate(zip((u,v,v,h),(u,v,x,h),strict=True)):
        order=sorted(non+[vid[p] for p in where])
        idx=torch.tensor(order,device=b.device)
        assert idx[402:].tolist()==list(range(1554,b.ids.shape[1]))
        visual=b.ids[0,idx]==b.eng.image_id
        target=b.x[0,idx]
        target[visual]=b.values[torch.tensor(src,device=b.device)]
        assert torch.equal(compact[j],target) and torch.equal(pos[:,j],b.pos[:,0,idx])
    return dict(embeddings=bits(compact),positions=bits(pos),source=bits(b.vectors))


def native(b):
    """Direct one-piece reader on four unweighted masks in physical row order."""
    x,p=b.sparse(b.choices)
    assert x.shape[0]==4 and torch.equal(p[:,1],p[:,2])
    assert bits(p[:,:,:402])==b.proof['positions']
    dense=b.base
    records={}
    for name,ctx in [('math',sdpa_kernel(SDPBackend.MATH)),('unforced',nullcontext())]:
        first=[]
        def body():
            state=dense.eng.prefill((x,p))
            first.append(state[0].float())
            return dense.eng.unpack(dense.eng.decode(state,d.LIMIT)),dict(seq=x.shape[1])
        with ctx:result=traced(dense.eng,body)
        assert len(first)==1 and torch.isfinite(first[0]).all()
        records[name]=result,first[0]
    return records


def compare(ref,other):
    assert ref.shape==other.shape and ref.ndim==2
    assert torch.isfinite(ref).all() and torch.isfinite(other).all()
    return dict(cos=torch.nn.functional.cosine_similarity(ref,other).tolist(),
                top=(ref.argmax(1)==other.argmax(1)).tolist(),
                max_abs=(ref-other).abs().amax(1).tolist())


def split(base,ranks,winner,order=(0,1,2,3),reverse=False):
    b=Copy(base,ranks,winner,order)
    recipe=d.branch(winner,order)
    bank=Checked(b,b.choices)
    snapshot=[t.clone() for t in tensors(bank)]
    out,z=generate(bank,b,recipe[::-1] if reverse else recipe)
    assert len(snapshot)==2*bank.depth
    assert torch.stack([(l==r).all() for l,r in zip(tensors(bank),snapshot,strict=True)]).all()
    assert b.calls==2 and bank.cut==402 and bank.checks==bank.depth
    if reverse:
        out['answers'].reverse()
        out['check']['active'].reverse()
        z=z.flip(0)
    meta=dict(prefix=bank.checks,immutable=len(snapshot),cache=bank.persist,
              positions=b.proof,first=bits(z),layers=bank.depth)
    return out,z,meta,b,bank


def exercise(base,ranks,winner,out,z,b,bank,event):
    checks=dict(independent=reference(b,winner,ranks))
    event("independent",checks["independent"])
    for k,order,flip in [('prefix',(3,2,1,0),False),('suffix',(0,1,2,3),True)]:
        rev,alt,m,_,other=split(base,ranks,winner,order,flip)
        equality=out==rev and torch.equal(z,alt)
        checks[k]=dict(output=rev,meta=m,match=equality,first=compare(z,alt))
        event(k,checks[k])
        assert equality
        del other
    singles=[]
    first=[]
    saved=[t.clone() for t in tensors(bank)]
    for step in d.branch(winner):
        sub,y=generate(bank,b,[step])
        singles.append(sub)
        first.append(y)
    assert torch.stack([(l==r).all() for l,r in zip(tensors(bank),saved,strict=True)]).all()
    checks['single']=dict(outputs=singles,first=compare(z,torch.cat(first)))
    event('single',checks['single'])
    ix=list(d.NATIVE)
    for k,(a,y) in native(b).items():
        checks[k]=dict(output=a,first=compare(z[ix],y))
        event(k,checks[k])
    assert min(checks['math']['first']['cos'])>.99
    return checks


def read(e,vectors,images,text,visible,ranks,winner,stock=False,event=None):
    """One guarded reader call. Development-only controls are excluded from ordinary timing."""
    precision={}
    with guarded(e,precision):
        base,identity=prepare(e,vectors,images,text,visible,stock)
        out,z,meta,b,bank=split(base,ranks,winner)
        rec=dict(identity=identity,winner=winner,recipe=d.branch(winner),output=out,meta=meta)
        if event is not None:
            event('ordinary',rec)
            rec['checks']=exercise(base,ranks,winner,out,z,b,bank,event)
    rec['precision']=precision
    if event is None:assert precision['forwards']==out['check']['steps']+1
    return rec
