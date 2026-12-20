"""Audit the historical Bank implementation without changing the attention calculation."""
from math import log
from time import perf_counter
import torch
from retained_bank import Bank
from bundle_pack import predict
from neighbor_reader import traced
from dense_design import CAP,N,masks,physical,digest


class Watched(Bank):
    def __init__(self,e,b,ids,recipe):
        self.checked=0
        self.ncalls=0
        self.after=b.pos[:,:,b.l:]
        self.rows=recipe
        self.expect=b
        super().__init__(e,b,ids)
        assert self.ncalls==1 and self.checked==self.depth

    def call(self,mask,p,**kw):
        # Reconstruct the prefill and suffix columns from their original token indices.
        dev=p.device
        if not self.ncalls:
            b=self.expect
            pos=[]
            for ids in self.choices:
                col=torch.cat((b.vi[ids],b.non[b.non<b.l])).sort().values
                pos.append(b.pos[:,0,col])
            assert torch.equal(p,torch.stack(pos,dim=1))
            bias=torch.zeros((len(pos),self.cut),dtype=torch.float32,device=dev)
        else:
            if self.ncalls==1:
                suffix=self.after
            else:
                suffix=self.after[:,:,-1:]+(self.ncalls-1)
            assert torch.equal(p,suffix.expand(-1,len(self.rows),-1))
            if self.ncalls==1:
                self.base_bias=self.expected_bias()
            extra=self.after.shape[-1]+self.ncalls-1
            bias=torch.nn.functional.pad(self.base_bias,(0,extra))
        length=bias.shape[1]
        q=p.shape[-1]
        assert mask.dtype==torch.float32
        row=torch.arange(length-q,length,device=dev)
        col=torch.arange(length,device=dev)
        target=bias[:,None,None,:].expand(-1,1,q,-1).masked_fill(col[None,:]>row[:,None],-torch.inf)
        assert torch.equal(mask,target)
        seen=set()
        def check(module,_,keys):
            assert id(module) not in seen and keys['attention_mask'] is mask
            seen.add(id(module))
        layers=self.eng.net.model.language_model.layers
        assert len(layers)==self.depth
        hooks=[z.self_attn.register_forward_pre_hook(check,with_kwargs=True) for z in layers]
        try:
            y=super().call(mask,p,**kw)
        finally:
            for hook in hooks:hook.remove()
        assert len(seen)==self.depth and torch.isfinite(y.logits).all().item()
        self.checked+=len(seen)
        self.ncalls+=1
        return y

    def expected_bias(self):
        # The prefix must include the two page markers and every other nonvisual key.
        b=self.expect
        image={j:t for t,j in enumerate(b.vi.tolist())}
        text=[t for t in b.non.tolist() if t<b.l]
        source=b.vi.tolist()
        rows=[]
        for ix,left,right in self.rows:
            ids=self.choices[ix]
            orig=sorted([source[j] for j in ids]+text)
            n=sum(j<N for j in ids)
            assert 0<n<len(ids) and left+right==384
            def term(v,c):
                return log(v/c) if v else -float('inf')
            values=(term(left,n),term(right,len(ids)-n))
            bias=[0. if j not in image else values[int(image[j]>=384)] for j in orig]
            assert len(bias)==self.cut
            assert self.tags[ix].tolist()==[image.get(j,-1) for j in orig]
            rows.append(bias)
        return torch.tensor(rows,device=self.x.device,dtype=torch.float32)


class Repeats:
    """Keep copies for every support reused within a given reading layout."""
    def __init__(self,firsts):
        from collections import Counter
        self.targets={n:c for n,c in Counter(firsts).items() if c>1}
        self.cache={}
        self.seen=Counter()
        self.answers={}

    def observe(self,bank,counts):
        for j,n in enumerate(counts):
            self.seen[n]+=1
            if n not in self.targets:continue
            now=[p[j] for v in bank.cache.layers for p in (v.keys,v.values)]
            assert len(now)==2*bank.depth
            if n not in self.cache:
                self.cache[n]=[p.clone() for p in now]
            else:
                for x,y in zip(now,self.cache[n],strict=True):
                    assert torch.equal(x,y),('prefix drift',n)

    def end(self):
        assert set(self.cache)==set(self.targets)
        assert all(self.seen[n]==c for n,c in self.targets.items())
        return {str(n):c for n,c in sorted(self.targets.items())}


def once(e,b,ids,recipe,counts,keeper):
    bank=Watched(e,b,ids,recipe)
    if keeper is not None:keeper.observe(bank,counts)
    trace=[]
    def decode():
        answers,check,z=bank.run(b,recipe,CAP,True)
        trace.append(z)
        return answers,check
    output=traced(e,decode)
    check=output['check']
    assert bank.ncalls==check['steps']+1 and bank.checked==bank.depth*bank.ncalls
    assert check['hooks']==bank.depth*check['steps']
    assert check['verified']==2*bank.depth and len(trace)==1
    output.update(checked=bank.checked,kv=bank.persist)
    return output,trace[0]


def measure(e,b,slot,rank,group,smoke,progress,orient):
    k=group['k']
    packs=group['batches']
    run=group['layout']
    physicals=[physical(k,slot,a) for a in packs]
    keeper=Repeats([n for counts,_,_ in physicals for n in counts])
    results=[]
    for actions,(counts,recipe,distinct) in zip(packs,physicals,strict=True):
        progress.begin(orient,group,len(results))
        torch.cuda.synchronize()
        t=perf_counter()
        ids=masks(k,rank,counts)
        y,z=once(e,b,ids,recipe,counts,keeper)
        torch.cuda.synchronize()
        elapsed=perf_counter()-t
        progress.mark('forward',output=y,first=counts,recipe=recipe,distinct=distinct,
                      support=digest(ids),seconds=elapsed)
        assert elapsed>0
        for coord,a in zip(actions,y['answers'],strict=True):
            assert keeper.answers.setdefault(tuple(coord),a)==a
        if run=='nine':
            assert recipe[0]==[0,192,192]
        trial={}
        if smoke:
            # Reverse both physical rows and independent decode rows, including padding.
            n=len(ids)
            rev=[[n-1-i,l,r] for i,l,r in recipe[::-1]]
            progress.mark('reverse-start')
            back,z0=once(e,b,ids[::-1],rev,counts[::-1],None)
            same=torch.equal(z,z0.flip(0))
            progress.mark('reverse',output=back,same_first=same)
            assert y['answers']==back['answers'][::-1] and same
            assert y['check']['active']==back['check']['active'][::-1]
            trial.update(reversed=back)
            if k==N:
                ix=[j for j,(i,l,r) in enumerate(recipe) if counts[i]==l]
                if ix:
                    progress.mark('native-start',indices=ix)
                    inp=b.sparse(ids)
                    plain=e.prefill(inp)[0].float()
                    indices=[recipe[i][0] for i in ix]
                    direct=plain[indices]
                    cos=torch.nn.functional.cosine_similarity(direct,z[ix])
                    progress.mark('cosine',values=[repr(v) for v in cos.tolist()])
                    assert torch.isfinite(cos).all() and cos.min().item()>.99
                    natural=predict(e,inp,CAP)
                    chosen=[natural[j] for j in indices]
                    trial.update(native=ix,cos=cos.tolist(),direct=chosen,
                                 max_abs=(direct-z[ix]).abs().amax(1).tolist(),
                                 top=(direct.argmax(1)==z[ix].argmax(1)).tolist())
                    progress.mark('native',control={k:v for k,v in trial.items() if k!='reversed'})
        progress.mark('accepted')
        results.append(dict(actions=actions,first=counts,recipe=recipe,distinct=distinct,
                            support=digest(ids),output=y,seconds=elapsed,development=trial))
    return dict(k=k,layout=run,repeated=keeper.end(),batches=results)
