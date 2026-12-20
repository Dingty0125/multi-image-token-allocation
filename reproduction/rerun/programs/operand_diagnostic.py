"""Operand-preserving comparison of one-piece and split BF16 linear maps."""
from contextlib import contextmanager
import torch
from torch.nn import functional as F

def reduced():
    v=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    if type(v) is not bool:raise TypeError('a versioned boolean flag is required')
    return v


@contextmanager
def reduction(value):
    assert type(value) is bool
    prior=reduced()
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=value
        assert reduced()==value
        yield
        assert reduced()==value
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=prior
        assert reduced()==prior


def compare(a,b):
    assert a.shape==b.shape and a.ndim==2
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    cos=F.cosine_similarity(a.float(),b.float())
    first=(a.argmax(1)==b.argmax(1))
    x,y=a.double(),b.double()
    dx=x.mean(-1,keepdim=True)
    dy=y.mean(-1,keepdim=True)
    centered=F.cosine_similarity(x-dx,y-dy)
    tv=(x.softmax(-1)-y.softmax(-1)).abs().sum(-1)/2
    delta=x-y
    u=[cos,centered,first.double(),tv,delta.abs().amax(-1),delta.mean(-1),
       delta.std(-1,correction=0),dx[:,0],dy[:,0],x.std(-1,correction=0),y.std(-1,correction=0)]
    seq=torch.stack(u,dim=1).tolist()
    return [dict(zip(('cos','centered','top','tv','max_abs','mean_difference',
                      'sd_difference','mean_left','mean_right','sd_left','sd_right'),v,strict=True)) for v in seq]


def layout(x):
    return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype))


def freeze(x):
    return x.detach().to('cpu',copy=True)


class Capture:
    """Preserve matrix operands on CPU. No operator is changed in the measured forwards."""
    def __init__(self,slot):
        self.slot=slot
        self.parts={}

    @contextmanager
    def observe(self,e,part):
        layers=e.net.model.language_model.layers
        hooks=[]
        group={}
        assert part in ('whole','prefix','suffix') and part not in self.parts
        def install(name):
            def observe(module,args,y):
                x=args[0]
                assert x.ndim==3 and x.dtype==torch.bfloat16 and x.is_contiguous()
                assert name not in group
                group[name]=(module,freeze(x),freeze(y[self.slot]),layout(x))
            return observe
        def boundary(j):
            def seen(module,args,kwargs):
                x=args[0] if args else kwargs['hidden_states']
                group['input.'+str(j)]=(None,freeze(x[self.slot]),None,layout(x))
            return seen
        try:
            for j,layer in enumerate(layers):
                hooks.append(layer.register_forward_pre_hook(boundary(j),with_kwargs=True))
                for name,module in layer.named_modules():
                    if isinstance(module,torch.nn.Linear):
                        hooks.append(module.register_forward_hook(install(str(j)+'.'+name)))
            yield
            assert len(hooks)==len(group)==8*len(layers)
            self.parts[part]=group
        finally:
            for h in hooks:h.remove()

    def replay(self,records,equal):
        """Average over all aligned, initially equal input vectors, including unchanged outputs."""
        assert reduced() and not torch.backends.cuda.matmul.allow_tf32
        x=[]
        out=[]
        layer=records[0][0]
        for op,inp,y,state in records:
            assert op is layer and layout(inp)==state
            operand=inp.to(layer.weight.device)
            assert layout(operand)==state and operand.is_contiguous()
            x.append(operand)
            out.append(y.to(operand.device))
        slot=self.slot
        mask=equal.to(x[0].device)
        target=x[0][slot][mask]
        assert len(target)>0 and torch.equal(target,torch.cat([z[slot] for z in x[1:]],0)[mask])
        def pair():
            result=[F.linear(v,layer.weight,layer.bias)[slot] for v in x]
            return result, [result[0][mask],torch.cat(result[1:],0)[mask]]
        original,permitted=pair()
        replay=[torch.equal(a,b) for a,b in zip(original,out,strict=True)]
        assert all(replay)
        with reduction(False):
            _,protected=pair()
        assert reduced()
        fp32=F.linear(target.float(),layer.weight.float(),None if layer.bias is None else layer.bias.float())
        assert torch.isfinite(fp32).all()
        def summarize(values):
            a,b=[z.float() for z in values]
            n=a.numel()
            assert a.shape==b.shape==fp32.shape
            delta=(a-b).abs().double().sum().item()
            errors=[(z.double()-fp32.double()).abs().sum().item() for z in (a,b)]
            return dict(n=n,count=(a!=b).sum().item(),l1=delta,gap=delta/n,
                        l1_fp32=errors,error=sum(errors)/(2*n))
        before,after=map(summarize,(permitted,protected))
        return dict(rows=len(target),operands=[v[3] for v in records],verified=replay,
                    original=before,protected=after,restored=reduced(),
                    reduced_gap=after['gap']<before['gap'],nonincreasing_error=after['error']<=before['error'])

    def report(self):
        whole,left,right=[self.parts[z] for z in ('whole','prefix','suffix')]
        assert list(left)==list(right)==list(whole)
        records=[]
        selected=None
        for name,cell in whole.items():
            f,p,q=cell,left[name],right[name]
            is_layer=f[0] is None
            def take(z):return z[1] if is_layer else z[1][self.slot]
            u,v,w=map(take,(f,p,q))
            n=len(v)
            equal=(u==torch.cat([v,w],0)).all(1)
            if is_layer:changed=~equal
            else:changed=(f[2]!=torch.cat([p[2],q[2]],0)).any(1)
            def counts(section):
                return [int(t[section].sum()) for t in (~equal,changed,equal&changed)]
            item=dict(name=name,prefix=counts(slice(n)),suffix=counts(slice(n,None)))
            records.append(item)
            if selected is None and (changed&equal).any():
                assert not is_layer
                selected=dict(name=name,positions=equal.nonzero().flatten().tolist(),
                              **self.replay((f,p,q),equal))
        self.parts.clear()
        return dict(records=records,selected=selected)
