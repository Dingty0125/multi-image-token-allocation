"""Separate device measurement and development-only controls at both physical lengths."""
from time import perf_counter
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from contextlib import nullcontext
from tail_design import CAP,MODES,full,compact,native,digest
from tail_reader import (Embeddings,Guard,generate,reduce_cache,graft,reorder,
                         tensors,require)
from neighbor_reader import traced


def plan_args(plans):
    rows=[]
    for plan in plans:
        table=full(plan['d'])
        actions=[t['action'] for t in table]
        enabled=[plan['core'] if t['core'] else plan['physical'][t['action'][0]]['keep'] for t in table]
        rows.append((actions,enabled))
    return rows+[([t['action'] for t in compact()],None)]


def build(b,plans,reverse=False):
    step=-1 if reverse else 1
    cores=[q['core'] for q in plans]
    ref=Guard(b,cores[::step])
    if reverse:ref=reorder(ref,[1,0])
    physical=[]
    picked=[]
    proof=[]
    for d,plan in enumerate(plans):
        assert plan['d']==d
        t=Embeddings(b,plan['physical'][::step])
        bank=Guard(t,t.choices)
        if reverse:bank=reorder(bank,list(reversed(range(8))))
        z,p=reduce_cache(bank,[0,1],ref,d)
        picked.append(z)
        proof.append(dict(gather=p,features=t.proof,layout=digest(plan),kv=bank.persist))
        physical.append(bank)
    require([(a[0]==c[0]).all() for a,c in zip(*map(tensors,physical),strict=True)])
    combined,count=graft(ref,picked)
    meta=dict(orientations=proof,physical_kv=ref.persist,compact_kv=combined.persist,
              exchange=count,checks=sum(w.checks for w in [ref,*physical]),
              common=2*ref.depth)
    return physical+[combined],ref,meta


def inputs(b,plans):
    return [Embeddings(b,q['physical']) for q in plans]+[b]


def measured(bases,plans,progress):
    banks,ref,meta=build(bases[0],plans)
    # Verify branch immutability after all prompts as well as per decode in Bank.
    saved=[[z.clone() for z in tensors(v)] for v in banks+[ref]]
    args=plan_args(plans)
    answers=[]
    for j,b in enumerate(bases):
        row=[]
        for a,(bank,x,(actions,access)) in enumerate(zip(banks,inputs(b,plans),args,strict=True)):
            progress('before',j=j,batch=a)
            out,z=generate(bank,x,actions,access)
            row.append(out)
            progress('after',j=j,batch=a,output=out)
        assert row[0]['answers'][0]==row[1]['answers'][0]
        answers.append(row)
    keep=[(v==u).all() for bank,initial in zip(banks+[ref],saved,strict=True)
          for v,u in zip(tensors(bank),initial,strict=True)]
    require(keep)
    meta['immutable']=len(keep)
    return dict(k=plans[0]['k'],meta=meta,answers=answers)


def evidence(a,b):
    assert a.shape==b.shape and a.ndim==2
    cos=torch.nn.functional.cosine_similarity(a,b)
    assert torch.isfinite(cos).all()
    return dict(cos=cos.tolist(),top=(a.argmax(1)==b.argmax(1)).tolist(),
                max_abs=(a-b).abs().amax(1).tolist())


def direct(bank,b,progress):
    # Each sum equals the number of active keys on its own image. The log bias vanishes.
    plain=native(bank.choices)
    split,y=generate(bank,b,plain)
    packed=b.sparse(bank.choices)
    out=dict(split=split)
    for name in ('math','default'):
        logits=[]
        def baseline():
            state=b.eng.prefill(packed)
            logits.append(state[0].float())
            seq=b.eng.decode(state,CAP)
            return b.eng.unpack(seq),dict(width=len(plain),length=packed[0].shape[1])
        with (sdpa_kernel(SDPBackend.MATH) if name=='math' else nullcontext()):
            result=traced(b.eng,baseline)
        assert len(logits)==1
        diag=evidence(logits[0],y)
        out[name]=dict(output=result,**diag)
        progress('direct',backend=name,result=out[name],split=split)
        if name=='math':assert min(diag['cos'])>.99
    return out


def development(b,plans,wanted,singles,progress):
    """First prompt on both display orders, plus one full single-row suffix check per K."""
    banks,ref,metadata=build(b,plans)
    assert wanted['meta']==dict(**metadata,immutable=8*ref.depth)
    mirror,other,_=build(b,plans,True)
    tests=[]
    for bank,back in zip(banks+[ref],mirror+[other],strict=True):
        assert bank.choices==back.choices and bank.cut==back.cut
        assert torch.equal(bank.x,back.x) and torch.equal(bank.p,back.p)
        tests.extend([(u==v).all() for u,v in zip(tensors(bank),tensors(back),strict=True)])
    require(tests)
    del mirror,other
    # Reassemble each of two intact archives twice. No change of either block is allowed.
    same=[]
    for d in MODES:
        row=tensors(banks[2])
        same.append([v[5*d:5*d+1].expand(2,-1,-1,-1) for v in row])
    combined,_=graft(ref,same)
    equal=[]
    for v,u in zip(tensors(combined),tensors(banks[2]),strict=True):
        for d in MODES:
            equal.append((v[5*d:5*d+4]==u[5*d]).all())
            equal.append((v[5*d+4]==u[5*d+4]).all())
    require(equal)
    del combined,same
    args=plan_args(plans)
    checks=[]
    views=inputs(b,plans)
    for j,(bank,x,(acts,seen)) in enumerate(zip(banks,views,args,strict=True)):
        y,a=generate(bank,x,acts,seen)
        assert y==wanted['answers'][0][j]
        z,t=generate(bank,x,acts[::-1],None if seen is None else seen[::-1])
        progress('reversal',batch=j,output=z)
        assert torch.equal(a,t.flip(0)) and z['answers'][::-1]==y['answers']
        assert z['check']==dict(y['check'],active=y['check']['active'][::-1])
        individual=[]
        if singles:
            for i,action in enumerate(acts):
                out,g=generate(bank,x,[action],None if seen is None else [seen[i]])
                trial=dict(output=out,**evidence(g,a[i:i+1]))
                progress('individual',batch=j,i=i,result=trial)
                individual.append(trial)
        checks.append(dict(reverse=z,single=individual))
    native_checks=[direct(bank,x,progress) for bank,x in zip(banks[:2]+[ref],views,strict=True)]
    return dict(k=plans[0]['k'],prefix_reverse=len(tests),reassembly=len(equal),
                controls=checks,native=native_checks)
