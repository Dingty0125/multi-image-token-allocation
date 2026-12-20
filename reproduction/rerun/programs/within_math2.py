"""An exact exchange of probability triples on a fixed balanced set."""
import math
import torch
from within_design import MODES,PLAN,METRICS,CHECKS

BINS=(0.,1.e-6,1.e-5,1.e-4,1.e-3,1.e-2,.05,.1,.25,.5,1.00001)
def redistribute(logits,tags,reverse=False,limits=None):
    # [experiment, head, suffix position, key]. Ordered indexing also aligns the two references.
    if reverse:logits=logits.flip(0)
    assert logits.shape[0]==len(PLAN) and logits.shape[-1]==len(tags) and tags.ndim==1
    split=[logits.masked_fill((tags!=j)[None,None,None,:],-torch.inf) for j in (0,1,-1)]
    a,b,t=[torch.logsumexp(z,-1) for z in split]
    v=torch.logaddexp(a,b)
    vt=torch.stack([v,t],-1).softmax(-1)
    cond=torch.stack([a,b],-1).softmax(-1)
    w=vt[0,...,:1];u=vt[0,...,1:];r=cond[0]
    base=torch.cat((w*r,u),-1)
    targets=[base];calibration=[(logits[0].softmax(-1),0)]
    desired=[torch.zeros_like(w)]
    live=[]
    for j in range(2):
        i=1+len(MODES)*j
        aa=math.log(.25 if j else 1.75);bb=math.log(1.75 if j else .25)
        a1=a[i]+aa;b1=b[i]+bb
        pt=torch.stack([torch.logaddexp(a1,b1),t[i]],-1).softmax(-1)
        w1=pt[...,:1];u1=pt[...,1:]
        r1=torch.stack([a1,b1],-1).softmax(-1)
        prior=torch.cat([w1*r1,u1],-1)
        relative=torch.cat([w*r1,u],-1)
        total=torch.cat([w1*r,u1],-1)
        live_idx=i+3
        cur=torch.stack([a[live_idx]+aa,b[live_idx]+bb],-1).softmax(-1)
        on=torch.cat([vt[live_idx,...,:1]*cur,vt[live_idx,...,1:]],-1)
        live.append((on[...,:2].sum(-1)-vt[live_idx,...,0]).abs().max())
        z=(tags==0).to(logits.dtype)*aa+(tags==1).to(logits.dtype)*bb
        calibration.append(((logits[i]+z).softmax(-1),i))
        dr=w*(r1[...,:1]-r[...,:1]).abs()
        dv=(w1-w).abs()
        d=torch.minimum(dr,dv);e=torch.minimum(dr,u)
        def blend(f):
            return base+torch.where(dr>0,f/dr.clamp_min(torch.finfo(dr.dtype).tiny),0.)*(relative-base)
        left=blend(d)
        right=base+torch.where(dv>0,d/dv.clamp_min(torch.finfo(dv.dtype).tiny),0.)*(total-base)
        large=blend(e)
        add=torch.cat([(w+e)*r,u-e],-1)
        targets.extend([prior,relative,total,on,left,right,large,add])
        desired.extend([(prior-base).abs().sum(-1,keepdim=True)*.5,dr,dv,
                        (on-base).abs().sum(-1,keepdim=True)*.5,d,d,e,e])
    goal=torch.stack(targets).clamp_min(0.)
    desired=torch.stack(desired)[...,0]
    probs=split[0].softmax(-1)*goal[...,0:1]
    for k in (1,2):probs.addcmul_(split[k].softmax(-1),goal[...,k:k+1])
    actual=torch.stack([probs.masked_fill((tags!=j)[None,None,None,:],0.).sum(-1) for j in (0,1,-1)],-1)
    measured=(actual-actual[:1]).abs().sum(-1)*.5
    tv=(goal-goal[:1]).abs().sum(-1)*.5
    dv=goal[...,:2].sum(-1)-goal[0,...,:2].sum(-1)
    # Compare the actual achieved movements, independently of the prescribed scalars.
    du=(measured[5::8]-measured[6::8]).abs().max()
    fg=(measured[7::8]-measured[8::8]).abs().max()
    errors=torch.stack([(goal.sum(-1)-1).abs().max(),(-torch.stack(targets).min()).clamp_min(0.),
       torch.maximum((goal-actual).abs().max(),(measured-desired).abs().max()),
       torch.stack([(probs[i]-v0).abs().max() for v0,i in calibration]).max(),
       probs.triu(logits.shape[-1]-logits.shape[-2]+1).abs().max(),du,fg,torch.stack(live).max()])
    # B's exact zero change and conditional counts are measured relative to the same fixed B row.
    stats=torch.stack((tv,goal[...,0]-base[...,0],dv,goal[...,0],goal[...,:2].sum(-1),
           desired,measured,(desired==0).to(tv.dtype),(dv>1.e-7).to(tv.dtype),(dv< -1.e-7).to(tv.dtype)),-1)
    assert len(errors)==len(CHECKS) and stats.shape[-1]==len(METRICS)
    diag=torch.stack((stats.mean((1,2)),stats[:,:,-1].mean(1)),1)
    result=(probs.flip(0) if reverse else probs),errors,diag
    if limits is None:return result
    # Unscaled counts of all head/query prescribed three-group movements. Right endpoints inclusive.
    cdf=desired[...,None]<=limits[None,None,None,:]
    counts=torch.stack((cdf.sum((1,2)),cdf[:,:,-1].sum(1)),1)
    return result+(counts,)


