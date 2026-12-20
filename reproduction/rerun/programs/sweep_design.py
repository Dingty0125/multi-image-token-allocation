"""Resolve the oracle gap on a complete integer domain using only required observations."""
from polar_design3 import score,R,quota
ROUTE=('early1','mix1','mix2','mix3','split','mix5','mix6','mix7','early0')
TARGET=(0,1,1,0)
K=288
ANCHORS=tuple(range(0,K+1,36))
GROUP=((0,3),(1,2))
def all_masks(weights):
    assert len(weights)==2 and all(len(z)==R for z in weights)
    order=[[j*R+i for i in sorted(range(R),key=lambda u:(-row[u],u))] for j,row in enumerate(weights)]
    A,B=order
    masks=[sorted(A[:t]+B[:K-t]) for t in range(K+1)]
    assert all(len(mask)==len(set(mask))==K for mask in masks)
    assert masks[::36]==quota(weights)
    return masks

def outcome(sets):
    active=sum(bool(x) for x in sets)
    unions=[set().union(*(sets[j] for j in side)) for side in GROUP]
    if active==4:
        d=max(min(unions[0])-max(unions[1]),min(unions[1])-max(unions[0]),0)
        sign=int(min(unions[0])>max(unions[1]))-int(min(unions[1])>max(unions[0]))
    else:d=sign=0
    return dict(active=active,distance=d,sign=sign,free=active/4,add=(active-int(d>0))/4,gap=int(d>0)/4)

def step(obs,flip,cap=8,k=K):
    assert len(obs)==4 and cap>=1
    good=[{t for t,z in row.items() if z} for row in obs]
    # For an empty row, start close to the intended endpoint; it must eventually be read in full or recovered.
    for j in range(4):
        if not good[j] and len(obs[j])<k+1:
            domain=range(k,-1,-1) if TARGET[j]==flip else range(k+1)
            return ('seek',j,[t for t in domain if t not in obs[j]][:cap])
    v=outcome(good)
    if v['gap']==0:return ('done',v)
    high,low=GROUP if v['sign']==1 else GROUP[::-1]
    h=min(min(good[j]) for j in high)
    l=max(max(good[j]) for j in low)
    assert h>l
    for stage,block,search in [('left',high,range(h)),('right',low,range(k,l,-1))]:
        opts=[([t for t in search if t not in obs[j]],j) for j in block]
        opts=[z for z in opts if z[0]]
        if opts:
            vals,j=min(opts,key=lambda r:r[0][0] if stage=='left' else -r[0][0])
            return (stage,j,vals[:cap])
    return ('done',v)

def certify(obs,k=K):
    # The two extremes certify every completion: empty rows need to be fully queried,
    # adding successes can only shrink a strict separation once all four rows are active.
    for row in obs:
        assert set(row)<=set(range(k+1)) and set(row.values())<={0,1}
        if not any(row.values()):assert len(row)==k+1
    lo=outcome([{t for t,g in row.items() if g} for row in obs])
    hi=outcome([{t for t in range(k+1) if row.get(t,1)} for row in obs])
    assert lo==hi
    return lo

def stored(display,mode):
    if mode=='full':
        return [{t:p['answers'][s] for t,s in zip(ANCHORS,ROUTE,strict=True)} for p in display['prompts']]
    assert mode=='removed'
    return [dict(zip(ANCHORS,display['removed']['answers'],strict=True))]

def run_one(src,rows,display,mode,read_batch,smoke=False):
    flip=display['flip']
    known=stored(display,mode)
    obs=[{} for _ in range(4)]
    shared=mode=='removed'
    def observe(row,t,a):
        for j in (range(4) if shared else (row,)):
            val=score(src,a['pred'],rows[TARGET[j]])['correct']
            assert obs[j].setdefault(t,val)==val
    for row,bank in enumerate(known):
        for t,a in bank.items():observe(row,t,a)
    partial=outcome([{t for t,g in row.items() if g} for row in obs])
    batches=[]
    while True:
        op=step(obs,flip)
        if op[0]=='done':
            assert op[1]==certify(obs)
            return dict(coarse=partial,answer=op[1],batches=batches,decisions=sum(map(len,known)))
        stage,j,new=op
        physical=0 if shared else j
        bank=known[physical]
        assert 0<len(new)<=8 and all(t not in bank for t in new)
        repeat=ANCHORS[len(batches)%9]
        idx=new+[repeat]*(9-len(new))
        ans=read_batch(physical,idx)
        assert len(ans)==9
        for t,a in zip(idx,ans,strict=True):
            assert bank.setdefault(t,a)==a
            observe(physical,t,a)
        batches.append(dict(stage=stage,j=j,idx=idx,answers=ans))
        if smoke and len(batches)==2:return dict(coarse=partial,answer=None,batches=batches,decisions=sum(map(len,known)))
