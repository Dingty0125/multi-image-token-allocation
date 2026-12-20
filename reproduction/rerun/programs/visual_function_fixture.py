"""Analytic and end-of-generation tests independent of the pretrained checkpoints."""
import json
import math
import torch
from visual_function_design import layout,report_keys
from visual_function_attention import mixture,reference64
from visual_function_reader import history_ids,feed_tokens


def exercise(n,permuted):
    # Vary the receiver length while the reference attempts to stop on its first step.
    d=layout(n,permuted)
    rows=d['rows']
    keys=report_keys()
    assert len(rows)==50 and len(keys)==32
    assert {v['name'] for v in rows if v['feed']==v['name']}==set(keys)
    for p in rows:
        arm=p['arm']
        wide=p['k']==n
        target=int(p['name'][2]) if arm!='B' else 0
        assert p['mask']==(1+target if arm in 'CO' else 0)
        ref=rows[d['source'][d['ids'][p['name']]]]
        if '_' in p['name'] and not p['name'].startswith('R'):
            assert ref['arm']=='B' and ref['name']=='R'+p['name']
            assert ref['k']==(n//4 if p['name'][-1]=='L' else n)
            assert ref['feed']==p['name'] and p['feed']==p['name']
        x=n if wide else n//4
        kept=x*7//8 if arm in 'CO' else x//2
        a,b=p['m'][::1-2*target]
        hand={'B':(1,1),'M':(7/4,1/4),'C':(4/7,4),'O':(1,1)}
        assert (a/kept,b/(x-kept))==tuple(z*(1 if wide else 4) for z in hand[arm])
    expected={}
    for j,key in enumerate(keys):
        expected[key]=[10+j]*(24 if j==0 else 23 if j==1 else 1+(j%8))
        if j:expected[key].append(2)
    live=[True]*len(rows)
    hist=[[] for _ in rows]
    for t in range(24):
        raw=torch.tensor([[2] if r['name'].startswith('R') or not live[j]
                          else [expected[r['name']][t]] for j,r in enumerate(rows)])
        y=feed_tokens(raw,torch.tensor(d['feed'])).flatten().tolist()
        for j,row in enumerate(rows):
            if live[j]:
                v=y[j];hist[j].append(v)
                if v==2:live[j]=False
            assert hist[j]==expected[row['feed']][:t+1]
        same=history_ids(d,hist,live)
        for i,j in enumerate(same):
            assert hist[i]==hist[j]
            assert rows[d['source'][i]]['k']==rows[d['source'][j]]['k']
    assert sum(live)>=1
    assert expected[keys[1]][-1]==2 and len(expected[keys[1]])==24
    assert expected[keys[0]][-1]!=2 and len(expected[keys[0]])==24


def test_distribution(device):
    g=torch.Generator(device='cpu').manual_seed(261218)
    worst=[0.0]*4
    for q in (1,7):
        x=torch.randn((6,3,q,33),generator=g)
        source=torch.tensor([0,0,2,2,0,2])
        vis=torch.zeros(6,33,dtype=torch.bool)
        vals=torch.randn((6,3,33,4),generator=g)
        for i in range(6):
            width=6 if i%2 else 17
            begin=2
            vis[i,begin:begin+width]=True
            x[i,:,:,begin+width+1:25]=-math.inf
            for k in range(q):
                x[i,:,k,33-q+k+1:]=-math.inf
            x[i,0] *= 50.
            x[i,1,:,begin:begin+width] += 120. if i%2 else -120.
            x[i,2]+=2500.
        pred,ordinary,goal=mixture(x.to(device),vis.to(device),source.to(device))
        actual=(pred@vals.to(device)).cpu().double()
        pred,ordinary,goal=(t.cpu().double() for t in (pred,ordinary,goal))
        for i in range(6):
            j=int(source[i])
            target=x[j].double().softmax(-1)
            out=torch.zeros_like(pred[i])
            for v in (True,False):
                idx=torch.where(vis[i]==v)[0]
                gidx=torch.where(vis[j]==v)[0]
                desired=target.index_select(-1,gidx).sum(-1,keepdim=True)
                z=x[i].double().index_select(-1,idx).softmax(-1)
                out[:,:,idx]=z*desired
                worst[0]=max(worst[0],(goal[i,...,0 if v else 1]-desired[...,0]).abs().max().item())
            worst[1]=max(worst[1],(pred[i]-out).abs().max().item())
            worst[2]=max(worst[2],(actual[i]-out@vals[i].double()).abs().max().item())
            if i==j:worst[3]=max(worst[3],(pred[i]-x[i].double().softmax(-1)).abs().max().item())
        assert pred[torch.isneginf(x)].abs().max()==0
        assert torch.isfinite(pred).all() and torch.isfinite(ordinary).all() and torch.isfinite(goal).all()
    assert max(worst)<5e-6,worst
    return worst


def stopped_rows(device):
    x=torch.arange(30,device=device,dtype=torch.float32).reshape(2,1,3,5)/10
    v=torch.arange(20,device=device,dtype=torch.float32).reshape(2,1,5,2)/9
    m=torch.tensor([[False,True,True,False,False],[True,False,False,True,False]],device=device)
    donor=torch.tensor([0,1],device=device)
    live=torch.tensor([True,False],device=device)
    p=mixture(x,m,donor)[0]
    first=reference64(x,v,m,donor,p,p@v,live)
    fake=p@v
    fake[1]*=100.
    changed=p.clone()
    changed[1]=1.
    assert torch.equal(first,reference64(x,v,m,donor,changed,fake,live))
    different=reference64(x,v,m,donor,changed,fake,~live)
    assert different[0]>.1 and different[1]>1. and different[2]>1.
    fake[1]=math.nan
    changed[1]=math.nan
    assert torch.equal(first,reference64(x,v,m,donor,changed,fake,live))
    assert not torch.isfinite(reference64(x,v,m,donor,changed,fake,~live)).all()
    return True


def run(device='cpu'):
    for flag in (False,True):
        exercise(384,flag);exercise(768,flag)
    return dict(layouts=2,stops=stopped_rows(device),errors=test_distribution(device))

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run()))

