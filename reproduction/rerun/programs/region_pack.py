"""Transport the same 18 local embeddings between registered sites and equally shaped controls."""
from chart_vision import vision
from polar_design3 import request,layout
from one_gallery import One
from cord_pack import bits
from retained_bank import Bank,run_verified
from region_design import schedule,locate,permute
import torch

def transform(parts,stats,group):
    ids=list(range(768))
    if group!='original':
        assert group in ('swap0','swap1')
        j=int(group[-1])
        ids[j*384:(j+1)*384]=[j*384+k for k in permute(stats[j])]
    v=torch.cat(parts)
    u=v[torch.tensor(ids,device=v.device)]
    assert torch.equal(u[torch.tensor(ids,device=v.device)],v)
    return u,ids

def validate(arm,stats,ids,group):
    for side,n,mode,weight,i in arm['cases']:
        row=arm['formula'][i][0]
        dest=arm['ids'][row]
        orig=[ids[k] for k in dest]
        assert len(set(orig))==288
        assert all(a//384==b//384 for a,b in zip(orig,dest,strict=True))
        assert sum(a//384==side for a in dest)==n
        assert arm['formula'][i][side+1]==weight
        if group=='original':assert dest==orig
        else:
            assert group=='swap'+str(side) and mode in ('EP','PE')
            x=[(a%384,b%384) for a,b in zip(orig,dest) if a!=b]
            target=list(zip(stats[side][mode[0]],stats[side][mode[1]],strict=True))
            assert sorted(x)==sorted(target)

def run(e,dataset,payload,parent,smoke,conflict,limit=24):
    imgs,items,loc=payload
    h,w=layout(dataset)
    assert dataset=='cord' and parent['uids']==[r['uid'] for r in items]
    assert len(loc)==2 and all(r['size']==list(reversed(t['hw'])) for r,t in zip(loc,items,strict=True))
    enc=[vision(e,x,smoke) for x in imgs]
    parts=[v[0] for v in enc]
    weights=[v[1].tolist() for v in enc]
    assert weights==parent['weights'] and [bits(x) for x in parts]==parent['value']
    regions=list(map(locate,loc))
    orders=[]
    for flip in (0,1):
        t=1-2*flip
        stats=regions[::t];plan=schedule(stats,weights[::t])
        texts=[request('cord',items,i//2,i%2) for i in range(4)]
        refs=parent['orders'][flip]['prompts']
        variants={}
        for group,arm in plan.items():
            visuals,ids=transform(parts[::t],stats,group)
            validate(arm,stats,ids,group)
            batches=[One(e,visuals,h,w,q,imgs[::t],smoke) for q in texts]
            for b,prev in zip(batches,refs,strict=True):
                assert b.user==prev['user']
                assert all(b.checks[f]==prev['pack'][f] for f in ('pos_sha','text_sha','start','end','full_len'))
            bank=Bank(e,batches[0],arm['ids'])
            answers=[]
            for b in batches:
                y,c,z=run_verified(bank,b,arm['formula'],limit,smoke,conflict)
                if smoke:
                    # Compare the unweighted-144/144 rows on the original and swapped assemblies.
                    anchor=[(r,j) for j,(r,m,n) in enumerate(arm['formula']) if m==144 and
                           sum(v<384 for v in arm['ids'][r])==144]
                    assert anchor
                    u=e.prefill(b.sparse([arm['ids'][r] for r,j in anchor]))[0].float()
                    v=z[[j for r,j in anchor]]
                    c.update(cos=torch.nn.functional.cosine_similarity(u,v).tolist(),top=(u.argmax(1)==v.argmax(1)).tolist())
                    assert min(c['cos'])>.99
                answers.append(dict(user=b.user,pack=b.checks,answers=y,check=c))
            variants[group]=dict(plan=arm,feature_map=ids,feature_sha=bits(visuals),kv=bank.persist,requests=answers)
            del bank
        orders.append(dict(flip=flip,variants=variants))
    return dict(visual=parent['value'],orders=orders,locations=loc,regions=regions)
