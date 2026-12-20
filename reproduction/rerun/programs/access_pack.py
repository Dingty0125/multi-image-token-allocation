"""Hard controls and direct visibility on three widths. All weights share the same corresponding prefix."""
from chart_vision import vision
from polar_design3 import quota,request,layout
from cord_pack import bits
from one_gallery import One
from access_design import plan,WHICH
from retained_bank import Bank,run_verified
from bundle_pack import predict
import torch

def one(cache,b,group,k,smoke,fail,limit=24):
    choices=group['ids']
    y,s,z=run_verified(cache,b,group['formula'],limit,smoke,fail,group['active'])
    entry=dict(answers=y,check=s)
    if k!='full':
        p=b.sparse(choices)
        entry.update(ordinary=predict(b.eng,p,limit))
        if smoke:
            u=b.eng.prefill(p)[0].float()
            anchors=[j for j,(r,m,n) in enumerate(group['formula']) if
                 m==sum(v<384 for v in choices[r]) and m+n==len(choices[r])]
            assert [group['formula'][j][0] for j in anchors]==list(range(len(choices)))
            v=z[anchors]
    elif smoke:
        u=b.eng.prefill((b.x,b.pos))[0].float()
        v=cache.run(b,[(0,384,384)],limit=1,smoke=True)[2]
    if smoke:
        s.update(cos=torch.nn.functional.cosine_similarity(u,v).tolist(),
                 top=(u.argmax(1)==v.argmax(1)).tolist(),max_abs=(u-v).abs().amax(1).tolist())
        assert min(s['cos'])>.99
    return entry

def run(eng,dataset,payload,parent,smoke,conflict):
    imgs,items=payload
    h,w=layout(dataset)
    assert h*w==384 and parent['uids']==[r['uid'] for r in items]
    enc=[vision(eng,x,smoke) for x in imgs]
    weights=[a[1].tolist() for a in enc]
    parts=[v[0] for v in enc]
    assert weights==parent['weights'] and [bits(v) for v in parts]==parent['value']
    orders=[]
    for flip in (0,1):
        t=1-2*flip
        vv=torch.cat(parts[::t])
        plans=plan(weights[::t])
        q=quota(weights[::t])
        assert plans['grid']['ids']==[q[j] for j in (1,4,7,8,0)]
        prompts=[One(eng,vv,h,w,request(dataset,items,i//2,i%2),imgs[::t],smoke) for i in range(4)]
        for b,old in zip(prompts,parent['orders'][flip]['prompts'],strict=True):
            assert b.user==old['user']
            assert all(b.checks[f]==old['pack'][f] for f in ('pos_sha','text_sha','start','end','full_len'))
        outputs={}
        for k in WHICH:
            group=plans[k]
            bank=Bank(eng,prompts[0],group['ids'])
            cases=[one(bank,b,group,k,smoke,conflict) for b in prompts]
            outputs[k]=dict(questions=cases,kv=bank.persist)
            del bank
        orders.append(dict(flip=flip,plan=plans,outputs=outputs,requests=[dict(user=b.user,pack=b.checks) for b in prompts]))
    return dict(visual=parent['value'],orders=orders)
