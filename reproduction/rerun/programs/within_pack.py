"""All four original requests share a single 144 + 144 image prefix in each display."""
import torch
from polar_design3 import quota,request,layout
from chart_vision import vision
from one_gallery import One
from retained_bank import Bank
from cord_pack import bits
from share_check import compare
from within_reader2 import decode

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
        core=quota(weights[::t])[4]
        assert sum(v<384 for v in core)==144 and len(core)==288
        group=[];bank=None
        for i,old in enumerate(parent['orders'][flip]['prompts']):
            q=request(dataset,items,i//2,i%2)
            b=One(eng,vv,h,w,q,imgs[::t],smoke)
            assert b.user==old['user']
            assert all(b.checks[f]==old['pack'][f] for f in ('pos_sha','text_sha','start','end','full_len'))
            if bank is None:bank=Bank(eng,b,[core])
            y,c,z=decode(bank,b)
            if smoke:
                a,d,wgt=decode(bank,b,True)
                ok,err=compare(c,d)
                if a!=y or not ok or not torch.equal(wgt,z):
                    conflict(dict(order=flip,prompt=i,peak=float((z-wgt).abs().max()),changes=err,left=y,right=a))
                    raise ValueError('batch order sensitivity')
                x=eng.prefill(b.sparse([core]))[0][0].float()
                sim=float(torch.nn.functional.cosine_similarity(x,z[0],dim=0))
                assert sim>.99
                c.update(reverse=err,cosine=sim,same_top=int(x.argmax()==z[0].argmax()))
            group.append(dict(user=b.user,pack=b.checks,answers=y,check=c))
        assert len(group)==4
        orders.append(dict(flip=flip,core=core,requests=group,kv=bank.persist))
        del bank
    return dict(visual=parent['value'],orders=orders)
