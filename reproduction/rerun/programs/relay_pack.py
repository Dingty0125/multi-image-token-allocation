"""Independent per-image relevance tests and common choices sent to the ordinal reader."""
from bundle_pack import predict
from cord_pack import bits
from chart_vision import vision
from query_page import binary
from relay_design import commands
from polar_design3 import layout,quota,plans
from one_gallery import One
import torch

def read(eng,now,h,w,text,images,smoke,masks):
    b=One(eng,now,h,w,text,images,smoke)
    whole=predict(eng,(b.x,b.pos),24)[0]
    y=b.decode(masks)
    if smoke:
        back=b.decode(masks[::-1])[::-1]
        assert y==back
    return dict(user=b.user,pack=b.checks,dense=whole,answers=y)
def run(eng,images,source,rows,parent,smoke):
    h,w=layout(source)
    enc=[vision(eng,img,smoke) for img in images]
    vv=[v[0] for v in enc]
    weights=[v[1].tolist() for v in enc]
    assert weights==parent['weights'] and [bits(v) for v in vv]==parent['value']
    hints,policy=commands(source,rows)
    out=[]
    for flip,display in enumerate(parent['orders']):
        assert display['flip']==flip
        t=1-2*flip
        vals=torch.cat(vv[::t])
        plan=plans(w,weights[::t],parent['div'][::t])
        masks=quota(weights[::t])
        assert [masks[0],masks[4],masks[8]]==[plan['early'][1],plan['split'],plan['early'][0]]
        signals=[[binary(eng,vals,plan['preview'],h,w,question) for question in variants] for variants in policy]
        result=[read(eng,vals,h,w,p,images[::t],smoke,masks) for p in hints]
        out.append(dict(flip=flip,hints=result,signals=signals))
    return dict(orders=out,visual=[bits(v) for v in vv],hints=hints,commands=policy)
