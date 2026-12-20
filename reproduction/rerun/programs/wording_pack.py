"""Immutable balanced prefill, nine alternative commands and eleven relative weights."""
from chart_vision import vision
from cord_pack import bits
from retained_bank import Bank,run_verified
from wording_design import asks,recipe,TYPES
from polar_design3 import base,layout,quota
from one_gallery import One
from bundle_pack import predict
from hashlib import sha256
import torch

def run(e,src,payload,parent,primary,smoke,conflict):
    imgs,items=payload
    h,w=layout(src)
    enc=[vision(e,img,smoke) for img in imgs]
    values=[v[0] for v in enc]
    assert [bits(v) for v in values]==parent['value']
    assert [v[1].tolist() for v in enc]==parent['weights']
    assert primary['uids']==parent['uids']==[r['uid'] for r in items]
    question=base(src,items)
    instructions=asks(question)
    assert len(instructions)==len(set(s for k,d,s in instructions))==9
    out=[]
    for flip in (0,1):
        step=1-2*flip;now=torch.cat(values[::step])
        ids=quota(primary['weights'][::step])[4]
        rows=[];bank=None
        for style,d,cmd in instructions:
            b=One(e,now,h,w,cmd,imgs[::step],smoke)
            if bank is None:bank=Bank(e,b,[ids])
            y,c,z=run_verified(bank,b,recipe(),24,smoke,conflict)
            checks=dict()
            if smoke:
                ordinary=b.sparse([ids])
                xx=e.prefill(ordinary)[0].float()
                a=z[:1]
                sim=float(torch.nn.functional.cosine_similarity(a,xx))
                assert sim>.99
                checks.update(cos=sim,top=bool(a.argmax()==xx.argmax()),
                            max_abs=float((xx-a).abs().max()),answer=predict(e,ordinary,24)[0])
            rows.append(dict(style=style,slot=d,sha=sha256(cmd.encode()).hexdigest(),user=b.user,
                    ids_sha=bits(b.ids),pack=b.checks,answers=y,check=c,reference=checks))
        assert len(rows)==9
        out.append(dict(flip=flip,kv=bank.persist,ids=ids,reads=rows))
        del bank
    return dict(visual=parent['value'],orders=out)
