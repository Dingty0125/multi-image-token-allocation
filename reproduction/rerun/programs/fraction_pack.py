"""Identical image encodings and original orders for all budgets. No grades or orientation enter decode."""
from hashlib import sha256
import torch
from one_gallery import One
from retained_bank import Bank,run_verified
from fraction_design import planner,schedule
from chart_vision import vision as photo
from mp_vision import vision as doc
from cord_pack import bits
from bundle_pack import predict
from mp_design import H,W,cue
from mp_run import resize
from polar_design3 import layout,request

def gallery(e,imgs,encoded,h,w,prompts,smoke,fail,cap):
    assert len(prompts)>0 and len(encoded)==len(imgs)==2
    values=torch.cat([x[0] for x in encoded])
    weights=[x[1].tolist() for x in encoded]
    assert values.shape[0]==2*h*w
    cases=[];levels=planner(weights)
    for unit in levels:
        k=unit['k'];spec=schedule(h*w,k)
        bank=None;answers=[]
        for key,q in prompts:
            b=One(e,values,h,w,q,imgs,smoke)
            if bank is None:bank=Bank(e,b,unit['ids'])
            y,c,z=run_verified(bank,b,spec['outputs'],cap,smoke,fail)
            control={}
            if smoke:
                physical=b.sparse(unit['ids'])
                x=e.prefill(physical)[0].float()
                anchors=z[spec['anchors']]
                sim=torch.nn.functional.cosine_similarity(x,anchors)
                assert sim.min().item()>.99
                control.update(cos=sim.tolist(),top=(x.argmax(1)==anchors.argmax(1)).tolist(),
                               answers=predict(e,physical,cap))
            val=dict(key=key,user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
                     prompt_sha=sha256(q.encode()).hexdigest(),pack=b.checks,
                     outputs=y,check=c,anchors=control)
            answers.append(val)
        cases.append(dict(**unit,kv=bank.persist,answers=answers))
        del bank
    return dict(visual=[bits(x[0]) for x in encoded],levels=cases)

def with_photos(e,src,imgs,items,old,smoke,fail):
    h,w=layout(src)
    enc=[photo(e,img,smoke) for img in imgs]
    assert [v[1].tolist() for v in enc]==old['weights']
    assert [bits(v[0]) for v in enc]==old['value']
    assert old['uids']==[r['uid'] for r in items]
    prompts=[(j,request(src,items,*divmod(j,2))) for j in range(4)]
    return [gallery(e,imgs[::s],enc[::s],h,w,prompts,smoke,fail,24) for s in (1,-1)]

def with_documents(e,blobs,inputs,old,smoke,fail):
    imgs=list(map(resize,blobs))
    assert all(i.size==(672,896) for i in imgs)
    enc=[doc(e,img,smoke) for img in imgs]
    meta=old['metadata']
    assert [v[1].tolist() for v in enc]==meta['weights']
    assert [bits(v[0]) for v in enc]==meta['visual']
    checked=[]
    for (qid,s),anchor in zip(inputs,old['questions'],strict=True):
        assert anchor['qid']==qid and anchor['question_sha']==sha256(s.encode()).hexdigest()
        checked.append((qid,cue(s.strip())))
    return gallery(e,imgs,enc,H,W,checked,smoke,fail,32)
