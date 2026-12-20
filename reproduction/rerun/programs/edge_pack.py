"""Counterfactual rankings on the original grids. Read both preview orientations without scores."""
from hashlib import sha256
import torch
from one_gallery import One
from retained_bank import Bank
from edge_design import planned,setting,required
from neighbor_reader import traced
from chart_vision import vision as photo
from mp_vision import vision as doc
from cord_pack import bits
from mp_design import H,W,cue
from mp_run import resize
from polar_design3 import layout,request


def run(bank,b,recipe,cap,check):
    def body():
        y,c,z=bank.run(b,recipe,cap,check)
        return y,c
    return traced(b.eng,body)


def plain(b,ids,cap):
    e=b.eng
    def body():
        x,p=b.sparse([ids])
        state=e.prefill((x,p))
        result=e.unpack(e.decode(state,cap))
        return result,dict(visual=len(ids),total=x.shape[1])
    return traced(e,body)


def singleton(b,indices,actions,measure,cap,smoke):
    # A fresh prefix with one physical row per active mask. Fork a single
    # continuation for each weighting. Then check the unmodified reader.
    rows=[]
    for h in measure['masks']:
        ids=indices[h]
        bank=Bank(b.eng,b,[ids])
        reads=[]
        for j in measure['actions']:
            row,x,y=actions[j]
            if row==h:
                out=run(bank,b,[[0,x,y]],cap,smoke)
                reads.append(dict(action=j,value=out))
        del bank
        rows.append(dict(mask=h,checked=reads,plain=plain(b,ids,cap)))
    return rows


def gallery(e,imgs,encoded,h,w,prompts,smoke,fail,cap,original):
    assert len(prompts)>0 and len(encoded)==len(imgs)==2
    values=torch.cat([x[0] for x in encoded])
    weights=[x[1].tolist() for x in encoded]
    assert values.shape[0]==2*h*w
    cfg=setting(h*w)
    masks=planned(weights)
    header=dict(visual=[bits(x[0]) for x in encoded],ids=masks,eos=sorted(e.eos))
    replay=original is not None
    if replay:
        assert header=={k:original[k] for k in header}
        assert len(prompts)==len(original['answers'])
    questions=[]
    bank=mirrored=None
    for qi,(key,q) in enumerate(prompts):
        prior=original['answers'][qi] if replay else None
        if replay:
            expected=required(prior['group']['answers'],cfg,smoke)
            assert expected==prior['checks'] and prior['key']==key
            if not expected['actions']:
                questions.append(dict(key=key,skipped=True))
                continue
        b=One(e,values,h,w,q,imgs,smoke)
        if bank is None:bank=Bank(e,b,masks)
        group=run(bank,b,cfg['actions'],cap,smoke)
        checks=expected if replay else required(group['answers'],cfg,smoke)
        separate=[]
        reverse=None
        if replay or smoke:
            if mirrored is None:mirrored=Bank(e,b,masks[::-1])
            reverse=run(mirrored,b,[[8-r,x,y] for r,x,y in cfg['actions'][::-1]],cap,smoke)
            if smoke and group['answers']!=reverse['answers'][::-1]:
                fail(dict(kind='reversal',group=group,reverse=reverse))
                raise ValueError('batch order mismatch')
            separate=singleton(b,masks,cfg['actions'],checks,cap,smoke)
        info=dict(key=key,user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
                  prompt_sha=sha256(q.encode()).hexdigest(),pack=b.checks)
        if replay:assert info=={k:prior[k] for k in info}
        questions.append(dict(**info,group=group,checks=checks,single=separate,reverse=reverse))
    return dict(**header,kv=bank.persist if bank else 0,answers=questions)


def with_photos(e,src,imgs,items,old,smoke,fail,previous):
    h,w=layout(src)
    enc=[photo(e,img,smoke) for img in imgs]
    assert [v[1].tolist() for v in enc]==old['weights']
    assert [bits(v[0]) for v in enc]==old['value']
    assert old['uids']==[r['uid'] for r in items]
    prompts=[(j,request(src,items,*divmod(j,2))) for j in range(4)]
    return [gallery(e,imgs[::s],enc[::s],h,w,prompts,smoke,fail,24,None if previous is None else previous[i])
            for i,s in enumerate((1,-1))]

def with_documents(e,blobs,inputs,old,smoke,fail,previous):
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
    return gallery(e,imgs,enc,H,W,checked,smoke,fail,32,previous)
