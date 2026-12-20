"""Two displays. Query-only interventions on post-merge positions and weights."""
import torch,hashlib
from one_gallery import One
from retained_bank import Bank,run_verified
from cord_pack import bits
from bundle_pack import predict
from observed_pack import integer_rank
from presentation_design import paired_plan,NAMES,PLAIN,flagged
from mp_design import cue,H,W
from mp_run import resize
from chart_vision import vision
from vtc.data import grid_image
def sha(s):return hashlib.sha256(str(s).encode()).hexdigest()
def read(e,inputs,prompt,question,visual,hw,smoke,fail,limit):
    h,w=hw;n=h*w
    img,vv=inputs
    views=[];scores=[]
    for f in (0,1):
        step=1-2*f
        b=One(e,torch.cat(vv[::step]),h,w,prompt,img[::step],smoke)
        scores.append(integer_rank(b));views.append(b)
    policy=paired_plan(scores,visual,n)
    responses=[]
    for f,(b,z) in enumerate(zip(views,policy,strict=True)):
        bank=Bank(e,b,z['masks'])
        y,c,v=run_verified(bank,b,z['plans'],limit,smoke,fail)
        plain=b.sparse([z['masks'][u] for u in z['rows']])
        if smoke:
            u=e.prefill(plain)[0].float()
            x=v[list(PLAIN)]
            c.update(cos=torch.nn.functional.cosine_similarity(u,x).tolist(),
                     top=(u.argmax(1)==x.argmax(1)).tolist(),max_abs=(u-x).abs().amax(1).tolist())
            assert min(c['cos'])>.99
        standard=predict(e,plain,limit)
        dense,=predict(e,(b.x,b.pos),limit)
        responses.append(dict(flip=f,scores=scores[f],plan=z,checks=c,kv=bank.persist,pack=b.checks,
                    main=dict(zip(NAMES,y,strict=True)),ordinary=standard,dense=dense))
        del bank
    assert views[0].user==views[1].user
    return dict(question_sha=sha(question),user_sha=sha(views[0].user),words=len(views[0].user),
                flagged=flagged(question),runs=responses)
def encode_group(e,imgs,meta,smoke):
    out=[vision(e,i,smoke) for i in imgs]
    vv=[a[0] for a in out];weights=[a[1].tolist() for a in out]
    assert [bits(v) for v in vv]==meta['visual'] and weights==meta['weights']
    return [imgs,vv],weights

def documents(e,imgs,queries,prior,smoke,fail):
    x,w=encode_group(e,[resize(b) for b in imgs],prior['metadata'],smoke)
    rows=[]
    for (qid,q),p in zip(queries,prior['questions'],strict=True):
        assert qid==p['qid'] and sha(q)==p['question_sha']
        a=read(e,x,cue(q),q,w,[H,W],smoke,fail,32)
        z=a['runs'][0]
        assert p['user_sha']==a['user_sha'] and p['pack']==z['pack']
        assert p['direct']['native']==z['plan']['original']
        assert prior['plan']['equal']==z['plan']['masks'][z['plan']['rows'][3]]
        rows.append(dict(qid=qid,**a))
    return rows
def charts(e,pair,hw,prior,smoke,fail):
    x,w=encode_group(e,[grid_image(i.image()) for i in pair],prior,smoke)
    out=[]
    for j,question in enumerate(pair):
        a=read(e,x,question.prompt(),question.question,w,hw,smoke,fail,24)
        hist=prior['questions'][j];assert hist['row']==question.row
        for z,p in zip(a['runs'],hist['results'],strict=True):
            assert sha(p['user'])==a['user_sha'] and p['flip']==z['flip']
            assert all(z['pack'][k]==p['pack'][k] for k in ('start','pos_sha','text_sha','full_len','end'))
            assert p['masks']['native']==z['plan']['original']
            assert p['masks']['balanced']==z['plan']['masks'][z['plan']['rows'][3]]
        out.append(dict(qid=question.row,**a))
    return out
