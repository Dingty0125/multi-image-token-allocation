"""Use one intact two-block computation per display. Share immutable observations across controls."""
import torch
from vtc.data import grid_image
from one_gallery import One
from mp_run import resize
from mp_design import H,W,cue
from presentation_design import flagged
from presentation_pack import encode_group,sha
from twoblock_core import Blocks,Upper,timer,compare_logits
from twoblock_design import paired,choices,POL

def read(e,inputs,prompt,question,hw,smoke,fail,limit):
    h,w=hw;n=h*w
    img,vv=inputs;views=[]
    for f in (0,1):
        step=1-2*f
        b=One(e,torch.cat(vv[::step]),h,w,prompt,img[::step],smoke)
        views.append(Blocks(b,smoke))
    plans=paired([v.scores for v in views],n)
    answers=[]
    for f,(c,z) in enumerate(zip(views,plans,strict=True)):
        b=c.b;check={}
        if smoke:
            check['intact']=c.verify_stock(list(range(b.N)),4)
            check['actual']=c.verify_stock(z['top'],4)
            check['equal']=c.verify_stock(z['equal'],4)
        mix=[z['top'],z['direct'],z['equal']]
        unique=list(dict.fromkeys(map(tuple,mix)))
        lut=[unique.index(tuple(x)) for x in mix]
        start=timer(c.dev)
        raw,u,_,dims=c.ordinary([list(v) for v in unique],limit)
        middle=timer(c.dev)
        prefix=Upper(c,z)
        y,v,info=prefix.verified(limit,smoke,fail)
        end=timer(c.dev)
        ordinary={k:raw[j] for k,j in zip(('raw','raw_D','raw_E'),lut,strict=True)}
        check['plain']=compare_logits(u[lut[1:]],v[[0,4]])
        meta=dict(early=c.front_seconds,ordinary=middle-start,controlled=end-middle)
        answers.append(dict(flip=f,scores=c.scores,plan=z,pack=b.checks,main=y,ordinary=ordinary,
               dims=dims,checked=check,checks=info,elapsed=meta,matched_early_keys=c.keys))
        del prefix
    assert views[0].b.user==views[1].b.user
    return dict(question_sha=sha(question),user_sha=sha(views[0].b.user),words=len(views[0].b.user),
                flagged=flagged(question),runs=answers)

def check_earlier(r,pack,native,n):
    assert all(r['pack'][k]==pack[k] for k in ('start','pos_sha','text_sha','full_len','end'))
    assert choices(r['scores']['L0.conditional'],n)['top']==native

def documents(e,imgs,queries,prior,smoke,fail):
    x,_=encode_group(e,[resize(b) for b in imgs],prior['metadata'],smoke)
    rows=[]
    for (qid,q),p in zip(queries,prior['questions'],strict=True):
        assert qid==p['qid'] and sha(q)==p['question_sha']
        a=read(e,x,cue(q),q,[H,W],smoke,fail,32)
        assert p['user_sha']==a['user_sha']
        check_earlier(a['runs'][0],p['pack'],p['direct']['native'],H*W)
        rows.append(dict(qid=qid,**a))
    return rows

def charts(e,pair,hw,prior,smoke,fail):
    x,_=encode_group(e,[grid_image(i.image()) for i in pair],prior,smoke)
    out=[]
    for j,question in enumerate(pair):
        a=read(e,x,question.prompt(),question.question,hw,smoke,fail,24)
        hist=prior['questions'][j];assert hist['row']==question.row
        for z,p in zip(a['runs'],hist['results'],strict=True):
            assert sha(p['user'])==a['user_sha'] and p['flip']==z['flip']
            check_earlier(z,p['pack'],p['masks']['native'],hw[0]*hw[1])
        out.append(dict(qid=question.row,**a))
    return out
