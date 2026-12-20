"""Original dual-chart prompts. No labels or source hints used to derive quotas or masks."""
import torch
from vtc.data import grid_image
from chart_vision import vision
from one_gallery import One
from retained_bank import Bank,run_verified
from cord_pack import bits
from observed_design import policy
from bundle_pack import predict

from observed_pack import integer_rank
from origin_design import make,index

def evaluate(eng,b,p,smoke,fail,limit=24):
    bank=Bank(eng,b,p['choices'])
    y,c,z=run_verified(bank,b,p['rules'],limit,smoke,fail)
    baseline=predict(eng,b.sparse(p['choices']),limit)
    if smoke:
        u=eng.prefill(b.sparse(p['choices']))[0].float()
        v=z[p['plain']]
        c.update(cos=torch.nn.functional.cosine_similarity(u,v).tolist(),
                 top=(u.argmax(1)==v.argmax(1)).tolist(),max_abs=(u-v).abs().amax(1).tolist())
        assert min(c['cos'])>.99
    return dict(user=b.user,pack=b.checks,tokens=bits(b.ids),plan=p,answers=y,ordinary=baseline,check=c,persist=bank.persist)

def collect(eng,hw,pair,parent,previous,smoke,fail,limit=24):
    h,w=hw;n=h*w
    photos=[grid_image(q.image()) for q in pair]
    enc=[vision(eng,p,smoke) for p in photos]
    pieces=[a[0] for a in enc]
    assert [bits(a) for a in pieces]==parent['visual']==previous['visual']
    weights=[a[1].tolist() for a in enc]
    assert weights==parent['weights'] and list(parent['hw'])==list(previous['hw'])==list(hw)
    output=[]
    for j,item in enumerate(pair):
        packs=[];scores=[];old=previous['reads'][2*j:2*j+2]
        assert len(old)==2
        for f,r in enumerate(old):
            step=1-2*f
            b=One(eng,torch.cat(pieces[::step]),h,w,item.prompt(),photos[::step],smoke)
            assert r['row']==item.row and r['flip']==f and b.user==r['user']
            assert all(b.checks[k]==r['pack'][k] for k in ('text_sha','pos_sha','start','end','full_len'))
            wts=integer_rank(b)
            assert wts==r['weights'] and policy(wts,weights[::step],n)==r['policy']
            scores.append(wts);packs.append(b)
        for f,b in enumerate(packs):
            p=make(scores,n,f)
            assert p['choices'][p['rows'][3*f]]==old[f]['policy']['masks'][0]
            for m,i in [(f,0),('equal',1),('average',3)]:
                rule=p['rules'][p['outputs'][index(f,f,m)]]
                assert rule[1:]==old[f]['grid'][i][1:]
            row=evaluate(eng,b,p,smoke,fail,limit)
            output.append(dict(row=item.row,flip=f,**row))
    return dict(visual=parent['visual'],hw=hw,reads=output)
