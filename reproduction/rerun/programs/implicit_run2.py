"""Two-chart intervention bank for unchanged questions, including swaps of physical order."""
from vtc import diversity
from vtc.data import grid_image
from itertools import product
import torch
from chart_vision import vision
from implicit_design import options,layout,grade,supported,number,PROMPT
from query_page import binary,likelihood,relevance,view
from bundle_pack import predict
from one_gallery import One
from cord_pack import bits,encode

def single(a,eng,item,values,masks,h,w,smoke):
    out={}
    for tag in ('whole','early'):
        vv=[view(values,masks[tag+str(i)],h,w) for i in (0,1)]
        pack=eng.pack(eng.text(item.prompt()),vv)
        res=predict(eng,pack,24)
        if smoke:
            changed=predict(eng,eng.pack(eng.text(item.prompt()),vv[::-1]),24)[::-1]
            assert [v['pred'] for v in changed]==[v['pred'] for v in res]
        for i,entry in enumerate(res):
            entry.update(grade(item,entry['pred']))
            out[tag+str(i)]=entry
    return out

def pointer(eng,values,img,h,w,question,ids,smoke):
    b=One(eng,values,h,w,number(question),img,smoke)
    masks=[sorted(ids[0]+ids[1])]
    x,p=b.sparse(masks)
    words=[encode(eng,c) for c in ('1','2')]
    assert list(map(len,words))==[1,1]
    logit=eng.prefill((x,p))[0][0].float()
    digits=logit[[k[0] for k in words]]
    assert torch.isfinite(digits).all()
    return dict(logits=digits.tolist(),digits=[k[0] for k in words],
                pick=int(digits.argmax()),top=int(logit.argmax()),extra_text=len(b.non),visual=len(masks[0]))

def collect(b,item,masks,smoke):
    a=layout(b.h,b.w); k=a['k'];n=a['n']
    unpacked={}
    counts={}
    groups=[['dense'],['native','anchor','whole0','whole1'],['balanced','vit','div','grid'],
            ['early0','early1','rest0','rest1'],['split','split'],['pure0','pure1']]
    for names in groups:
        pack=(b.x,b.pos) if names==['dense'] else b.sparse([masks[s] for s in names])
        y=predict(b.eng,pack,24)
        if smoke and len(names)>1:
            back=predict(b.eng,(pack[0].flip(0),pack[1].flip(1)),24)[::-1]
            assert [u['pred'] for u in y]==[u['pred'] for u in back]
        for tag,v in zip(names,y,strict=True):
            v.update(grade(item,v['pred']))
            if tag in unpacked:
                assert tag=='split' and unpacked[tag]==v
            unpacked[tag]=v
            counts[tag]=[len(names),len(masks[tag]) if tag!='dense' else b.N]
    assert set(unpacked)==set(masks)|{'dense'}
    return unpacked,counts

def run(eng,pair,hw,smoke):
    h,w=hw
    a=layout(h,w)
    imgs=[grid_image(x.image()) for x in pair]
    enc=[vision(eng,x,smoke) for x in imgs]
    data=[row[0] for row in enc]
    weights=[row[1].tolist() for row in enc]
    order=[diversity.diverse_groups(x.reshape(h,w,-1).float().cpu().numpy()).flatten().tolist() for x in data]
    visuals=torch.cat(data)
    qs=[]
    tab=options(h,w,weights,order)
    for source,item in enumerate(pair):
        q=item.question.strip()
        ll=likelihood(eng,visuals,tab['preview'],h,w,q,PROMPT,smoke)
        yn=binary(eng,visuals,tab['preview'],h,w,supported(q))
        singles=single(a,eng,item,visuals,tab['options'],h,w,smoke)
        flipped=options(h,w,weights[::-1],order[::-1])
        alt=likelihood(eng,torch.cat(data[::-1]),flipped['preview'],h,w,q,PROMPT,smoke)
        ynback=binary(eng,torch.cat(data[::-1]),flipped['preview'],h,w,supported(q))
        ll['reverse_gap']=max(abs(x-y) for x,y in zip(ll['scores'],alt['scores'][::-1]))
        if smoke:
            assert ll['reverse_gap']<1e-3
            if ll['scores'][0]!=ll['scores'][1] and alt['scores'][0]!=alt['scores'][1]:
                assert ll['rank'][0]!=alt['rank'][0]
        results=[]
        for flip in (0,1):
            t=1-2*flip
            now=torch.cat(data[::t])
            photos=imgs[::t]
            plan=options(h,w,weights[::t],order[::t])
            digit=pointer(eng,now,photos,h,w,q,plan['preview'],smoke)
            b=One(eng,now,h,w,item.prompt(),photos,smoke)
            direct,checks=relevance(b,a['n'],smoke)
            masks=direct|plan['options']
            answers,counts=collect(b,item,masks,smoke)
            results.append(dict(flip=flip,pointer=digit,pack=b.checks,checks=checks,user=b.user,
                      previews=plan['preview'],masks=masks,answers=answers,counts=counts))
        qs.append(dict(source=source,row=item.row,group=item.group,signals=dict(ll=ll,yn=yn,reverse_ll=alt,reverse_yn=ynback),literal=singles,results=results))
    return dict(hw=hw,layout=a,visual=[bits(x) for x in data],vision=[v[2] for v in enc],weights=weights,div=order,questions=qs)
