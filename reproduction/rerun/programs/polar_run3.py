"""Each final prediction is on a fresh packed, physically sparse prompt, with no paired information."""
import torch
from vtc import diversity
from one_gallery import One
from chart_vision import vision
from polar_design3 import quota,directive,layout,request,parse,det_text,read,plans,base,language,digit,verify_words
from cord_pack import bits,encode,user_template
from bundle_pack import predict
from menu_score import dense_scores
from query_page import view,likelihood,binary

def two(eng,pack,words,n):
    ids=[encode(eng,s) for s in words]
    assert len(ids)==2 and all(len(u)==1 for u in ids)
    opts=[u[0] for u in ids]
    logit=eng.prefill(pack)[0][0].float()
    pair=logit[opts]
    assert torch.isfinite(logit).all()
    return dict(logits=pair.tolist(),ids=opts,top=int(logit.argmax()),pick=int(pair.argmax()),
                extra_text=pack[0].shape[1]-n,visual=n)

def textsign(eng,prompt):
    ids=encode(eng,user_template(eng,language(prompt),0))
    assert eng.image_id not in ids
    idx=torch.tensor([ids],device=eng.device)
    x=eng.net.get_input_embeddings()(idx)
    pos=torch.arange(x.shape[1],device=eng.device).expand(3,1,-1)
    return two(eng,(x,pos),['Yes','No'],0)
def pointer(eng,values,h,w,prompt,images,smoke,preview):
    b=One(eng,values,h,w,digit(prompt),images,smoke)
    mask=preview[0]+preview[1]
    return two(eng,b.sparse([mask]),['1','2'],len(mask))

def detector(eng,values,preview,h,w,prompt,smoke):
    src,name,_=parse(prompt)
    ll=likelihood(eng,values,preview,h,w,name,read(src),smoke)
    yn=binary(eng,values,preview,h,w,det_text(src,name))
    return dict(name=name,ll=ll,yn=yn)

def simple(eng,values,h,w,instruction,plan,smoke):
    text=eng.text(instruction)
    out={}
    for tag in ('early','whole'):
        vv=[view(values,u,h,w) for u in plan[tag]]
        answers=predict(eng,eng.pack(text,vv),24)
        if smoke:
            back=predict(eng,eng.pack(text,vv[::-1]),24)[::-1]
            assert [a['pred'] for a in answers]==[a['pred'] for a in back]
        out[tag]=answers
    return out

def one(eng,values,h,w,prompt,images,plan,smoke):
    pointer_full=pointer(eng,values,h,w,prompt,images,smoke,plan['preview'])
    pointer_out=pointer(eng,values,h,w,directive(prompt),images,smoke,plan['preview'])
    b=One(eng,values,h,w,prompt,images,smoke)
    dense,ranks,gaps,checks=dense_scores(b,1,smoke)
    assert len(dense)==1
    masks={k:sorted(v[0][:384]) for k,v in ranks.items()}
    allmasks=masks|plan['basic']|{'split':plan['split']}
    for tag in ('whole','early'):
        for ix,ids in enumerate(plan[tag]):allmasks[tag+str(ix)]=ids
    out={'dense':dense[0]}
    route=['early1','mix1','mix2','mix3','split','mix5','mix6','mix7','early0']
    for tag,mask in zip(route,plan['menu'],strict=True):
        if tag in allmasks:assert allmasks[tag]==mask
        allmasks[tag]=mask
    groups=[route,('whole0','whole1','native','anchor'),
            ('causal','context','last','generic'),('vit','div','grid','balanced')]
    for group in groups:
        subset=[allmasks[t] for t in group]
        answers=b.decode(subset)
        if smoke:
            back=b.decode(subset[::-1])[::-1]
            assert [a['pred'] for a in answers]==[a['pred'] for a in back]
        out.update(zip(group,answers,strict=True))
    assert set(out)=={'dense'}|set(allmasks)
    return dict(user=b.user,pack=b.checks,pointer=pointer_out,pointer_full=pointer_full,
                masks=masks,answers=out,gaps=gaps,checks=checks)

def run(eng,images,source,rows,smoke):
    h,w=layout(source)
    enc=[vision(eng,img,smoke) for img in images]
    vs=[v[0] for v in enc]
    weights=[v[1].tolist() for v in enc]
    div=[diversity.diverse_groups(x.reshape(h,w,-1).float().cpu().numpy()).flatten().tolist() for x in vs]
    task=base(source,rows)
    pp=[request(source,rows,m,neg) for m in range(2) for neg in range(2)]
    text_full=[textsign(eng,p) for p in pp]
    text=[textsign(eng,directive(p)) for p in pp]
    assert all(p.endswith(" "+task) for p in pp)
    words=verify_words([encode(eng,s) for s in pp])
    orders=[]
    for flip in (0,1):
        t=1-2*flip
        now=torch.cat(vs[::t])
        shown=images[::t]
        plan=plans(w,weights[::t],div[::t])
        # A separate, unresolved question never enters any scorer. Cache exact duplicate detector inputs only.
        plan['menu']=quota(weights[::t])
        signals={}
        prompts=[]
        for p in pp:
            src,name,negative=parse(p)
            assert src==source
            if name not in signals:signals[name]=detector(eng,now,plan['preview'],h,w,p,smoke)
            item=one(eng,now,h,w,p,shown,plan,smoke)
            prompts.append(dict(name=name,neg=negative,**item))
        assert len(signals)==2
        assert verify_words([p['user'] for p in prompts])==words
        # Remove only the leading directive. Keep both image slots and exactly the same visual coordinates.
        matched=One(eng,now,h,w,task,shown,smoke)
        matched_answers=matched.decode(plan['menu'])
        if smoke:
            rev=matched.decode(plan['menu'][::-1])[::-1]
            assert [y['pred'] for y in rev]==[y['pred'] for y in matched_answers]
        orders.append(dict(flip=flip,signals=signals,prompts=prompts,
                           removed=dict(user=matched.user,pack=matched.checks,answers=matched_answers)))
    single=simple(eng,torch.cat(vs),h,w,task,plans(w,weights,div),smoke)
    return dict(uids=[r['uid'] for r in rows],hw=[h,w],vision=[v[2] for v in enc],value=[bits(v) for v in vs],
                weights=weights,div=div,words=words,language=text,language_full=text_full,single=single,orders=orders)
