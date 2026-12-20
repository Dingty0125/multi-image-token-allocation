"""Native two-page galleries. Only image bytes and the current request enter this program's reader."""
from hashlib import sha256
import torch
from bundle_pack import predict,user_template
from cord_pack import encode,bits
from one_gallery import One
from mp_design import H,W,cue,supported,PROMPT
from mp_run import resize
from mp_vision import vision
from query_page import view,relevance,likelihood,binary
from retained_bank import Bank,run_verified
from native_pairs_design import masks,RULES,ANCHORS

class SingleLayout:
    """Single image with the native SmolVLM tile markers. Reuse its independently encoded features."""
    def __init__(self,e,imgs,prompt,smoke):
        self.eng=e
        stock=lambda img:e.proc(text=[user_template(e,prompt,1)],images=[[img]],return_tensors='pt',padding=False)
        x=stock(imgs[0])
        idx=x.input_ids[0].tolist()
        assert idx.count(e.image_id)==405 and x.pixel_values.shape[:2]==(1,5)
        words=encode(e,prompt)
        start=next(i for i in range(len(idx)) if idx[i:i+len(words)]==words)
        self.prefix=idx[:start];self.suffix=idx[start+len(words):]
        assert self.prefix.count(e.image_id)==405
        if smoke:assert idx==stock(imgs[1]).input_ids[0].tolist()

    def pack(self,prompt,features,ids):
        e=self.eng
        tail=encode(e,prompt)+self.suffix
        assert encode(e,user_template(e,prompt,1))[-len(tail):]==tail
        x=torch.tensor([self.prefix+tail],device=e.device,dtype=torch.long)
        idx=x[0]
        ix=torch.where(idx==e.image_id)[0];non=torch.where(idx!=e.image_id)[0]
        assert len(ix)==405
        kept=torch.tensor(ids,device=e.device,dtype=torch.long)
        assert kept.shape==(2,192) and torch.equal(kept[:,0]//405,torch.arange(2,device=e.device))
        keep=torch.cat((ix[kept%405],non.expand(2,-1)),1).sort(1).values
        emb=e.net.get_input_embeddings()(idx[keep])
        isvis=idx[keep]==e.image_id
        assert torch.equal(ix[kept%405],keep[isvis].reshape(2,192))
        emb[isvis]=features[kept].flatten(0,1)
        return emb,keep.expand(3,-1,-1)

def anchors(e,b,bank,plan,smoke,fail,limit):
    y,check,z=run_verified(bank,b,RULES,limit,smoke,fail)
    plain=b.sparse(plan['rows'])
    ordinary=predict(e,plain,limit)
    if smoke:
        xx=e.prefill(plain)[0].float()
        v=z[list(ANCHORS)]
        check.update(cos=torch.nn.functional.cosine_similarity(xx,v).tolist(),
             top=(xx.argmax(1)==v.argmax(1)).tolist(),max_abs=(xx-v).abs().amax(1).tolist())
        assert min(check['cos'])>.99
    return dict(main=y,ordinary=ordinary,check=check)

def gallery(e,blobs,queries,smol,smoke,fail,limit=32):
    assert len(blobs)==2 and queries
    imgs=list(map(resize,blobs))
    assert all(img.size==(672,896) for img in imgs)
    if smol:
        from alt_smol import Gallery,Alt
        first=cue(queries[0][1])
        g=Gallery(e,imgs,first,smoke)
        single=SingleLayout(e,imgs,first,smoke)
        values=g.values
        plan=masks()
        meta=dict(vision=g.summary,one_prefix=single.prefix,one_suffix=single.suffix)
        make=lambda p:Alt(g,p,smoke)
    else:
        enc=[vision(e,img,smoke) for img in imgs]
        weights=[v[1].tolist() for v in enc]
        values=torch.cat([v[0] for v in enc])
        plan=masks(weights)
        meta=dict(vision=[v[2] for v in enc],weights=weights,visual=[bits(v[0]) for v in enc])
        make=lambda p:One(e,values,H,W,p,imgs,smoke)
    assert len(values)==(810 if smol else 1536)
    shared=None;records=[]
    for qid,body in queries:
        question=body.strip()
        assert question
        prompt=cue(question)
        b=make(prompt)
        if shared is None:shared=Bank(e,b,plan['rows'],smol=smol)
        choices=anchors(e,b,shared,plan,smoke,fail,limit)
        signals={};direct={};checks={}
        if smol:
            compact=single.pack(prompt,values,plan['preview'])
        else:
            ll=likelihood(e,values,plan['preview'],H,W,question,PROMPT,smoke)
            yn=binary(e,values,plan['preview'],H,W,supported(question))
            signals=dict(ll=ll,yn=yn)
            direct,checks=relevance(b,768,smoke)
            compact=e.pack(e.text(prompt),[view(values,ids,H,W) for ids in plan['preview']])
        y=predict(e,compact,limit)
        full,=predict(e,(b.x,b.pos),limit)
        controls=dict(equal=plan['equal'],**direct)
        alt=predict(e,b.sparse(list(controls.values())),limit)
        baselines=dict(zip(controls,alt,strict=True))
        if smoke:
            for packed,orig in ((compact,y),(b.sparse(list(controls.values())),alt)):
                x,p=packed
                other=predict(e,(x.flip(0),p.flip(1)),limit)[::-1]
                assert [a['pred'] for a in orig]==[a['pred'] for a in other]
        records.append(dict(qid=qid,question_sha=sha256(body.encode()).hexdigest(),
            words=len(b.user),user_sha=sha256(bytes(str(b.user),'ascii')).hexdigest(),
            pack=b.checks,signals=signals,direct=direct,direct_checks=checks,dense=full,controls=baselines,
            single=y,compact_len=compact[0].shape[1],**choices))
    assert shared and len(records)==len(queries)
    return dict(plan=plan,metadata=meta,kv=shared.persist,questions=records)

