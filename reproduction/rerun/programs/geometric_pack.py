"""Use the same spatial rule, number of retained sites, cues and nominal weights in both readers."""
from hashlib import sha256
import torch
from one_gallery import One
from chart_vision import vision
from bundle_pack import predict
from ordinary_proof3 import official
from retained_bank import Bank
from neighbor_reader import traced
from polar_design3 import layout,request
from cord_pack import bits
from geometric_design import CAP


def path(e,m,packs,smoke):
    def body():return predict(e,packs,CAP),dict(length=packs[0].shape[1],rows=len(packs[0]))
    v=traced(e,body)
    assert len(v['answers'])==m
    return v


def evaluate(e,b,bank,r,smoke):
    actions=r['schedule']['outputs']
    def run(rows):
        logits=[]
        def generate():
            y,c,z=bank.run(b,rows,CAP,smoke)
            if smoke:logits.append(z)
            return y,c
        return traced(e,generate),logits
    cur,out=run(actions)
    extra={}
    if smoke:
        alt,back=run(actions[::-1])
        assert cur['answers']==alt['answers'][::-1] and torch.equal(out[0],back[0].flip(0))
        pair=b.sparse(r['ids'])
        direct=path(e,3,pair,smoke)
        x=e.prefill(pair)[0].float()
        z=out[0][r['schedule']['anchors']]
        cosine=torch.nn.functional.cosine_similarity(x,z)
        assert float(cosine.min())>.99
        extra=dict(cos=cosine.tolist(),top=(x.argmax(-1)==z.argmax(-1)).tolist(),direct=direct,reverse=alt)
    return dict(outputs=cur['answers'],check=cur['check'],kv=bank.persist,anchors=extra)


def block(e,dataset,images,words,parent,design,smol,smoke):
    texts=[request(dataset,words,*divmod(j,2)) for j in range(4)]
    if not smol:
        encoded=[vision(e,img,smoke) for img in images]
        assert [v[1].tolist() for v in encoded]==parent['weights']
        assert [bits(v[0]) for v in encoded]==parent['value']
    else:
        from alt_smol import Gallery,Alt
    views=[]
    h,w=layout(dataset)
    for f,step in enumerate([1,-1]):
        photos=images[::step]
        if smol:
            gallery=Gallery(e,photos,texts[0],smoke)
            info=gallery.summary
        else:
            values=torch.cat([v[0] for v in encoded[::step]])
            info=dict(visual=parent['value'][::step])
        records=[];banks=None
        ref=parent['orders'][f]
        assert ref['flip']==f
        for j,q in enumerate(texts):
            b=Alt(gallery,q,smoke) if smol else One(e,values,h,w,q,photos,smoke)
            assert b.M==design['n'] and b.pages==2
            if not smol:
                p=ref['prompts'][j]
                assert p['user']==b.user and all(v==b.checks[k] for k,v in p['pack'].items())
            if banks is None:
                banks=[Bank(e,b,g['ids'],smol=smol) for g in design['levels']]
            outcomes=[evaluate(e,b,u,r,smoke) for u,r in zip(banks,design['levels'],strict=True)]
            full=path(e,1,(b.x,b.pos),smoke)
            only=path(e,2,b.sparse(design['one']),smoke)
            check=official(e,photos,q,smol,b,full['answers'][0],CAP) if smoke else {}
            records.append(dict(key=j,prompt_sha=sha256(q.encode()).hexdigest(),
                         user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),pack=b.checks,
                         levels=outcomes,full=full,one=only,official=check))
        views.append(dict(info=info,answers=records))
        del banks
    return views
