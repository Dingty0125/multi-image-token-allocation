"""Reader transfer under the same spatial priority rule and source budget."""
from polar_design3 import layout,request,base
from relay_design import ordinal
from mass_design import ACTIVE
from spatial_priority import choose,order
from bundle_pack import predict
from one_gallery import One
from chart_vision import vision
from cord_pack import bits
import natural_mass,alt_reader
from ordinary_proof3 import official,controlled
import torch

def prompts(src,items):
    core=base(src,items)
    return [request(src,items,j//2,j%2) for j in range(4)]+[core]+[ordinal(j,core) for j in range(2)]
def trial(eng,source,items,images,smol,parent,smoke,conflict):
    h,w=layout(source)
    masks,hard=choose(9,9,5) if smol else choose(h,w,1)
    a=order(9,9,5) if smol else order(h,w)
    wide=sorted(a[:192])+sorted(i+len(a) for i in a[:192])
    if smol:
        from alt_smol import Gallery,Alt
    else:
        features=[vision(eng,img,smoke)[0] for img in images]
        assert [bits(v) for v in features]==parent['value']
    texts=prompts(source,items)
    outputs=[];batches=0
    decoder=alt_reader if smol else natural_mass
    for flip in (0,1):
        t=1-2*flip
        imgs=images[::t]
        if smol:
            g=Gallery(eng,imgs,texts[0],smoke)
            info=g.summary
            make=lambda q:Alt(g,q,smoke)
        else:
            vec=torch.cat(features[::t])
            info=dict(visual=parent['value'][::t])
            make=lambda q:One(eng,vec,h,w,q,imgs,smoke)
        cases=[]
        for j,text in enumerate(texts):
            b=make(text)
            assert b.N==(810 if smol else 768)
            if not smol and j<4:
                p=parent['orders'][flip]['prompts'][j]
                assert all(b.checks[k]==p['pack'][k] for k in ('start','end','full_len','pos_sha','text_sha'))
                assert b.user==p['user']
            whole=predict(eng,(b.x,b.pos),24)
            control=official(eng,imgs,text,smol,b,whole[0]) if smoke else None
            physical=predict(eng,b.sparse(hard+masks[::4]),24)
            wide_call=None
            if j<4:
                wide_call=predict(eng,b.sparse([wide]),24)[0]
                batches+=1
            batches+=2
            assert len(whole)==1 and len(physical)==5
            answers={};checks={};diag=None
            for mode in ACTIVE:
                y,c,logits=controlled(decoder,eng,b,masks,mode,smoke)
                batches+=1
                answers[mode]=y;checks[mode]=c
                if diag is not None and (not torch.equal(diag,logits[::4]) or answers['text'][::4]!=y[::4]):
                    conflict(dict(flip=flip,j=j,stage='diagonals',outputs=answers))
                    raise ValueError('ordinary anchors differ across bias schedules')
                diag=logits[::4].clone()
                if smoke:
                    z,r,test=controlled(decoder,eng,b,masks,mode,True,True)
                    batches+=1
                    if y!=z or r!=c or not torch.equal(logits,test):
                        conflict(dict(flip=flip,j=j,stage=mode,forward=y,backward=z,peak=float((test-logits).abs().max())))
                        raise ValueError('sensitivity to batch permutation')
                    if mode=='text':
                        native=eng.prefill(b.sparse(masks))[0].float()[::4]
                        c.update(cos=torch.nn.functional.cosine_similarity(native,diag).tolist(),
                                 max_abs=(native-diag).abs().amax(1).tolist(),top=(native.argmax(1)==diag.argmax(1)).tolist())
                        assert min(c['cos'])>.99
            cases.append(dict(control=control,user=b.user,full_ids=bits(b.ids),prompt=text,pack=b.checks,dense=whole[0],equal=wide_call,hard=physical[:2],
                              ordinary=physical[2:],checks=checks,answers=answers))
        outputs.append(dict(flip=flip,info=info,cases=cases,masks=masks,hard=hard,wide=wide))
    assert len(outputs)==2 and batches==(92 if smoke else 64)
    return dict(orders=outputs,batches=batches)
