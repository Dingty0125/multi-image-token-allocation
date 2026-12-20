"""One actual common visual prefix per physical set, shared by all prompts on a gallery."""
from collections import defaultdict
import torch
from vtc.data import grid_image
from one_gallery import One
from coverage_reader import Static
from coverage_design import table
from chart_vision import vision
from cord_pack import bits
from polar_design3 import request,layout,quota
from natural_design import masks

def run(eng,dataset,payload,parent,smoke,conflict):
    charts=dataset=='charts'
    if charts:
        hw,items=payload
        h,w=hw;n=h*w
        imgs=[grid_image(x.image()) for x in items]
        assert [v.row for v in items]==[q['row'] for q in parent['questions']]
        prompts=[v.prompt() for v in items]
        k=parent['layout']['k']
    else:
        imgs,items=payload
        h,w=layout(dataset);n=h*w
        assert [v['uid'] for v in items]==parent['uids']
        prompts=[request(dataset,items,j//2,j%2) for j in range(4)]
        k=288
    enc=[vision(eng,img,smoke) for img in imgs]
    weights=[v[1].tolist() for v in enc];values=[v[0] for v in enc]
    stamp=[bits(v) for v in values]
    assert weights==parent['weights'] and stamp==parent['visual' if charts else 'value']
    data=[]
    for flip in (0,1):
        t=1-2*flip;shown=imgs[::t]
        plans={}
        vv=torch.cat(values[::t])
        core=masks(k,weights[::t])[4]
        full=list(range(n*2))
        if charts:inputs=[q['results'][flip] for q in parent['questions']]
        else:
            inputs=parent['orders'][flip]['prompts']
            assert core==quota(weights[::t])[4]
        batch=[One(eng,vv,h,w,x,shown,smoke) for x in prompts]
        for b,old in zip(batch,inputs,strict=True):
            assert b.user==old['user']
            assert all(b.checks[f]==old['pack'][f] for f in ('pos_sha','text_sha','start','end','full_len'))
            if charts:assert old['masks']['split']==core
        for physical,ids in [('b',core),('f',full)]:
            cache=Static(eng,batch[0],ids)
            reserve=cache.persist
            results=[]
            for j,b in enumerate(batch):
                y,c,x=cache.decode(b,k,smoke=smoke)
                if smoke:
                    z,d,u=cache.decode(b,k,reverse=True,smoke=smoke)
                    if y!=z or c!=d or not torch.equal(x,u):
                        conflict(dict(order=flip,prompt=j,mode=physical,peak=float((x-u).abs().max()),left=y,right=z,lc=c,rc=d))
                        raise AssertionError('reverse replay')
                    plain=eng.prefill(b.sparse([ids]))[0][0].float()
                    a=table(n,k).index((len(ids),0))
                    c['similarity']=float(torch.nn.functional.cosine_similarity(plain,x[a],dim=0))
                    c['same_top']=int(plain.argmax()==x[a].argmax())
                    assert c['similarity']>.99
                results.append(dict(prompt=j,answers=y,check=c))
            plans[physical]=dict(persist=reserve,results=results)
            del cache
        data.append(dict(flip=flip,core=core,requests=[dict(user=b.user,pack=b.checks) for b in batch],plans=plans))
    return dict(n=n,k=k,visual=stamp,orders=data)
