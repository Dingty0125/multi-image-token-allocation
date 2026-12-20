"""Two retained sources, fixed positions in the full gallery, unchanged instructions."""
from pathlib import Path
import torch
from vtc.data import grid_image
from cord_pack import bits
from bundle_pack import predict
from one_gallery import One
from chart_vision import vision
from implicit_design import layout
from mp_design import table,routed,H,W,R,cue
from mp_vision import vision as mp_encode
from mp_run import resize
from natural_design import axes,document,masks,levels
import natural_mass,natural_share2
from share_check import compare

def check_text(b,old):
    for k in ('text_sha','pos_sha','start','end','full_len'):assert old['pack'][k]==b.checks[k]
    if 'user' in old:assert b.user==old['user']
    else:assert len(b.user)==old['prompt_tokens']

def measure(b,choices,side,variant,limit,smoke,conflict):
    """No outcome or reference label is used to generate these nine reads."""
    assert side in (0,1) and len(choices)==9
    k=len(choices[0])
    grid=axes(k)
    same=tuple(range(0,9,4))
    eng=b.eng
    res={};probes={};reference=None
    assert all(x==choices[4*(i//3)] for i,x in enumerate(choices))
    methods={'text':natural_mass.decode} if variant=='mass' else {m:natural_share2.decode for m in natural_share2.MODES}
    for name,call in methods.items():
        ans,c,s=call(eng,b,choices,name,smoke,maxlen=limit)
        if reference is not None and (not torch.equal(s[::4],reference) or res['relative'][::4]!=ans[::4]):
            conflict(dict(check='diagonal',mode=name,answers=ans,previous=res))
            raise AssertionError('diagonal mismatch')
        if reference is None:reference=s[::4].clone()
        if smoke:
            rev,t,u=call(eng,b,choices,name,smoke,reverse=True,maxlen=limit)
            if variant=='share':same_check,delta=compare(c,t)
            else:same_check,delta=c==t,{}
            if rev!=ans or not same_check or not torch.equal(s,u):
                conflict(dict(check='reverse',mode=name,original=ans,back=rev,forward_check=c,reverse_check=t,
                              peak=float((s-u).abs().max())))
                raise AssertionError('reverse mismatch')
            c['reverse']=delta
        res[name]=ans;probes[name]=c
    # Three separate diagonal controls, same nine-position batch width as the intervention.
    raw=predict(eng,b.sparse(choices),limit)
    if smoke:
        x=eng.prefill(b.sparse(choices))[0].float()[::4]
        check=dict(cosine=torch.nn.functional.cosine_similarity(x,reference).tolist(),
                   max_abs=(x-reference).abs().amax(-1).tolist(),same_top1=(x.argmax(-1)==reference.argmax(-1)).tolist())
        assert min(check['cosine'])>.99
    else:check={}
    return dict(reads=res,checks=probes,ordinary=raw,side=side,levels=levels(k),masks=choices,
                user=b.user,pack=b.checks,comparison=check)

def chart(eng,payload,parent,mode,smoke,conflict):
    hw,pair=payload
    h,w=hw
    assert list(hw)==parent['hw'] and parent['layout']==layout(h,w)
    k=parent['layout']['k']
    imgs=[grid_image(x.image()) for x in pair]
    enc=[vision(eng,x,smoke) for x in imgs]
    data=[v[0] for v in enc]
    weights=[v[1].tolist() for v in enc]
    assert weights==parent['weights']
    stamp=[bits(x) for x in data]
    assert stamp==parent['visual']
    result=[]
    for i,(item,q) in enumerate(zip(pair,parent['questions'],strict=True)):
        assert item.row==q['row'] and item.group==q['group'] and i==q['source']
        for flip,old in enumerate(q['results']):
            assert flip==old['flip']
            t=1-2*flip
            choices=masks(k,weights[::t])
            assert choices[4]==old['masks']['split']
            signal=q['signals']['reverse_ll' if flip else 'll']
            side=int(signal['scores'][1]>signal['scores'][0])
            assert side==signal['rank'][0]
            b=One(eng,torch.cat(data[::t]),h,w,item.prompt(),imgs[::t],smoke)
            check_text(b,old)
            y=measure(b,choices,side,mode,24,smoke,conflict)
            result.append(dict(i=i,flip=flip,row=item.row,**y))
    assert len(result)==4
    return dict(visual=stamp,calls=result)

def native(eng,payload,parent,mode,smoke,conflict):
    row,q,raw=payload
    assert row['qid']==parent['qid'] and row['n']==len(raw)==parent['n']
    images=[resize(x) for x in raw]
    encoded=[mp_encode(eng,x,smoke) for x in images]
    values=torch.cat([x[0] for x in encoded])
    weights=torch.cat([x[1] for x in encoded]).tolist()
    stamp=bits(values)
    assert weights==parent['weights'] and stamp==parent['value_sha']
    b=One(eng,values,H,W,cue(q),images,smoke)
    check_text(b,parent)
    order=parent['signals']['ll']['rank']
    pg=sorted(order[:2]);side=pg.index(order[0])
    b.active_pages=pg
    choices=document(384,weights,pg,R)
    assert choices[4]==routed(table(weights,row['n']),order)['two']
    y=measure(b,choices,side,mode,32,smoke,conflict)
    return dict(visual=stamp,calls=[dict(qid=row['qid'],active=pg,**y)])

