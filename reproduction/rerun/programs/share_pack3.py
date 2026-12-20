"""Two delivery channels and a repeated nine-response reference, always in corresponding display order."""
import torch
from share_check import compare
from cord_pack import bits
from chart_vision import vision
from polar_design3 import layout,base,request,quota
from relay_design import ordinal
from sweep_run2 import verify_pack
from one_gallery import One
from mass_design import things,ACTIVE,REF,ZERO
from share_reader2 import decode,MODES
from sweep_design import ROUTE

def specs(src,items,parent,hints):
    suffix=base(src,items)
    for j,row in enumerate(parent['prompts']):
        yield request(src,items,j//2,j%2),row,[row['answers'][s] for s in ROUTE]
    yield suffix,parent['removed'],parent['removed']['answers']
    for j,row in enumerate(hints['hints']):
        yield ordinal(j,suffix),row,row['answers']

def run(eng,images,source,rows,parent,relay,smoke,conflict):
    h,w=layout(source)
    enc=[vision(eng,img,smoke) for img in images]
    vv=[v[0] for v in enc];weights=[v[1].tolist() for v in enc]
    assert weights==parent['weights'] and [bits(v) for v in vv]==parent['value']==relay['visual']
    out=[];batches=0
    for flip,(display,hints) in enumerate(zip(parent['orders'],relay['orders'],strict=True)):
        assert display['flip']==flip==hints['flip']
        t=1-2*flip
        vals=torch.cat(vv[::t])
        ordered=weights[::t];choices=things(ordered);native=quota(ordered)
        assert all(choices[z]==native[a] for z,a in zip(ZERO,REF))
        cases=[]
        for j,(text,prev,ref) in enumerate(specs(source,rows,display,hints)):
            b=One(eng,vals,h,w,text,images[::t],smoke)
            verify_pack(b,prev)
            answers={};checks={};before=None;diag=None
            if smoke:
                before=b.decode(native);batches+=1
                if before!=ref:
                    conflict(dict(flip=flip,j=j,key='parent',first=ref,second=before))
                    raise AssertionError('original replay disagreement saved')
            for mode in MODES:
                ans,c,sc=decode(eng,b,choices,mode,smoke);batches+=1
                answers[mode]=ans
                if diag is not None and (not torch.equal(sc[::4],diag) or answers['relative'][::4]!=ans[::4]):
                    conflict(dict(flip=flip,j=j,key='equal_bias',values=answers))
                    raise AssertionError('diagonal disagreement saved')
                diag=sc[::4].clone()
                if smoke:
                    back,s,u=decode(eng,b,choices,mode,True,True);batches+=1
                    same,error=compare(c,s)
                    if back!=ans or not same or not torch.equal(sc,u):
                        conflict(dict(flip=flip,j=j,key=mode,first=ans,second=back,forward_check=c,reversed_check=s,peak=float((sc-u).abs().max())))
                        raise AssertionError('reversed disagreement saved')
                    c['reverse']=error
                    if mode=='relative':
                        x=eng.prefill(b.sparse(choices))[0].float()[::4]
                        c['cosine']=torch.nn.functional.cosine_similarity(x,diag).tolist()
                        c['max_abs']=(x-diag).abs().amax(-1).tolist()
                        c['same_top1']=(x.argmax(-1)==diag.argmax(-1)).tolist()
                        assert min(c['cosine'])>.99
                checks[mode]=c
            assert len(ref)==9
            cases.append(dict(user=b.user,pack=b.checks,answers=answers,checks=checks,
                              native_changes=[{q:v for q,v in answers['relative'][a].items() if q!='first'}!=ref[z] for a,z in zip(ZERO,REF)]))
        assert len(cases)==7
        out.append(dict(flip=flip,masks=choices,cases=cases))
    assert batches==(126 if smoke else 56)
    return dict(orders=out,visual=[bits(v) for v in vv],batches=batches)





