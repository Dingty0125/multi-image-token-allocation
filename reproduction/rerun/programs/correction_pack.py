"""One physical mask under 10 positive correction rules. Every selector is an observed parent."""
from vtc.data import grid_image
from correction_reader import Shaped,link,run_verified,Bank
from correction_design import LABELS,fixed
from observed_pack import integer_rank
from observed_design import policy
from polar_design3 import layout,request,parse,pick
from mass_design import things
from chart_vision import vision
from one_gallery import One
from cord_pack import bits
from torch.nn.attention import sdpa_kernel,SDPBackend
import torch,copy

def read_all(e,b,sites,smoke,fail):
    n=b.M;a,d=fixed(n,sites);k=a+d
    ss,trace,meta=link(b.values,n,sites,smoke)
    bank=Shaped(e,b,[sites])
    recipe=[(0,ss[t],t) for t in LABELS]
    y,proof,logits=run_verified(bank,b,recipe,24,smoke,fail)
    if smoke:
        uniform=copy.copy(bank)
        uniform.__class__=Bank
        constant=[(0,a,d),(0,k/2,k/2),(0,2*n*a/k,2*n*d/k),(0,n,n)]
        z,v,u=run_verified(uniform,b,constant,24,smoke,fail)
        assert v['cut']==proof['cut'] and uniform.cache is bank.cache
        # Replicate the four uniform controls with a distinct bias assembly.
        proof['anchor']=z
        proof['cosine']=torch.nn.functional.cosine_similarity(u,logits[:4]).tolist()
        proof['max_error']=(u-logits[:4]).abs().amax(1).tolist()
        proof['same']=(u.argmax(1)==logits[:4].argmax(1)).tolist()
        assert min(proof['cosine'])>.99
    return dict(ids=sites,trace=trace,summary=meta,check=proof,kv=bank.persist,answers=dict(zip(LABELS,y,strict=True)))
def collect(eng,src,hw,pair,imgs,parent,prior,smoke,fail):
    chart=src=='charts'
    h,w=hw;n=h*w
    if chart:imgs=[grid_image(v.image()) for v in pair]
    else:assert (h,w)==tuple(layout(src))
    enc=[vision(eng,v,smoke) for v in imgs]
    parts=[v[0] for v in enc];visual=[bits(a) for a in parts]
    weights=[v[1].tolist() for v in enc]
    assert visual==parent.get('visual',parent.get('value'))==prior['visual'] and weights==parent['weights']
    out=[]
    for f in range(2):
        t=1-2*f
        z=torch.cat(parts[::t])
        if not chart:
            order=parent['orders'][f]
            assert order['flip']==f==prior['orders'][f]['flip']
            masks=things(weights[::t])
            assert masks==prior['orders'][f]['masks']
        for j in range(2 if chart else 4):
            if chart:
                text=pair[j].prompt();ref=parent['questions'][j]['results'][f]
                check=prior['reads'][2*j+f]
                assert check['row']==pair[j].row and check['flip']==ref['flip']==f
            else:
                text=request(src,pair,j//2,j%2)
                ref=order['prompts'][j]
                check=prior['orders'][f]['cases'][j]
            b=One(eng,z,h,w,text,imgs[::t],smoke)
            assert b.user==ref['user']==check['user']
            assert all(b.checks[nm]==ref['pack'][nm]==check['pack'][nm] for nm in ('pos_sha','text_sha','start','end','full_len'))
            if chart:
                probe=integer_rank(b)
                assert probe==check['weights']
                meta=policy(probe,weights[::t],n)
                assert meta==check['policy'] and meta['original']==ref['masks']['native']
                pos=meta['masks'][0];picked=None
            else:
                actual,name,neg=parse(text)
                assert name==ref['name'] and actual==src
                r=order['signals'][name]['yn' if src=='photo' else 'll']['scores']
                picked=pick(r,neg)
                pos=masks[8*(1-picked)]
            y=read_all(eng,b,pos,smoke,fail)
            out.append(dict(user=b.user,pack=b.checks,f=f,j=j,picked=picked,**y))
    return dict(visual=visual,hw=hw,reads=out)
