"""Literal, forced-page, retrieval and direct readout arms sharing one fixed set of encoded pages."""
import torch,io,time
from PIL import Image,ImageOps
from mp_design import H,W,R,cue,PROMPT,supported,wrong,grade,budget,table,routed
from mp_vision import vision
from query_page import view,likelihood,binary,relevance
from one_gallery import One
from bundle_pack import predict
from cord_pack import bits
from collections import defaultdict

def resize(raw):
    with Image.open(io.BytesIO(raw)) as im:
        x=ImageOps.exif_transpose(im).convert('RGB')
        return ImageOps.pad(x,(W*28,H*28),method=Image.Resampling.BICUBIC,color='white',centering=(.5,.5))

def timestamp(device):
    if device.type=='cuda':torch.cuda.synchronize()
    return time.perf_counter()

def reads(b,groups,singles,smoke):
    eng=b.eng
    cache={}; layout=defaultdict(list); keys={}
    for compact,plans in enumerate([groups,singles]):
        for name,ids in plans.items():
            assert len(ids)==len(set(ids)) and ids==sorted(ids)
            key=(compact,tuple(ids))
            assert name not in keys
            keys[name]=key
            if key not in cache:
                layout[(compact,len(ids))].append(key)
                cache[key]=None
    checks={}
    for (compact,k),keys0 in layout.items():
        size=1 if k>R else 4
        for i in range(0,len(keys0),size):
            items=keys0[i:i+size]
            if compact:
                plan=[view(b.values,list(t[1]),H,W) for t in items]
                x,p=eng.pack(eng.text(b.prompt),plan)
            else:
                x,p=b.sparse([list(t[1]) for t in items])
            got=predict(eng,(x,p),32)
            assert len(got)==len(items)
            if smoke and len(items)>1:
                back=predict(eng,(x.flip(0),p.flip(1)),32)[::-1]
                assert got==back
            for j,t in enumerate(items):
                cache[t]=got[j]
                checks[t]=[len(items),x.shape[1]-k]
    return {name:cache[t] for name,t in keys.items()},{name:checks[t] for name,t in keys.items()}

def evaluate(eng,row,question,raw,smoke):
    tick=lambda:timestamp(eng.device)
    n=row['n']
    assert len(raw)==n
    now=tick();images=[resize(x) for x in raw];pre=tick()
    encoded=[vision(eng,x,smoke) for x in images]
    values=torch.cat([x[0] for x in encoded])
    w=torch.cat([x[1] for x in encoded]).tolist()
    assert len(values)==n*R
    bank=table(w,n);p=budget(n)
    encoded_time=tick()
    original=question.strip()
    prompt=cue(original)
    b=One(eng,values,H,W,prompt,images,smoke)
    packed=tick()
    ll=likelihood(eng,values,bank['preview'],H,W,original,PROMPT,smoke)
    done_ll=tick()
    yn=binary(eng,values,bank['preview'],H,W,supported(original))
    done_yn=tick()
    direct,checks=relevance(b,p['total'],smoke)
    for method in ('grid','balanced','vit'):direct[method]=bank[method]
    before=tick()
    dense,=predict(eng,(b.x,b.pos),32)
    after=tick()
    groups=dict(direct);singles={}
    # Routing choices were finalized above. The annotated page and wrong-page controls only enter here.
    t=row['page']
    for name,result in [('ll',ll),('yn',yn)]:
        plans=routed(bank,result['rank'])
        groups.update({name+'.'+k:v for k,v in plans.items()})
        for mode in ('early','pure'):singles[name+'.single_'+mode]=plans[mode]
    for mode in ('early','pure','restricted'):
        groups['ref.'+mode]=bank[mode][t]
        if mode!='restricted':singles['ref.single_'+mode]=bank[mode][t]
    groups['wrong']=bank['early'][wrong(t,n)]
    groups['first']=bank['early'][0]
    singles['literal']=list(range(t*R,(t+1)*R))
    masks=groups|singles
    got,batches=reads(b,groups,singles,smoke)
    got['dense']=dense;batches['dense']=[1,len(b.non)]
    end=tick()
    for m,a in got.items():
        a.update(grade(a['pred'],row['labels']))
    return dict(qid=row['qid'],doc=row['doc'],n=n,source=t,prompt_tokens=len(b.user),pack=b.checks,
        value_sha=bits(values),weights=w,vision=[v[2] for v in encoded],preview=bank['preview'],
        checks=checks,signals=dict(ll=ll,yn=yn),direct=direct,answers=got,batches=batches,
        sizes={m:len(v) for m,v in masks.items()},target_counts={m:sum(v//R==t for v in mask) for m,mask in masks.items()},
        time=dict(resize=pre-now,vision=encoded_time-pre,assembly=packed-encoded_time,
                  ll=done_ll-packed,yn=done_yn-done_ll,direct=before-done_yn,dense=after-before,reads=end-after))
