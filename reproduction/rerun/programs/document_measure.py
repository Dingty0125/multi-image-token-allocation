"""Original 3B question-likelihood preview, with the same per-page allowance at every length."""
from base64 import b64encode
from time import perf_counter
import torch
from mp_vision import vision
from mp_design import PROMPT,H,W,ranking
from cord_pack import bits,encode
from window_design import digest,rank,selector
from window_selector import separate,question_key
from query_page import likelihood
from document_pdf import describe
from document_inputs import key

K=192
S=H*W


def packed(values):
    x=torch.as_tensor(values,dtype=torch.float32).contiguous()
    assert torch.isfinite(x).all()
    return b64encode(x.cpu().numpy().astype('<f4',copy=False).tobytes()).decode('ascii')


def now():
    torch.cuda.synchronize()
    return perf_counter()


def timed(e,pages,weights,text,maximum):
    """Three single-question forwards per cell after one warmup. No test text is used."""
    synthetic=text.strip()
    while len(encode(e,synthetic))<maximum:
        synthetic+=' '+text.strip()
    assert maximum<=len(encode(e,synthetic))<=512
    out=[]
    for sample in (text.strip(),synthetic):
        k=len(encode(e,sample))
        for b in range(1,5):
            bank=weights[:b]
            row=likelihood(e,pages,bank,H,W,sample,PROMPT,False)
            assert row['steps']==k and row['aligned']
            times=[]
            for _ in range(3):
                start=now()
                x=likelihood(e,pages,bank,H,W,sample,PROMPT,False)
                times.append(now()-start)
                assert x==row
            out.append(dict(batch=b,tokens=k,times=times))
    return out


def control(e,ims,v,bank,text,signal):
    # Preserve the original masked prefix checks with the same batch partition.
    single=[];alt=[];chunks=[]
    for off in range(0,len(ims),4):
        sub=ims[off:off+4]
        data=v[S*off:S*(off+len(sub))]
        masks=[[x-S*off for x in g] for g in bank[off:off+4]]
        target=likelihood(e,data,masks,H,W,text,PROMPT,True)
        assert target['scores']==signal['scores'][off:off+len(sub)]
        assert target['logp']==signal['logp'][off:off+len(sub)]
        spe=separate(e,sub,data,masks,text,target,{})
        alt.extend(spe['scores'])
        chunks.append(spe)
        for ids in masks:
            x=likelihood(e,data,[ids],H,W,text,PROMPT,False)
            single.extend(x['scores'])
    assert len(single)==len(ims)==len(alt)
    # Reverse the order of calls while preserving membership and shape of every batch.
    # Also reverse the page order, which changes the short final batch and can expose
    # finite-precision effects. Map every score back to the original slot before ranking.
    for off in reversed(range(0,len(bank),4)):
        x=likelihood(e,v,bank[off:off+4],H,W,text,PROMPT,True)
        assert signal['logp'][off:off+4]==x['logp']
        assert signal['scores'][off:off+4]==x['scores']
    swap=likelihood(e,v,bank[::-1],H,W,text,PROMPT,True)
    rev=swap['scores'][::-1]
    return dict(single=single,other=alt,ref=chunks,single_top=ranking(single)[0],
                reverse=rev,reverse_top=ranking(rev)[0],repeat_batches=len(chunks),
                other_top=ranking(alt)[0],cosine=signal['first_cos'])


def evaluate(e,images,questions,smoke,maximum):
    # Only ordered images and the visible strings enter inference.
    # smoke and maximum are used only for the held-out development checks.
    a=now()
    hashes=[];visual=[];sal=[];dev=[];features=[];enc=[];io=[]
    for im in images:
        b=now()
        io.append(b-(a if not enc else prev))
        assert im.size==(672,896)
        v,w,check=vision(e,im,smoke)
        enc.append(now()-b)
        features.append(v)
        sal.append(w.tolist())
        hashes.append(describe(im))
        if smoke:dev.append(im)
        visual.append(dict(feature=bits(v),saliency=packed(w),check=check))
        prev=now()
    assert features
    n=len(visual)
    bank=[sorted(k[:K]) for k in rank(sal,n)]
    if smoke:
        assert n>=4
        assert bank[:2]==selector(sal[:2])['large']
    v=torch.cat(features)
    del features
    assert len(v)==n*S
    b=now()
    results=[]
    for q in questions:
        text=q.strip()
        identity=question_key(e,q)
        assert identity['question_sha']==key(q)
        start=now()
        signal=likelihood(e,v,bank,H,W,text,PROMPT,smoke)
        took=now()-start
        assert signal['steps']==identity['words'] and signal['aligned']
        assert signal['visual']==n*K
        assert signal['rank']==ranking(signal['scores'])
        assert signal['rank'][0]==max(range(n),key=signal['scores'].__getitem__)
        checks=control(e,dev,v,bank,text,signal) if smoke else {}
        logp=packed(signal.pop('logp'))
        results.append(dict(visible=identity,original=signal,f32=logp,checks=checks,seconds=took))
    read=now()-b
    assert results
    profile=[]
    if smoke:
        for q,ref in reversed(list(zip(questions,results,strict=True))):
            again=likelihood(e,v,bank,H,W,q.strip(),PROMPT,True)
            assert packed(again.pop('logp'))==ref['f32'] and again==ref['original']
        profile=timed(e,v,bank,questions[0],maximum)
    return dict(pixels=hashes,visual=visual,ids=digest(bank),queries=results,
                encode=enc,io=io,stage=b-a,read=read,total=now()-a,profile=profile)
