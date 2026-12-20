"""Question-agnostic mask bank, per-prompt continuations and execution checks."""
import time
from hashlib import sha256
import torch
from mp_design import H,W,cue
from one_gallery import One
from window_selector import encode_pages,question_key
from balanced_pack import answer
from cord_pack import bits
from retained_bank import Bank
from channel_design import COST,COUNTS,ACTIONS,DIAGONAL,RECIPES,supports


def timer(e):
    torch.cuda.synchronize(e.device)
    return time.perf_counter()


def identity(e,b,text):
    assert b.ids[0,b.l:b.r].tolist()==b.user
    return dict(ids_sha=bits(b.ids),input_sha=bits(b.x),
                user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
                user_count=len(b.user),pack=b.checks,**question_key(e,text))


def physical(b,masks):
    pack={}
    audits={}
    for k in ACTIONS:
        chosen=masks[k]
        x,p=b.sparse([chosen])
        ix=b.vi[torch.tensor(chosen,device=b.device)]
        keep=torch.cat([ix,b.non]).sort().values
        cut=b.l-b.N+COST
        assert cut==402 and b.N==1536 and b.M==768
        assert torch.equal(keep[cut:],torch.arange(b.l,b.x.shape[1],device=b.device))
        assert torch.equal(x,b.x[:,keep]) and torch.equal(p,b.pos[:,:,keep])
        assert x.shape[1]==p.shape[-1]==COST+len(b.non)
        pack[k]=(x,p)
        audits[k]=dict(seq=x.shape[1],cut=cut,pos=bits(p),prefix=bits(p[:,:,:cut]))
    return pack,audits


def freeze(bank):
    audit=[]
    for layer in bank.cache.layers:
        a,b=layer.keys,layer.values
        assert a.shape==b.shape and a.shape[0]==3 and a.shape[2]==bank.cut
        assert a.dtype==b.dtype==torch.bfloat16
        audit.append(dict(shape=list(a.shape),keys=bits(a),values=bits(b)))
    assert len(audit)==bank.depth
    assert bank.persist%3==0
    return dict(layers=audit,total_bytes=bank.persist,per_prefix=bank.persist//3,
                prefix=bits(bank.x),pos=bits(bank.p),source=bits(bank.tags),cut=bank.cut)


def capture(e,b,bank,reverse):
    """Every step at the full width. Trim each recorded row separately at its first stop."""
    rows=[]
    first=[]
    size=len(RECIPES)
    suffix=b.pos[:,:,b.l:].expand(-1,size,-1)
    def before(mod,args,kw):
        step=len(rows)
        assert not args and kw['use_cache'] and kw['logits_to_keep']==1
        z=kw['past_key_values']
        assert z is not bank.cache
        if step:
            assert torch.equal(kw['input_ids'][:,0],rows[-1][0])
            expected=suffix[:,:,-1:]+step
            assert z.get_seq_length()==bank.cut+suffix.shape[2]+step-1
        else:
            assert z.get_seq_length()==bank.cut
            for parent,copy in zip(bank.cache.layers,z.layers,strict=True):
                for src,t in ((parent.keys,copy.keys),(parent.values,copy.values)):
                    assert t.shape[0]==size and t.data_ptr()!=src.data_ptr()
                    projected=src.repeat_interleave(3,dim=0)
                    assert torch.equal(t,projected.flip(0) if reverse else projected)
            assert torch.equal(kw['inputs_embeds'],b.x[:,b.l:].expand(size,-1,-1))
            expected=suffix
        assert torch.equal(kw['position_ids'],expected)
    def after(mod,args,output):
        t=output.logits[:,-1].float()
        assert t.shape[0]==size
        if not rows:first.append(t)
        y=t.argmax(-1)
        a,i=t.topk(2,dim=-1)
        rows.append((y,a[:,0]-a[:,1],i,torch.isfinite(t).all()))
    pre=e.net.register_forward_pre_hook(before,with_kwargs=True)
    post=e.net.register_forward_hook(after)
    try:
        values,info,z=bank.run(b,list(RECIPES),limit=32,smoke=True,reverse=reverse)
    finally:
        pre.remove()
        post.remove()
    assert torch.equal(z,first[0].flip(0) if reverse else first[0])
    assert len(rows)==info['steps'] and len(values)==size==9
    y,gap,top,valid=(torch.stack(r) for r in zip(*rows,strict=True))
    assert valid.all() and torch.isfinite(gap).all() and (gap>=0).all()
    assert torch.all((y==top[:,:,0])|(gap==0))
    seq=y.T.contiguous()
    plain=e.unpack(seq)
    if reverse:plain=plain[::-1]
    for i,r in enumerate(values):
        row=size-1-i if reverse else i
        n=r['generated']
        assert 1<=n<=len(rows) and plain[i].items()<=r.items()
        tokens=seq[row,:n].tolist()
        assert not (set(tokens[:-1])&set(e.eos))
        assert r['capped']==(tokens[-1] not in e.eos)
        assert not r['capped'] or n==32
        assert r['margin']==float(gap[0,row])
        r.update(tokens=tokens,gaps=gap[:n,row].tolist(),top=top[:n,row].tolist())
    assert info['hooks']==bank.depth*len(rows) and info['verified']==bank.depth*2
    return dict(answers=values,checks=info,first=bits(z)),z


def original(e,packed,z):
    """Capture the first logits from the same ordinary unsplit continuation that is decoded."""
    controls={}
    diagnostics={}
    for k,i in zip(ACTIONS,DIAGONAL,strict=True):
        first=[]
        def save(mod,a,output):
            if not first:first.append(output.logits[0,-1].float())
        hook=e.net.register_forward_hook(save)
        try:r=answer(e,packed[k])
        finally:hook.remove()
        a,=first
        assert a.shape==z[i].shape and int(a.argmax())==r['tokens'][0]
        c=float(torch.nn.functional.cosine_similarity(a,z[i],dim=0))
        diagnostics[k]=dict(cosine=c,maximum=float((a-z[i]).abs().max()),first=bits(a))
        controls[k]=r
    return controls,diagnostics


def run(e,images,texts,dev,trace):
    assert len(images)==2 and len(set(texts))==len(texts)==4
    assert all(im.size==(672,896) for im in images)
    start=timer(e)
    trace['stage']='encode'
    values,meta=encode_pages(e,images,dev)
    enc=timer(e)
    masks=supports(meta['weights'])
    options=[masks[k] for k in ACTIONS]
    contexts=[]
    out=[]
    for j,text in enumerate(texts):
        trace.update(stage='assembly',prompt=j)
        b=One(e,values,H,W,cue(text),images,dev)
        packed,shapes=physical(b,masks)
        out.append(dict(prompt=identity(e,b,text),shapes=shapes))
        contexts.append((b,packed))
    ready=timer(e)
    trace.update(stage='prefix')
    bank=Bank(e,contexts[0][0],options)
    stamp=freeze(bank)
    built=timer(e)
    heads=[]
    for j,(b,_) in enumerate(contexts):
        trace.update(stage='continuation',prompt=j)
        rec,logits=capture(e,b,bank,False)
        out[j].update(rec)
        heads.append(logits)
    assert freeze(bank)==stamp
    del bank
    done=timer(e)
    if dev:
        trace.update(stage='reverse')
        bank=Bank(e,contexts[-1][0],options)
        assert stamp==freeze(bank)
        for j in range(3,-1,-1):
            b,packed=contexts[j]
            trace.update(stage='reverse',prompt=j)
            replay,z=capture(e,b,bank,True)
            trace.update(forward=out[j],reverse=replay,maximum=float((z-heads[j]).abs().max()))
            assert replay.items()<=out[j].items() and torch.equal(z,heads[j])
            trace.update(stage='native')
            ordinary,diagnostics=original(e,packed,z)
            out[j].update(native=ordinary,diagnostics=diagnostics,reverse=True)
            assert min(t['cosine'] for t in diagnostics.values())>.99
        assert freeze(bank)==stamp
    finish=timer(e)
    times=dict(encode=enc-start,prepare=ready-enc,prefill=built-ready,
               continue_s=done-built,main=done-start,control=finish-done if dev else 0.)
    return dict(metadata=meta,mask=masks,bank=stamp,records=out,timing=times)
