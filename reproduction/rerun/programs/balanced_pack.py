"""One uncached, unweighted reading at every displayed action and unique question."""
from hashlib import sha256
import torch
from mp_design import H,W,cue
from one_gallery import One
from mp_vision import vision
from native_pairs_design import masks
from cord_pack import bits
from bundle_pack import user_template
from ordinary_proof3 import official
from balanced_design import design,distinct


def answer(e,packed):
    """Capture all top-two gaps without changing the engine's argmax or EOS rule."""
    steps=[]
    def before(module,args,kw):
        step=len(steps)
        assert not args and kw['use_cache']
        if step==0:
            assert kw.get('past_key_values') is None and kw.get('input_ids') is None
            assert kw['inputs_embeds'] is packed[0]
            expected=packed[1]
        else:
            assert kw.get('inputs_embeds') is None and kw['input_ids'].shape==(1,1)
            assert kw['past_key_values'].get_seq_length()==packed[0].shape[1]+step-1
            expected=packed[1][:,:,-1:]+step
        actual=kw['position_ids']
        assert torch.equal(actual,expected[0] if actual.ndim==2 else expected)
    def capture(module,args,output):
        t=output.logits[:,-1].float()
        assert t.shape[0]==1
        v,i=t[0].topk(2)
        steps.append((v[0]-v[1],i,torch.isfinite(t).all()))
    pre=e.net.register_forward_pre_hook(before,with_kwargs=True)
    hook=e.net.register_forward_hook(capture)
    try:
        pf=e.prefill(packed)
        assert pf[1].get_seq_length()==packed[0].shape[1]
        tokens=e.decode(pf,32)
    finally:
        hook.remove()
        pre.remove()
    assert pf[1].get_seq_length()==packed[0].shape[1]+len(steps)-1
    r,=e.unpack(tokens)
    assert 1<=len(steps)==r['generated']==tokens.shape[1]<=32
    diff,indices,good=(torch.stack(t) for t in zip(*steps,strict=True))
    assert good.all() and torch.isfinite(diff).all() and (diff>=0.).all()
    assert torch.all((tokens[0]==indices[:,0])|(diff==0.))
    r.update(tokens=tokens[0].tolist(),gaps=diff.tolist(),top=indices.tolist(),margin=float(diff[0]))
    assert not set(r['tokens'][:-1]).intersection(e.eos)
    assert r['capped']==(r['tokens'][-1] not in e.eos)
    assert not r['capped'] or len(steps)==32
    return r


def full_control(e,images,prompt,b,smol,old,record):
    separate=answer(e,(b.x,b.pos))
    record.update(dense=separate,prior=old)
    assert all(separate[k]==v for k,v in old.items())
    if smol:
        full=b
        manual=separate
        assert b.x.shape[1]==len(b.non)+810
    else:
        inp=e.proc(text=[user_template(e,prompt,2)],images=images,do_resize=False,padding=False,
                   return_tensors='pt')
        pix=inp.pixel_values.to(e.device)
        grid=inp.image_grid_thw.to(e.device)
        assert grid.tolist()==[[1,2*H,2*W]]*2
        assert torch.equal(pix,torch.cat([e.pixels(img)[0] for img in images]))
        joint=torch.cat(e.net.get_image_features(pix,grid))
        full=One(e,joint,H,W,prompt,images,True)
        assert torch.equal(full.ids,b.ids) and torch.equal(full.pos,b.pos)
        assert full.checks==b.checks
        manual=answer(e,(full.x,full.pos))
    record['manual']=manual
    z=official(e,images,prompt,smol,full,manual,32)
    record['stock']=z
    assert z['top1'] and z['cos']>.99 and z['same'] and z['exact_vision']
    assert z['manual']==z['generated']==manual['tokens']
    assert z['official_x']==z['manual_x']==bits(full.x)
    return dict(dense=separate,manual=manual,stock=z,single_sha=bits(b.x),stock_sha=bits(full.x))


def execute(e,b,keys,bank,trace):
    outputs={};shapes={}
    for k in keys:
        trace['action']=k
        ids=bank[k]
        x,pos=b.sparse([ids])
        target=torch.tensor(ids,dtype=torch.long,device=b.device)
        keep=torch.cat((b.vi[target],b.non)).sort().values
        cut=b.l-b.N+len(ids)
        assert torch.equal(keep[cut:],torch.arange(b.l,b.x.shape[1],device=b.device))
        assert x.shape[1]==len(ids)+len(b.non)
        assert torch.equal(pos,b.pos[:,:,keep]) and torch.equal(x,b.x[:,keep])
        assert torch.equal(pos[:,:,-1],b.pos[:,:,-1])
        shapes[k]=dict(seq=x.shape[1],cut=cut,pos=bits(pos),prefix=bits(pos[:,:,:cut]))
        outputs[k]=answer(e,(x,pos))
    return outputs,shapes


def gallery(e,images,requests,prior,smol,smoke,extra,trace):
    assert len(images)==2 and all(img.size==(672,896) for img in images)
    assert len(requests)==len(prior['questions']) and requests
    assert smoke==bool(extra)
    identifiers=[sha256(text.encode()).hexdigest() for _,text in requests]
    mapping=distinct(identifiers)
    n=len(set(mapping))
    meta=prior['metadata']
    if smol:
        from alt_smol import Gallery,Alt
        g=Gallery(e,images,cue(requests[0][1]),smoke)
        assert g.summary==meta['vision']
        weights=None
        visual=g.summary['visual']
        build=lambda prompt:Alt(g,prompt,smoke)
    else:
        encoded=[vision(e,img,smoke) for img in images]
        weights=[q[1].tolist() for q in encoded]
        values=torch.cat([q[0] for q in encoded])
        visual=[bits(q[0]) for q in encoded]
        assert visual==meta['visual'] and weights==meta['weights']
        assert [q[2] for q in encoded]==meta['vision']
        build=lambda prompt:One(e,values,H,W,prompt,images,smoke)
    assert masks(weights)==prior['plan'] and len(visual)==2
    bank=design(n,weights,extra)
    rows=[];seen={};prefixes={}
    for t,((qid,text),r) in enumerate(zip(requests,prior['questions'],strict=True)):
        trace.update(row=t,stage='prompt')
        assert r['qid']==qid and identifiers[t]==r['question_sha'] and text.strip()
        prompt=cue(text.strip())
        b=build(prompt)
        assert b.checks==r['pack'] and len(b.user)==r['words']
        h=sha256(str(b.user).encode('ascii')).hexdigest()
        assert h==r['user_sha']
        signature=(text,prompt,bits(b.ids),bits(b.pos),bits(b.x))
        u=mapping[t]
        if u in seen:
            assert seen[u]==signature
            continue
        seen[u]=signature
        assert u==len(rows)
        if smoke:
            trace['stage']='stock'
            dev=full_control(e,images,prompt,b,smol,r['dense'],trace)
        else:dev={}
        trace['stage']='direct'
        results,shapes=execute(e,b,list(bank),bank,trace)
        for key,a in shapes.items():
            assert prefixes.setdefault(key,a['prefix'])==a['prefix']
        if smoke:
            trace['stage']='reverse'
            again,replay=execute(e,b,list(reversed(bank)),bank,trace)
            trace.update(forward=results,reverse=again)
            assert again==results and replay==shapes
            dev['reverse']=again
        rows.append(dict(qid=qid,question_sha=identifiers[t],user_sha=h,pack=b.checks,
                         ids_sha=signature[2],input_sha=signature[4],shapes=shapes,answers=results,controls=dev))
    assert len(rows)==n
    return dict(visual=visual,mask=bank,aliases=mapping,records=rows)
