"""Two independent per-page caches. The question scorer and reader both fork the image state."""
from hashlib import sha256
from time import perf_counter
import torch
from cord_pack import encode,bits
from mp_design import H,W,PROMPT,cue,ranking
from one_gallery import One
from query_page import view,likelihood
from balanced_pack import answer
from session_core import Prefix,cached_answer
from session_pack import assemble,distances
from window_selector import encode_pages,question_key
from bank_design import ACTIONS,select


def frame(e,prompt):
    complete=e.template(prompt)
    before,after=complete.split(prompt)
    prefix=encode(e,before)
    rest=encode(e,prompt+after)
    assert prefix+rest==encode(e,complete)
    assert prefix.count(e.image_id)==1 and prefix[-2]==e.image_id and len(prefix)==17
    assert e.image_id not in rest
    return prefix,rest


def page(e,values,mask,inspect):
    head,rest=frame(e,PROMPT)
    x,p=e.pack(e.text(PROMPT),[view(values,mask,H,W)])
    n=len(head)-1+len(mask)
    assert n==400 and x.shape[1]==n+len(rest)==423
    assert int(p[0,0,n-1])==15+max(H,W)
    return Prefix(e,x[:,:n],p[:,:,:n],inspect=inspect)


def extend(e,parent,ids):
    assert parent.n==400 and parent.first is None and parent.rows==1
    tokens=torch.tensor([ids],device=e.device,dtype=torch.long)
    x=e.net.get_input_embeddings()(tokens)
    p=parent.last+torch.arange(1,len(ids)+1,device=e.device)[None,None,:]
    return x,p


def single(e,values,image,j,mask,prompt,dev):
    v=values[j*768:(j+1)*768]
    b=One(e,v,H,W,prompt,[image],dev)
    assert b.l==784 and len(b.user)>0
    x,p=b.sparse([mask])
    ix=torch.tensor(mask,device=e.device,dtype=torch.long)
    assert torch.equal(x[:,15:399],v[ix][None])
    start=p[:,:,15:399]-15
    assert not start[0].any() and torch.equal(start[1,0],ix//W) and torch.equal(start[2,0],ix%W)
    assert torch.equal(p[:,:,399:],b.pos[:,:,b.l-1:])
    xx,pp=e.pack(e.text(prompt),[view(v,mask,H,W)])
    assert torch.equal(x,xx) and torch.equal(p,pp)
    head,tail=frame(e,prompt)
    assert head==frame(e,PROMPT)[0] and x.shape[1]==400+len(tail)
    return (x,p),dict(cut=400,pos=bits(p),prefix=bits(p[:,:,:400]),seq=x.shape[1],
                 features=bits(v[ix]),ids=bits(b.ids),input_sha=bits(x),pack=b.checks)


def conditional(e,parent,text,reference=None):
    ids=encode(e,text)
    n=len(ids)
    assert 0<n<=512 and e.image_id not in ids
    assert encode(e,e.template(PROMPT)+text)==encode(e,e.template(PROMPT))+ids
    body=frame(e,PROMPT)[1]
    x,p=extend(e,parent,body+ids)
    state=parent.fork()
    out=e.net(inputs_embeds=x,position_ids=p,past_key_values=state,use_cache=True,
              return_dict=True,logits_to_keep=n+1)
    assert out.past_key_values.get_seq_length()==parent.n+x.shape[1]
    z=out.logits[0,:n].float()
    assert z.shape[0]==n and out.logits.shape[1]==n+1
    idx=torch.tensor(ids,device=e.device,dtype=torch.long)
    prob=z.log_softmax(-1).gather(-1,idx[:,None])[:,0]
    assert torch.isfinite(prob).all()
    check={}
    if reference is not None:
        # A different path builds a full input using the original sparse position grid.
        u,v=reference
        parent.check(u,v)
        assert torch.equal(x[:,:len(body)],u[:,400:]) and torch.equal(p[:,:,:len(body)],v[:,:,400:])
        seq=torch.cat((u,e.net.get_input_embeddings()(idx)[None]),1)
        pos=torch.cat([v]+[v[:,:,-1:]+t for t in range(1,n+1)],-1)
        assert torch.equal(seq[:,400:],x) and torch.equal(pos[:,:,400:],p)
        full=e.net(inputs_embeds=seq,position_ids=pos,use_cache=False,return_dict=True,
                   logits_to_keep=0).logits[0,u.shape[1]-1:-1].float()
        assert full.shape==z.shape and torch.isfinite(full).all()
        # Independently reconstruct conditional targets using all suffix rows, including n=1.
        direct=e.net(input_ids=torch.tensor([body+ids],device=e.device),position_ids=pos[:,:,400:],
               past_key_values=parent.fork(),use_cache=True,return_dict=True,
               logits_to_keep=0).logits[0,len(body)-1:-1].float()
        def pick(log):return log[torch.arange(n,device=e.device),idx]-log.logsumexp(-1)
        alignment=float((pick(direct)-prob).abs().max())
        cos=torch.nn.functional.cosine_similarity(full,z,dim=-1)
        check=dict(first=float(cos[0]),all_min=float(cos.min()),alignment=alignment,
                   max_diff=float((pick(full)-prob).abs().max()),unbroken=pick(full).tolist())
        assert alignment<.0001 and check['first']>.99
    return prob,check


def split(e,pools,text,proof=None):
    pair=[conditional(e,b,text,None if proof is None else proof[j]) for j,b in enumerate(pools)]
    prob=torch.stack([p for p,_ in pair])
    scores=prob.mean(-1).tolist()
    out=dict(steps=prob.shape[1],rank=ranking(scores),logp=prob.tolist(),scores=scores)
    if proof is not None:out['checks']=[c for _,c in pair]
    return out


def control(e,packed,val,logits,trace):
    unsplit=answer(e,packed)
    reference=e.prefill(packed)[0].float()
    assert torch.isfinite(reference).all() and int(reference.argmax())==unsplit['tokens'][0]
    detail=dict(full=unsplit,same=val==unsplit,same_ids=val['tokens']==unsplit['tokens'],
                top1=val['tokens'][0]==unsplit['tokens'][0],
                cos=float(torch.nn.functional.cosine_similarity(logits,reference)),
                maximum=float((logits-reference).abs().max()))
    trace.update(unsplit=detail,split=val)
    assert detail['cos']>.99
    return detail


def actions(e,values,images,text,masks,local,wide,dev):
    prompt=cue(text.strip())
    pair=One(e,values,H,W,prompt,images,dev)
    pair_data,n,pair_shape=assemble(pair,wide)
    assert n==786
    all_values=[single(e,values,images[j],j,local[j],prompt,dev) for j in range(2)]
    meta=dict(ids_sha=bits(pair.ids),input_sha=bits(pair.x),pack=pair.checks,
              user_sha=sha256(str(pair.user).encode('ascii')).hexdigest(),user_count=len(pair.user))
    for j,(x,_) in enumerate(all_values):
        v=x[0][:,15:399]
        assert torch.equal(v,values[masks[j]][None])
        # Before each image there is an opening token, after each a closing token.
        i=15+386*j
        assert torch.equal(pair_data[0][:,i:i+384],v)
        assert torch.equal(pair_data[0][:,786:],x[0][:,400:])
    return dict(zip(ACTIONS,all_values+[(pair_data,pair_shape)],strict=True)),meta


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def gallery(e,images,queries,aliases,with_wide,dev,trace):
    # Deployment has one read per query. The experiment enumerates both possible routes.
    start=clock()
    values,meta=encode_pages(e,images,False)
    masks,local,wide=select(meta['weights'])
    parents=[page(e,values,a,True) for a in masks]
    keys=ACTIONS if with_wide else ACTIONS[:2]
    prompts=[]
    rows=[]
    for i,text in enumerate(queries):
        trace.update(stage='forward',query=i)
        packed,header=actions(e,values,images,text,masks,local,wide,False)
        prompts.append(packed)
        if i==0 and with_wide:
            x,p=packed['wide'][0]
            parents.append(Prefix(e,x[:,:786],p[:,:,:786]))
        signal=split(e,parents[:2],text.strip())
        unsplit=likelihood(e,values,masks,H,W,text.strip(),PROMPT)
        assert unsplit['aligned'] and unsplit['visual']==768
        rec=dict(**question_key(e,text),**header,split=signal,full=unsplit,drift=distances(unsplit,signal),
                 answers={},shapes={k:v[1] for k,v in packed.items()},controls={})
        rows.append(rec)
        for k,parent in zip(keys,parents,strict=True):
            trace.update(stage='read',action=k)
            result,_=cached_answer(e,parent,packed[k][0])
            rec['answers'][k]=result
    audit=[u.finish() for u in parents]
    measured=clock()-start
    probes={}
    if dev:
        # Check against stock layouts, including independently re-encoded visual features.
        assert with_wide and len(queries)==4
        v,m=encode_pages(e,images,True)
        assert torch.equal(v,values) and m['visual']==meta['visual'] and m['weights']==meta['weights']
        trace.update(stage='proof')
        proof=[single(e,v,images[j],j,local[j],PROMPT,True)[0] for j in range(2)]
        rebuilt=[page(e,v,a,True) for a in masks]
        x,p=prompts[-1]['wide'][0]
        rebuilt.append(Prefix(e,x[:,:786],p[:,:,:786]))
        assert [a.audit for a in rebuilt]==audit
        one=split(e,rebuilt[:2],'A',proof)
        assert one['steps']==1
        probes=dict(one=one,vision=m)
        for i in reversed(range(4)):
            text=queries[i]
            r=rows[i]
            trace.update(stage='reverse',query=i)
            ref,h=actions(e,v,images,text,masks,local,wide,True)
            for k in ('ids_sha','input_sha','user_sha','user_count'):assert r[k]==h[k]
            for j in reversed(range(3)):
                k=keys[j]
                trace.update(action=k)
                orig=prompts[i][k][0]
                assert all(torch.equal(a,b) for a,b in zip(orig,ref[k][0],strict=True))
                val,logits=cached_answer(e,rebuilt[j],ref[k][0])
                assert val==r['answers'][k]
                r['controls'][k]=control(e,orig,val,logits,trace)
            check=split(e,rebuilt[:2],text.strip(),proof)
            r['checks']=check.pop('checks')
            assert check==r['split']
        assert [u.finish() for u in rebuilt]==audit
        # The site and embedding payload must agree with the earlier development trace.
        meta=m
    return dict(metadata=meta,mask=wide,local=local,aliases=aliases,records=rows,
                prefixes=audit,measured=measured,probes=probes)


def exchange(a,b):
    for k in ('weights','visual','vision'):assert a['metadata'][k]==b['metadata'][k][::-1]
    assert a['local']==b['local'][::-1] and a['prefixes'][:2]==b['prefixes'][:2][::-1]
    for x,y in zip(a['records'],b['records'],strict=True):
        for k in ('encoded','question_sha','ids_sha','user_sha','pack','words'):assert x[k]==y[k]
        for k in ('split','full'):
            for field in ('scores','logp'):assert x[k][field]==y[k][field][::-1]
        for f in ('answers','shapes'):
            for j,k in enumerate(ACTIONS[:2]):assert x[f][k]==y[f][ACTIONS[1-j]]
    return True
