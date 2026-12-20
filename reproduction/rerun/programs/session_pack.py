"""Replay the signed source on the same requests, keeping every decoder fork independent."""
from hashlib import sha256
import torch
from cord_pack import bits,encode
from mp_design import PROMPT,H,W,cue
from one_gallery import One
from query_page import likelihood,view
from balanced_pack import answer
from window_proof import stock
from window_selector import question_key,encode_pages
from session_design import masks,CACHED,DIRECT,COLUMNS
from session_core import scorer,ask,Prefix,cached_answer


def distances(old,new):
    a=torch.tensor(old['logp'],dtype=torch.float64)
    b=torch.tensor(new['logp'],dtype=torch.float64)
    assert a.shape==b.shape==(2,old['steps'])
    return dict(diff=float((a-b).abs().max()),
                mean=max(abs(x-y) for x,y in zip(old['scores'],new['scores'],strict=True)),
                changed=old['rank'][0]!=new['rank'][0])


def inspect_scorer(e,values,bank,text,pool,actual):
    # Full unsplit, redundant reconstruction of every conditional distribution.
    x,p=e.pack(e.text(PROMPT),[view(values,y,H,W) for y in bank])
    assert bits(x)==pool.audit['hidden'] and bits(p)==pool.audit['pos']
    u=encode(e,text)
    ids=torch.tensor(u,device=e.device)
    z=e.net.get_input_embeddings()(ids)
    joined=torch.cat((x,z[None].expand(2,-1,-1)),1)
    pos=torch.cat([p]+[p[:,:,-1:]+j for j in range(1,len(u)+1)],-1)
    logits=e.net(inputs_embeds=joined,position_ids=pos,
                 use_cache=False,return_dict=True,logits_to_keep=0).logits[:,pool.n-1:-1].float()
    assert logits.shape[:2]==(2,len(u)) and torch.isfinite(logits).all()
    full=logits[:,torch.arange(len(u),device=e.device),ids]-logits.logsumexp(-1)
    # Rebuild suffix with explicit IDs and all positions. Check alignment including a one-token input.
    state=pool.fork()
    sliced=e.net(input_ids=ids[None].expand(2,-1),past_key_values=state,position_ids=pos[:,:,pool.n:],
                 use_cache=True,return_dict=True,logits_to_keep=0).logits.float()
    parts=torch.cat([pool.first[:,None].float(),sliced[:,:-1]],1)
    cos=torch.nn.functional.cosine_similarity(logits,parts,dim=-1)
    selected=parts[:,torch.arange(len(u),device=e.device),ids]-parts.logsumexp(-1)
    err=float((selected-torch.tensor(actual['logp'],device=e.device)).abs().max())
    return dict(first=float(cos[:,0].min()),all_min=float(cos.min()),alignment=err,
                max_diff=float((selected-full).abs().max()))


def route(e,values,bank,queries,dev,trace):
    out=[]
    pool=scorer(e,values,bank['small'])
    for i,text in enumerate(queries):
        q=text.strip()
        trace.update(stage='selector',request=i)
        full={t:likelihood(e,values,bank[t],H,W,q,PROMPT,dev) for t in ('large','small')}
        assert all(v['aligned'] for v in full.values())
        current=ask(e,pool,q,dev)
        measure=distances(full['small'],current)
        record=dict(split=current,drift=measure,**full)
        if dev:
            check=inspect_scorer(e,values,bank['small'],q,pool,current)
            trace.update(diagnostic=check,route=record)
            assert check['first']>.99 and check['alignment']<.0001
            record['check']=check
        out.append(record)
    checks=pool.finish()
    if dev:
        pool=scorer(e,values,bank['small'])
        assert pool.audit==checks
        for i in reversed(range(4)):
            trace.update(stage='selector-reverse',request=i)
            assert ask(e,pool,queries[i].strip(),True)==out[i]['split']
        trace.update(stage='one-token')
        single=ask(e,pool,'A',True)
        assert single['steps']==1
        case=inspect_scorer(e,values,bank['small'],'A',pool,single)
        trace.update(single=case)
        assert case['first']>.99 and case['alignment']<.0001
        assert pool.finish()==checks
        checks=dict(**checks,single=dict(record=single,check=case))
    return out,checks


def assemble(b,ids):
    x,p=b.sparse([ids])
    cut=b.l-b.N+len(ids)
    chosen=torch.tensor(ids,device=b.device,dtype=torch.long)
    keep=torch.cat([b.vi[chosen],b.non]).sort().values
    assert torch.equal(keep[cut:],torch.arange(b.l,b.x.shape[1],device=b.device))
    assert torch.equal(x,b.x[:,keep]) and torch.equal(p,b.pos[:,:,keep])
    assert cut==18+len(ids) and x.shape[1]==len(b.non)+len(ids)
    assert torch.equal(p[:,:,cut:],b.pos[:,:,b.l:]) and torch.equal(x[:,cut:],b.x[:,b.l:])
    return (x,p),cut,dict(seq=x.shape[1],cut=cut,pos=bits(p),prefix=bits(p[:,:,:cut]))


def trial(e,images,queries,dev,trace):
    assert len(images)==2 and len(queries)==4 and all(img.size==(672,896) for img in images)
    v,meta=encode_pages(e,images,dev)
    bank,selection=masks(meta['weights'])
    signals,probe=route(e,v,selection,queries,dev,trace)
    rows=[];prompts=[]
    for i,text in enumerate(queries):
        trace.update(stage='pack',request=i)
        b=One(e,v,H,W,cue(text.strip()),images,dev)
        prompts.append(b)
        r=dict(ids_sha=bits(b.ids),input_sha=bits(b.x),user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
               user_count=len(b.user),pack=b.checks,**question_key(e,text),
               scores=signals[i],answers={},shapes={},controls={})
        if dev:
            trace.update(stage='unpruned')
            direct=answer(e,(b.x,b.pos))
            r['controls']['dense']=direct
            r['controls']['joint']=stock(e,images,b.prompt,b,False,direct,trace)
            r['controls']['split']={}
        rows.append(r)
    saved={}
    for name in COLUMNS:
        trace.update(stage='forward',column=name)
        ids=bank[name]
        old=name in CACHED
        if old:
            (x,p),n,_=assemble(prompts[0],ids)
            pool=Prefix(e,x[:,:n],p[:,:,:n])
        seen={}
        for i,(r,b) in enumerate(zip(rows,prompts,strict=True)):
            trace.update(stage='read',request=i)
            packed,cut,shape=assemble(b,ids)
            r['shapes'][name]=shape
            if old:
                assert cut==pool.n
                val,logits=cached_answer(e,pool,packed)
                if dev:
                    trace.update(stage='full-reference')
                    full=answer(e,packed)
                    reference=e.prefill(packed)[0].float()
                    assert torch.isfinite(reference).all() and int(reference.argmax())==full['tokens'][0]
                    z=dict(full=full,same=val==full,same_ids=val['tokens']==full['tokens'],
                           top1=val['tokens'][0]==full['tokens'][0],
                           cos=float(torch.nn.functional.cosine_similarity(logits,reference)),
                           maximum=float((logits-reference).abs().max()))
                    trace.update(pair=z,output=val)
                    assert z['cos']>.99
                    r['controls']['split'][name]=z
            else:val=answer(e,packed)
            r['answers'][name]=val
            assert seen.setdefault(r['ids_sha'],val)==val
        if dev:
            if old:
                initial=pool.finish()
                (x,p),n,_=assemble(prompts[3],ids)
                pool=Prefix(e,x[:,:n],p[:,:,:n])
                assert pool.audit==initial
            for i in reversed(range(4)):
                trace.update(stage='reverse',request=i)
                packed,cut,shape=assemble(prompts[i],ids)
                assert shape==rows[i]['shapes'][name]
                again=cached_answer(e,pool,packed)[0] if old else answer(e,packed)
                trace.update(repeated=again,first=rows[i]['answers'][name])
                assert again==rows[i]['answers'][name]
        if old:
            saved[name]=pool.finish()
            del pool
    assert all(tuple(r['answers'])==COLUMNS for r in rows)
    return dict(metadata=meta,bank=selection,mask=bank,records=rows,prefixes=saved,
                scorer=probe,repeats=4*(len(COLUMNS)+1) if dev else 0)


def align(display,ref,route,dev):
    assert display['metadata']==ref['metadata']==route['metadata'] and display['bank']==route['bank']
    assert all(display['mask'][k]==ref['mask'][k] for k in CACHED)
    assert ref['aliases']==route['aliases']==list(range(1 if dev else 4))
    for i,(r,s) in enumerate(zip(ref['records'],route['target'],strict=True)):
        row=display['records'][i]
        assert all(row[k]==r[k] for k in r if k not in ('answers','controls','shapes'))
        for k in ('large','small'):assert row['scores'][k]==s[k]
        assert all(row['shapes'][k]==r['shapes'][k] for k in CACHED)
        if dev:
            assert row['controls']['dense']==r['answers']['dense']
            for k in CACHED:assert row['controls']['split'][k]['full']==r['answers'][k]
    return True


def exchange(a,b):
    assert a['metadata']['visual']==b['metadata']['visual'][::-1]
    for left,right in zip(a['records'],b['records'],strict=True):
        assert left['encoded']==right['encoded']
        for k in ('large','small','split'):
            u=left['scores'][k]
            v=right['scores'][k]
            assert u['scores']==v['scores'][::-1] and u['logp']==v['logp'][::-1]
    return True

