"""Independent zero-offset split replay for the paired receipt development inputs."""
from contextlib import nullcontext
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from operand_diagnostic import layout,compare
from tail_reader import Guard,Embeddings,generate
from tail_design import native,CAP
from cord_pack import bits


def independent(weights,k,s):
    """Use explicit ranks and replacement lists, with no decoder answers as input."""
    assert k in (96,384) and s in (0,1)
    rank=[sorted(range(384*j,384*(j+1)),key=lambda q:(-a[q%384],q)) for j,a in enumerate(weights)]
    favored,other=rank[s],rank[1-s]
    r=sorted(favored[:k//2]+other[:k//8])
    starts=[sorted(t) for t in (favored[:k//2]+other[:k//2],favored[:7*k//8]+other[:k//8])]
    positions=starts[:]
    sources=starts[:]
    for variant in (0,1,2):
        for i,ids in enumerate(starts):
            tail=[v for v in ids if v not in r]
            page=tail[0]//384
            pool=[q for q in r if q//384==page]
            if variant==0:
                donors=([q for j,q in enumerate(pool) if j%4!=1] if i else
                        [q for q in pool for _ in range(3)])
            elif variant==1:
                half=len(tail)//2
                donors=tail[half:]+tail[:half]
            else:
                n=36 if k==96 else 48
                present=[q for q in rank[page] if q in tail]
                next_free=[q for q in rank[page] if q not in ids]
                ids=sorted(r+present[:-n]+next_free[:n])
                positions.append(ids)
                sources.append(ids)
                continue
            replace=dict(zip(tail,donors,strict=True))
            positions.append(ids)
            sources.append([replace.get(v,v) for v in ids])
    return r,positions,sources


def assemble(base,sites,vectors):
    # Fixed original template: two blocks of 384, plus their delimiters and text.
    assert base.l==786 and base.N==768
    visual=[*range(15,399),*range(401,785)]
    assert base.vi.tolist()==visual
    non=[*range(15),399,400,*range(785,base.ids.shape[1])]
    assert base.non.tolist()==non
    original=[]
    inputs=[]
    positions=[]
    for keep,src in zip(sites,vectors,strict=True):
        assert sorted(set(keep))==keep and len(keep)==len(src)
        order=sorted(non+[visual[j] for j in keep])
        mapping=dict(zip([visual[j] for j in keep],src,strict=True))
        assert order[18+len(src):]==list(range(786,base.ids.shape[1]))
        ids=torch.tensor(order,device=base.device)
        selected=base.x[0].index_select(0,ids)
        is_image=(base.ids[0,ids]==base.eng.image_id)
        assert len(is_image.nonzero())==len(keep)
        selected[is_image]=base.values.index_select(0,torch.tensor(src,device=base.device))
        assert torch.equal(selected[~is_image],base.x[0,base.non])
        inputs.append(selected)
        positions.append(base.pos[:,0].index_select(1,ids))
        original.append(order)
    return torch.stack(inputs),torch.stack(positions,1),original


def causal(width,total,query,device):
    source=torch.arange(total,device=device)
    target=source[total-query:]
    forbidden=source[None,:]>target[:,None]
    m=torch.zeros((width,1,query,total),device=device,dtype=torch.float32)
    m.masked_fill_(forbidden,-torch.inf)
    return m


def pairs(cache):
    return [t for block in cache.layers for t in (block.keys,block.values)]


def identical(a,b):
    assert len(a)==len(b)>0
    assert all(layout(z)==layout(t) for z,t in zip(a,b,strict=True))
    assert torch.stack([(z==t).all() for z,t in zip(a,b,strict=True)]).all().item()
    return len(a)


def differing(z,q,slot,cut):
    # Cache order is layer 0 key, layer 0 value, layer 1 key, ...
    seq=[]
    for a,b in zip(pairs(z),pairs(q),strict=True):
        assert a.shape==b.shape
        different=(a[slot]!=b[slot]).any(dim=(0,2))
        seq.extend([different[:cut].sum(),different[cut:].sum()])
    return torch.stack(seq).reshape(-1,2).tolist()


def run_ref(base,sites,src,bank,wrapped,progress,cap=CAP,capture=None):
    """Run prefill and decoding once in a separately written split implementation."""
    assert cap==CAP and len(sites) in (2,8)
    x,p,idx=assemble(base,sites,src)
    cut=18+len(sites[0])
    e=base.eng
    assert torch.equal(x[:,:cut],bank.x) and torch.equal(p[:,:,:cut],bank.p)
    assert torch.equal(bank.prefix,torch.tensor([v[:cut] for v in idx],device=x.device))
    assert torch.equal(x[:,cut:],x[:1,cut:].expand_as(x[:,cut:]))
    assert torch.equal(p[:,:,cut:],p[:,:1,cut:].expand_as(p[:,:,cut:]))
    length=x.shape[1]
    width=len(sites)
    reference=[]
    def invoke(positions,embeddings=None,tokens=None,cache=None,implicit=False):
        n=positions.shape[-1]
        size=(cache.get_seq_length() if cache is not None else 0)+n
        kwargs=dict(position_ids=positions,use_cache=True,return_dict=True,logits_to_keep=1)
        if cache is not None:kwargs['past_key_values']=cache
        if embeddings is not None:kwargs['inputs_embeds']=embeddings
        else:kwargs['input_ids']=tokens
        if not implicit:
            mask=causal(width,size,n,x.device)
            kwargs['attention_mask']={'full_attention':mask}
        return e.net(**kwargs)

    def observe(module,a,kw):
        if 'attention_mask' not in kw or not isinstance(kw['attention_mask'],dict):return
        desc={}
        for k in ('inputs_embeds','input_ids','position_ids','attention_mask'):
            if k in kw:
                v=kw[k] if k!='attention_mask' else kw[k]['full_attention']
                desc[k]=dict(**layout(v),hash=bits(v))
        reference.append(desc)

    def layer(name):return capture.observe(e,name) if capture else nullcontext()
    with sdpa_kernel(SDPBackend.MATH):
        with layer('whole'):
            standard=invoke(p,x,implicit=True)
        explicit=invoke(p,x)
        direct=standard.logits[:,-1].float().clone()
        assert torch.equal(direct,explicit.logits[:,-1].float())
        mask_matches=identical(pairs(standard.past_key_values),pairs(explicit.past_key_values))
        del explicit
        initial=[t.clone() for t in pairs(bank.cache)]
        hook=e.net.register_forward_pre_hook(observe,with_kwargs=True)
        try:
            with layer('prefix'):
                z=invoke(p[:,:,:cut].contiguous(),x[:,:cut].contiguous())
            prefix=identical(pairs(z.past_key_values),pairs(bank.cache))
            assert z.past_key_values.get_seq_length()==cut
            suffix=p[:,:,cut:].contiguous()
            with layer('suffix'):
                z=invoke(suffix,x[:,cut:].contiguous(),cache=z.past_key_values)
            split=z.logits[:,-1].float().clone()
            assert z.past_key_values.get_seq_length()==length
            changed=differing(standard.past_key_values,z.past_key_values,width-1,cut)
            del standard
            paths=[[] for _ in sites]
            gaps=[[] for _ in sites]
            for i in range(cap):
                scores=z.logits[:,-1].float()
                assert torch.isfinite(scores).all()
                tokens=scores.argmax(-1,keepdim=True)
                pair=scores.topk(2,dim=1).values
                for t,vals,ids,y in zip(tokens[:,0].tolist(),pair.tolist(),paths,gaps,strict=True):
                    if not ids or ids[-1] not in e.eos:
                        ids.append(t)
                        y.append(vals[0]-vals[1])
                if i+1==cap or all(r[-1] in e.eos for r in paths):break
                z=invoke(suffix[:,:,-1:]+(i+1),tokens=tokens,cache=z.past_key_values)
                assert z.past_key_values.get_seq_length()==length+i+1
            raw_len=len(reference)
            assert raw_len==max(map(len,paths))+1
            action=native(sites)
            assert all(sum(v[1:])==len(sites[0]) for v in action)
            # Rebuild the guarded bank to include its prefill in the layout comparison.
            copybank=Guard(wrapped,sites)
            identical(pairs(copybank.cache),pairs(bank.cache))
            trial,logits=generate(copybank,wrapped,action)
        finally:
            hook.remove()
    assert len(reference)==2*raw_len and reference[:raw_len]==reference[raw_len:]
    assert torch.equal(logits,split)
    assert [v['tokens'] for v in trial['answers']]==paths
    assert [v['gaps'] for v in trial['answers']]==gaps
    assert all((ids[-1] not in e.eos)==row['capped'] for ids,row in zip(paths,trial['answers'],strict=True))
    stable=identical(initial,pairs(bank.cache))
    identical(initial,pairs(copybank.cache))
    summary=dict(records=compare(direct,split),prefix=prefix,mask=mask_matches,stable=stable,
                 changed=changed,calls=raw_len,shape=reference[:raw_len],
                 first=direct.argmax(1).tolist(),split_first=split.argmax(1).tolist(),
                 direct_gap=(-direct.topk(2,dim=1).values.diff(dim=1)[:,0]).tolist(),
                 tokens=paths,gaps=gaps,steps=[len(x) for x in paths])
    progress('matched',summary)
    return summary
