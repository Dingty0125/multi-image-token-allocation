"""Record rankings, answer every full prompt, and physically compress exactly K before reranking to k."""
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb as rope
from cord_pack import template_ids,bits
from cord_design import GENERIC,R,plan,grade
from bundle_pack import predict

def generic_scores(b):
    # Fixed legend-independent user prompt. Direct projections only, no extra model run.
    eng=b.eng
    raw,u,l,r=template_ids(eng,GENERIC,b.pages)
    idx=torch.tensor([raw],device=b.device)
    inp=eng.net.get_input_embeddings()(idx)
    v=(idx[0]==eng.image_id).nonzero().flatten()
    assert torch.equal(b.vi,v) and b.l==l
    inp[:,v]=b.values[None]
    lm=eng.net.model.language_model
    layer=lm.layers[0]
    h=layer.input_layernorm(inp)
    a=layer.self_attn
    pos=b.pos[:,:1,:l]
    user=b.pos[:,:1,l:l+1]+torch.arange(len(raw)-l,device=b.device)[None,None,:]
    pos=torch.cat([pos,user],dim=2)
    c,s=lm.rotary_emb(h,pos)
    project=lambda z:z(h).reshape(1,h.shape[1],-1,a.head_dim).transpose(1,2)
    q,k=rope(project(a.q_proj),project(a.k_proj),c,s,a.rope_scaling['mrope_section'])
    keys=k[:,:,v].repeat_interleave(a.num_key_value_groups,dim=1)
    raw=(q[:,:,l:r].float()@keys.float().transpose(-1,-2))*a.scaling
    s=raw.softmax(-1).mean((1,2))
    return s.expand(b.n,-1)

def dense_scores(b,batch,smoke):
    eng=b.eng
    lm=eng.net.model.language_model
    layers={0:'native',12:'context',len(lm.layers)-1:'last'}
    assert len(layers)==3
    scores={'generic':generic_scores(b)}
    words=b.x[:,b.l:b.r,:].float()
    unit=lambda x:torch.nn.functional.normalize(x,dim=-1)
    scores['anchor']=(unit(words)@unit(b.values.float()).T).amax(1)
    # No answer labels are used. The full run is required only by context and last.
    fragments={'native':[],'causal':[],'context':[],'last':[]}
    checks={'factor':0.,'quant':0.,'changes':0}
    l,r=b.l,b.r
    def hook(a,args,kw):
        h=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        if h.shape[1]==1:return
        assert h.shape[1]==b.x.shape[1]
        B=h.shape[0]
        cos,sin=kw['position_embeddings']
        def rotate(z,part):return rope(z,z,cos[:,:,part,:],sin[:,:,part,:],a.rope_scaling['mrope_section'])[0]
        def project(f,z):return f(z).reshape(B,z.shape[1],-1,a.head_dim).transpose(1,2)
        i=a.layer_idx
        focus=slice(l,r) if i==0 else slice(-1,None)
        q=rotate(project(a.q_proj,h[:,focus]),focus)
        k=rotate(project(a.k_proj,h),slice(None))
        k=k.repeat_interleave(a.num_key_value_groups,dim=1)
        if i==0 and smoke:
            assert torch.equal(k[:,:,b.vi],k[:1,:,b.vi].expand(B,-1,-1,-1))
        logits=(q.float()@k.float().transpose(-1,-2))*a.scaling
        if i==0:
            conditional=logits[:,:,:,b.vi].softmax(-1)
            wordmap=conditional.mean(1)
            quant=((wordmap.double()*2**36).round().long().sum(1).double())/(2**36*(r-l))
            unquant=wordmap.mean(1)
            checks['quant']=max(checks['quant'],float((quant-wordmap.double().mean(1)).abs().max()))
            top=lambda z:z.argsort(dim=-1,descending=True,stable=True)[:,:R].sort(-1).values
            x,y=top(quant),top(unquant)
            checks['changes']+=sum(R-int(torch.isin(v,w).sum()) for v,w in zip(x,y))
            fragments['native'].append(quant)
            positions=torch.arange(k.shape[2],device=b.device)[None,:]>torch.arange(l,r,device=b.device)[:,None]
            actual=logits.masked_fill_(positions[None,None],-torch.inf).softmax(-1)[:,:,:,b.vi]
            err=float((actual-actual.sum(-1,keepdim=True)*conditional).abs().max())
            checks['factor']=max(checks['factor'],err)
            assert err<3e-5
            fragments['causal'].append(actual.mean((1,2)))
        else:
            fragments[layers[i]].append(logits.softmax(-1)[:,:,:,b.vi].mean((1,2)))
    hooks=[lm.layers[i].self_attn.register_forward_pre_hook(hook,with_kwargs=True) for i in layers]
    assert b.n%batch==0
    results=[]
    try:
        for i in range(0,b.n,batch):
            results+=predict(eng,(b.x[i:i+batch],b.pos[:,i:i+batch]),24)
    finally:
        for h in hooks:h.remove()
    for key,val in fragments.items():scores[key]=torch.cat(val)
    ranks={}
    gaps={}
    # Scores themselves are auxiliary. Stable complete rankings suffice to reproduce every choice of K.
    for key,v in scores.items():
        assert v.shape==(b.n,b.N) and torch.isfinite(v).all()
        y,ix=v.sort(dim=-1,descending=True,stable=True)
        ranks[key]=ix.tolist()
        gaps[key]=(y[:,R-1]-y[:,R]).double().tolist()
    return results,ranks,gaps,checks

def answer(b,rows,lang,ranks,k,batch,smoke,pure):
    choices=[plan(ranks,j,t,u,b.n,k) for j,(t,u) in enumerate(zip(b.target,lang['pick'],strict=True))]
    methods=list(choices[0])
    assert all(list(p)==methods for p in choices)
    tasks=[(nm,j,p[nm]) for nm in methods for j,p in enumerate(choices)]
    # Pad only with identical replays so batch sizes are constant. Check equality on every duplicated choice.
    size=len(tasks)
    while len(tasks)%batch!=0:tasks.append(tasks[-1])
    out={nm:[None]*b.n for nm in methods}
    matched={}
    sizes=[];repeated=0
    for i in range(0,len(tasks),batch):
        block=tasks[i:i+batch]
        x,pos=b.subset([(j,v) for nm,j,v in block])
        preds=predict(b.eng,(x,pos),24)
        if smoke and i==0:
            assert preds==predict(b.eng,(x.flip(0),pos.flip(1)),24)[::-1]
        for (nm,j,v),p in zip(block,preds,strict=True):
            tag=j,tuple(v)
            if tag in matched:
                assert matched[tag]==p,(j,nm,matched[tag],p)
                repeated+=1
            else:matched[tag]=p
            out[nm][j]=p
    if pure:
        # Remove every filler token instead of substituting rivals. Diagnostic, variable length and batch of one.
        probe=2 if b.n*R>2*k else 1
        out['survivors']=[]
        for j,t in enumerate(b.target):
            ids=sorted(v for v in ranks['native'][j][:k*probe] if v//R==t)[:k]
            sizes.append(len(ids))
            out['survivors']+=predict(b.eng,b.subset([(j,ids)]),24)
    return out,dict(rerank_length=size,repeat=repeated,survivors=sizes,padded=len(tasks)-size)

def addgrades(results,rows,target):
    for method,answers in results.items():
        assert len(answers)==len(target)
        for a,t in zip(answers,target,strict=True):
            a.update(grade(a['pred'],rows[t]))
