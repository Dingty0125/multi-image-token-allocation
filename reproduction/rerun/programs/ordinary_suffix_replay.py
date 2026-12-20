"""Development-only reconstruction by original image positions and absolute key indices."""
import math
import factor_journal as journal
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from cord_pack import bits
from operand_diagnostic import compare as drift
from ordinary_suffix_grid import compare,cache_tensors,layers,Paired,finite
from ordinary_suffix_design import LIMIT


def ordering(weights):
    assert len(weights)==2 and all(len(v)==384 for v in weights)
    return [[u*384+i for i in sorted(range(384),key=lambda k:(-z[k],k))]
            for u,z in enumerate(weights)]


def reconstruct(b,weights):
    ids=b.ids[0].tolist()
    left,right=ordering(weights)
    raw=[j for j,k in enumerate(ids) if k==b.eng.image_id]
    first=raw[:len(left)]
    second=raw[len(left):]
    assert len(first)==len(second)==b.M and max(second)<b.l
    text=[j for j in range(len(ids)) if ids[j]!=b.eng.image_id]
    # Independently recover both suffix totals. Boost has sum 324 and Mask 252.
    target=(36,36,0,0,144,288,288,288,252,36,0,36,0,144,252,252,288,252)
    partner=(252,288,288,288,144,0,0,36,36,252,288,252,252,144,0,36,0,36)
    left_units=[]
    for j,value in enumerate(target):
        c=0 if j==10 else 288 if j==16 else 36 if j in (0,1,2,3,9,11,12) else 252 if j in (5,6,7,8,14,15,17) else 144
        left_units.append((c,144 if j in (2,4,6,11,13,15) else c,value,partner[j]))
    order=[];prefix=[];suffix=[]
    cut=b.l-2*len(first)+288
    for c,h,a,d in left_units:
        n=c
        selected=set(raw[t] for t in left[:n]+right[:288-n])
        assert len(selected)==288
        labels=sorted(text+list(selected))
        assert labels[cut:]==list(range(b.l,len(ids)))
        order.append(labels)
        for q,w,out in ((h,288-h,prefix),(a,d,suffix)):
            factors=[(math.log(q/c) if q else -math.inf) if i in first else
                     (math.log(w/(288-c)) if w else -math.inf) if i in second else 0.
                     for i in labels[:cut]]
            out.append(factors)
    dev=b.ids.device
    idx=torch.tensor(order,device=dev)
    x=b.x[0,idx]
    p=b.pos[:,0,idx]
    before=torch.tensor(prefix,dtype=torch.float32,device=dev)
    after=torch.tensor(suffix,dtype=torch.float32,device=dev)
    def mask(previous,queries):
        length=previous+queries
        q=torch.arange(previous,length,device=dev)
        k=torch.arange(length,device=dev)
        z=torch.zeros((18,1,queries,length),device=dev,dtype=torch.float32)
        assert length>=cut
        z[:,:,:,:cut]=torch.where((q<cut)[None,None,:,None],before[:,None,None,:],after[:,None,None,:])
        return z.masked_fill(k[None,:]>q[:,None],-torch.inf).contiguous()
    return x,p,idx,mask,cut


def replay(b,bank,weights,row,logits,limit):
    e=b.eng
    x,p,idx,mask,cut=reconstruct(b,weights)
    journal.same("replay-cut",cut,bank.cut)
    compare([idx[:,:cut],x[:,:cut],p[:,:,:cut]],[bank.origin,bank.x,bank.p],where="independent-layout")
    records=[]
    def call(pos,emb=None,saved=None,ids=None):
        prior=saved.get_seq_length() if saved is not None else 0
        width=pos.shape[-1]
        actual=mask(prior,width)
        args=dict(position_ids=pos[0] if bank.smol else pos,logits_to_keep=1,
                  attention_mask=actual if bank.smol else {"full_attention":actual},
                  return_dict=True,use_cache=True)
        if saved is not None:args["past_key_values"]=saved
        if ids is not None:args["input_ids"]=ids
        else:args["inputs_embeds"]=emb
        seen=set()
        def check(mod,_,kwargs):
            assert kwargs["attention_mask"] is actual and id(mod) not in seen
            seen.add(id(mod))
        handles=[l.self_attn.register_forward_pre_hook(check,with_kwargs=True) for l in layers(e,bank.smol)]
        try:out=e.net(**args)
        finally:
            for h in handles:h.remove()
        assert len(seen)==bank.depth and out.past_key_values.get_seq_length()==prior+width
        records.append(dict(before=prior,width=width,mask=bits(actual),position=bits(pos)))
        return out
    with sdpa_kernel(SDPBackend.MATH):
        whole=call(p.contiguous(),x.contiguous())
        direct=whole.logits[:,-1].float().clone()
        finite("direct-logits",direct,bank.order,0,lambda:dict(trail=records,reference=row))
        del whole
        prefix=call(p[:,:,:cut].contiguous(),x[:,:cut].contiguous())
        journal.remember("replay-direct",first=bits(direct),calls=records)
        n=compare(cache_tensors(prefix.past_key_values),cache_tensors(bank.cache),where="independent-prefix",trail=records)
        state=call(p[:,:,cut:].contiguous(),x[:,cut:].contiguous(),prefix.past_key_values)
        split=state.logits[:,-1].float()
        finite("split-logits",split,bank.order,0,lambda:dict(trail=records,reference=row,direct=bits(direct)))
        changes=drift(direct,split)
        journal.remember("whole-split",direct=bits(direct),split=bits(split),calls=records,drift=changes)
        compare([split],[logits],where="independent-logits")
        if len(changes)!=18 or not min(r["cos"] for r in changes)>.99:
            journal.reject("whole-split-drift",drift=changes)
        paths=[[] for j in range(18)]
        gaps=[[] for j in range(18)]
        for step in range(limit):
            score=state.logits[:,-1].float()
            finite("replay-logits",score,bank.order,step,lambda:dict(trail=records,tokens=paths,gaps=gaps))
            tok=score.argmax(1,keepdim=True)
            t=score.topk(2,dim=1).values
            for j,(val,gap) in enumerate(zip(tok[:,0].tolist(),(t[:,0]-t[:,1]).tolist(),strict=True)):
                if not paths[j] or paths[j][-1] not in e.eos:
                    paths[j].append(val);gaps[j].append(gap)
            if step+1==limit or all(t[-1] in e.eos for t in paths):break
            state=call(p[:,:,-1:]+step+1,saved=state.past_key_values,ids=tok)
        journal.remember("independent-trajectory",tokens=paths,gaps=gaps,calls=records,checked=n)
        journal.same("replay-tokens",paths,[r["tokens"] for r in row["answers"]])
        journal.same("replay-gaps",gaps,[r["gaps"] for r in row["answers"]])
        journal.same("replay-counts",[len(records),n],[row["check"]["steps"]+2,2*bank.depth])
        journal.same("replay-trail",bank.trail,records[1:])
        return dict(calls=records,matched=bank.trail.copy(),checked=n,tokens=paths,gaps=gaps,drift=changes,
                    direct=bits(direct),split=bits(split))


def verify(b,bank,layout,weights,row,logits,limit=LIMIT):
    evidence=replay(b,bank,weights,row,logits,limit)
    for flip in (False,True):
        journal.remember("replay-copy",reversed=flip)
        repl=Paired(b,layout,bank.smol,flip,audit=True)
        other,scores=repl.read(b,limit)
        if flip:
            other["answers"].reverse()
            other["check"]["active"].reverse()
        journal.remember("replay-copy-output",reversed=flip,batch=other,trail=repl.trail,first=bits(scores))
        journal.same("replay-copy-trail",repl.trail,evidence["matched"],reverse=flip)
        journal.same("replay-copy-answers",row,other,reverse=flip)
        compare([logits],[scores],flip,where="copy-logits")
        n=compare(cache_tensors(bank.cache),cache_tensors(repl.cache),flip,where="copy-cache",trail=repl.trail)
        journal.same("copy-depth",n,2*bank.depth)
        evidence["reversed" if flip else "fresh"]=dict(rows=18,checked=2*bank.depth,first=bits(scores),matched=repl.trail.copy())
        del repl
    return evidence

