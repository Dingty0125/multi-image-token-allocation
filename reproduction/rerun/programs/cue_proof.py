"""Rebuild stock receipt prompts to independently check the likelihood and retained slots."""
import torch
from one_gallery import One
from query_page import view
from cord_pack import bits,encode
from polar_design3 import layout,read

H,W=layout('cord')
INSTRUCTION=read('cord')


def separate(e,images,values,bank,text,signal,trace):
    """Rebuild the prefix via the full stock processor, and normalize all logits directly."""
    assert len(images)==len(bank) and signal['aligned'] and signal['first_cos']>.999
    rows=[]
    for slot,(img,ids) in enumerate(zip(images,bank,strict=True)):
        v=values[slot*384:(slot+1)*384]
        b=One(e,v,H,W,INSTRUCTION,[img],True)
        local=[x-slot*384 for x in ids]
        assert min(local)>=0 and max(local)<384
        rows.append(b.sparse([local]))
    x=torch.cat([r[0] for r in rows])
    p=torch.cat([r[1] for r in rows],dim=1)
    expected=e.pack(e.text(INSTRUCTION),[view(values,v,H,W) for v in bank])
    assert torch.equal(x,expected[0]) and torch.equal(p,expected[1])
    prefix=e.template(INSTRUCTION)
    combined=encode(e,prefix+text)
    left=encode(e,prefix)
    right=combined[len(left):]
    assert combined==left+encode(e,text) and right==encode(e,text)
    assert len(right)==signal['steps'] and x.shape[1]==signal['prefix']+len(bank[0])
    target=torch.tensor(right,dtype=torch.long,device=e.device)
    joined=torch.cat((x,e.net.get_input_embeddings()(target)[None].expand(len(bank),-1,-1)),dim=1)
    pos=torch.cat([p]+[p[:,:,-1:]+i for i in range(1,len(right)+1)],dim=2)
    z=e.net(inputs_embeds=joined,position_ids=pos,return_dict=True,use_cache=False,logits_to_keep=0)
    logits=z.logits[:,x.shape[1]-1:-1].float()
    assert logits.shape[:2]==(len(bank),len(right)) and torch.isfinite(logits).all()
    selected=logits[:,torch.arange(len(right),device=e.device),target]
    score=selected-torch.logsumexp(logits,dim=2)
    avg=score.double().mean(1)
    chosen=int(avg.argmax())
    old=torch.tensor(signal['scores'],dtype=torch.float64,device=e.device)
    delta=float((old-avg).abs().max())
    token=float((torch.tensor(signal['logp'],dtype=score.dtype,device=e.device)-score).abs().max())
    ref=dict(scores=avg.tolist(),slot=chosen,delta=delta,max_token=token,
             pos=bits(p),hidden=bits(x),length=joined.shape[1],prefix=x.shape[1])
    trace.update(reference=ref,record=signal)
    assert chosen==signal['rank'][0] and delta<.002
    return ref
