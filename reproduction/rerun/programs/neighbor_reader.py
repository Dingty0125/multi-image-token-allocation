"""Observe generated token ids and top-two gaps on the original greedy engine."""
import torch

from retained_bank import Bank


def traced(e,body):
    states=[]
    def observe(module,args,result):
        raw=result.logits[:,-1].detach().float()
        values=raw.topk(2,dim=-1).values
        states.append((raw.argmax(-1),values[:,0]-values[:,1]))
    hook=e.net.register_forward_hook(observe)
    try:
        answers,check=body()
    finally:
        hook.remove()
    assert len(states)==max(a['generated'] for a in answers)
    tokens=torch.stack([v[0] for v in states],dim=1)
    gaps=torch.stack([v[1] for v in states],dim=1)
    assert torch.isfinite(gaps).all() and (gaps>=0).all()
    decoded=e.unpack(tokens)
    for row,z,ids,marks in zip(answers,decoded,tokens.tolist(),gaps.tolist(),strict=True):
        assert row['generated']==z['generated'] and row['capped']==z['capped'] and row['pred']==z['pred']
        m=z['generated']
        if 'margin' in row:
            assert row['margin']==marks[0]
        row.update(margin=marks[0],tokens=ids[:m],gaps=marks[:m])
    return dict(answers=answers,check=check)


def split(b,masks,recipe,smoke=False):
    e=b.eng
    bank=Bank(e,b,masks)
    def body():
        y,c,_=bank.run(b,recipe,24,smoke)
        return y,c
    return traced(e,body)


def ordinary(b,masks):
    e=b.eng
    def body():
        x,p=b.sparse(masks)
        state=e.prefill((x,p))
        actual=e.unpack(e.decode(state,24))
        return actual,dict(positions=x.shape[1],visual=len(masks[0]))
    return traced(e,body)
