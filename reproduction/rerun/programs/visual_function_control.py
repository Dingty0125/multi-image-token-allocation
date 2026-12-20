"""Development-only countercheck. Independently teacher-force one unpadded trajectory at a time."""
import math
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import repeat_kv
from torch.nn.attention import sdpa_kernel,SDPBackend
from retained_bank import fork
from visual_function_design import layout,ordinary

NAME='paired_visual_bare_control_v1'


class Independent:
    def __init__(self,slots,ref):
        self.slots=slots
        self.donor=ref
        self.totals=[]

    def __call__(self,module,query,key,value,attention_mask,dropout=0.,scaling=None,**kwargs):
        assert len(query)==1 and not dropout and module.layer_idx==len(self.totals)
        k=repeat_kv(key,module.num_key_value_groups)
        v=repeat_kv(value,module.num_key_value_groups)
        logits=(query.float()@k.transpose(-1,-2).float())*scaling+attention_mask
        direct=logits.softmax(-1)
        weights=torch.zeros_like(direct)
        mass=[]
        for group,z in enumerate(self.slots):
            raw=direct.index_select(-1,z).sum(-1,keepdim=True)
            want=raw if self.donor is None else self.donor[module.layer_idx][group]
            assert want.shape==raw.shape
            weights.index_copy_(-1,z,logits.index_select(-1,z).softmax(-1)*want)
            mass.append(raw)
        self.totals.append(mass)
        result=direct if self.donor is None else weights
        return (result@v.float()).to(query.dtype).transpose(1,2).contiguous(),None


def forced(b,banks,path,tokens,ref=None):
    low=path['k']==b.M//4
    bank=banks[0 if low else 1]
    loc=path['mask']
    x,pos=b.sparse([bank.choices[loc]])
    device=x.device
    g=bank.tags[loc].tolist()
    cut=len(g)
    assert cut==bank.cut
    counts=[sum(i>=0 and i//b.M==s for i in g) for s in range(2)]
    pref=[0. if t<0 else math.log(path['m'][t//b.M]/counts[t//b.M]) for t in g]
    suffix=x[:,cut:]
    p=pos[:,:,cut:]
    t=len(tokens)
    if t>1:
        ids=torch.tensor([tokens[:-1]],device=device)
        suffix=torch.cat((suffix,bank.eng.net.get_input_embeddings()(ids)),dim=1)
        p=torch.cat((p,p[:,:,-1:]+torch.arange(1,t,device=device)),dim=2)
    seq=cut+suffix.shape[1]
    bias=torch.tensor(pref+[0.]*(seq-cut),device=device,dtype=torch.float32)
    mask=bias[None,:].expand(seq-cut,-1).clone()
    mask.masked_fill_(torch.triu(torch.ones_like(mask,dtype=torch.bool),1+cut),-torch.inf)
    slots=[torch.tensor([i for i,z in enumerate(g+[-1]*(seq-cut)) if (z>=0)==v],device=device)
           for v in (True,False)]
    assert sum(len(z) for z in slots)==seq
    helper=Independent(slots,ref)
    net=bank.eng.net
    cfg=net.config.text_config
    assert cfg._attn_implementation=='sdpa' and NAME not in ALL_ATTENTION_FUNCTIONS
    cache=fork(bank.cache,torch.tensor([loc],device=device))
    ALL_ATTENTION_FUNCTIONS[NAME]=helper
    try:
        cfg._attn_implementation=NAME
        y=net(inputs_embeds=suffix,position_ids=p,attention_mask={'full_attention':mask[None,None]},
              use_cache=True,return_dict=True,past_key_values=cache,logits_to_keep=t)
    finally:
        cfg._attn_implementation='sdpa'
        del ALL_ATTENTION_FUNCTIONS[NAME]
    assert len(helper.totals)==bank.depth
    assert y.logits.shape[1]==t and torch.isfinite(y.logits).all()
    assert y.past_key_values.get_seq_length()==seq and bank.cache.get_seq_length()==cut
    return y.logits[0].float(),helper.totals


def summary(x,y):
    assert x.shape==y.shape and x.ndim==2
    diff=(x-y).abs().amax().item()
    agree=(x.argmax(-1)==y.argmax(-1)).sum().item()
    cos=torch.nn.functional.cosine_similarity(x,y).min().item()
    assert cos>.97,(cos,agree,len(x))
    return dict(n=len(x),same=agree,cos=cos,max_difference=diff)


def check(b,banks,y,initial,cap):
    d=layout(b.M)
    table={t['name']:t for t in d['rows']}
    bare={}
    for key,ans in y.items():
        path=table[key]
        tokens=ans['tokens']
        ref=None
        if path['reference']!=key:
            ref=forced(b,banks,table[path['reference']],tokens)[1]
        z,_=forced(b,banks,path,tokens,ref)
        control=initial[d['ids'][key]:d['ids'][key]+1]
        first=summary(z[:1],control)
        bare[key]=dict(first=first,match=[a==u for a,u in zip(z.argmax(-1).tolist(),tokens,strict=True)])
    sdpa={}
    for tag,bank in zip('LH',banks,strict=True):
        keys=ordinary(tag)
        recipe=[[table[key]['mask'],*table[key]['m']] for key in keys]
        predictions,aux,logits=bank.run(b,recipe,cap,True)
        ctrl=initial[[d['ids'][key] for key in keys]]
        sdpa[tag]=dict(predictions=predictions,aux=aux,first=summary(logits,ctrl))
    return dict(bare=bare,sdpa=sdpa)

