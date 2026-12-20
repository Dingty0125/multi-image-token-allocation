"""Physical prefill at the two widths followed by a common, masked causal suffix."""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from retained_bank import Bank,sources,offsets,fork
from coverage_reader import causal
from fraction_design import planner
from visual_function_design import layout,report_keys
from visual_function_attention import ATTENTION,Enforce


def feed_tokens(chosen,feed):
    """Map every donor input to the paired receiver's chosen ID even if its own argmax is EOS."""
    return chosen.index_select(0,feed)


def history_ids(design,histories,live):
    # On the common histories, all uses of one balanced reference must agree at every head.
    # Ordinary M,C,O are unpaired controls. Ordinary B participates as the anchor.
    seen={}
    same=[]
    for i,row in enumerate(design['rows']):
        ref=design['rows'][design['source'][i]]
        if live[i] and ref['arm']=='B':
            key=(ref['k'],tuple(histories[i]))
            same.append(seen.setdefault(key,i))
        else:
            same.append(i)
    return same


def prefix_rows(paths,banks,dummy):
    split=[[],[]]
    order=[]
    for r in paths:
        block=int(r['k']==banks[1].n)
        assert r['k']==banks[block].cut-18
        order.append((block,len(split[block])))
        split[block].append((r['mask'],*r['m']))
    dev=banks[0].tags.device
    out=[];pad=[];tags=[];first_img=[]
    for bank,recipe in zip(banks,split,strict=True):
        ix,prior,counts=offsets(bank.tags,bank.n,recipe,None)
        width=banks[1].cut-bank.cut
        v=bank.tags.index_select(0,ix)
        assert all(a+b==bank.cut-18 for a,b in counts)
        tags.append(F.pad(v>=0,(0,width),value=False))
        first_img.append(F.pad((v>=0)&(v<bank.n),(0,width),value=False))
        pad.append(F.pad(prior,(0,width),value=-torch.inf))
        out.append(fork(bank.cache,ix))
    perm=torch.tensor([j+b*len(split[0]) for b,j in order],device=dev)
    assert sorted(perm.tolist())==list(range(len(paths)))
    first,last=out
    cache=last
    delta=banks[1].cut-banks[0].cut
    for lo,hi in zip(first.layers,last.layers,strict=True):
        for attr in ('keys','values'):
            a,b=getattr(lo,attr),getattr(hi,attr)
            assert a.shape[2]==banks[0].cut and b.shape[2]==banks[1].cut
            mix=torch.cat((F.pad(a,(0,0,0,delta),value=dummy),b),dim=0).index_select(0,perm)
            setattr(hi,attr,mix)
    visual=torch.cat(tags).index_select(0,perm)
    prior=torch.cat(pad).index_select(0,perm)
    assert visual.sum(-1).tolist()==[p['k'] for p in paths]
    assert prior.isneginf().sum(-1).tolist()==[banks[1].n-p['k'] for p in paths]
    assert cache.get_seq_length()==banks[1].cut
    return cache,prior,visual,torch.cat(first_img).index_select(0,perm)


def check_cache(banks,paths,cache,dummy):
    tests=[]
    for bank in banks:
        dev=bank.tags.device
        keep=[j for j,row in enumerate(paths) if row['k']==bank.cut-18]
        ix=torch.tensor([paths[j]['mask'] for j in keep],device=dev)
        select=torch.tensor(keep,device=dev)
        assert bank.cache.get_seq_length()==bank.cut
        for orig,final in zip(bank.cache.layers,cache.layers,strict=True):
            for a,b in ((orig.keys,final.keys),(orig.values,final.values)):
                states=b[:,:,:banks[1].cut].index_select(0,select)
                tests.append((states[:,:,:bank.cut]==a.index_select(0,ix)).all())
                if bank.cut<banks[1].cut:tests.append((states[:,:,bank.cut:]==dummy).all())
    assert len(tests)==6*banks[0].depth and torch.stack(tests).all().item()
    return len(tests)


def endpoints(eng,b,weights):
    levels=planner(weights)
    banks=[Bank(eng,b,k['ids']) for k in (levels[0],levels[-1])]
    assert [t.cut for t in banks]==[b.M//4+18,b.M+18]
    return banks


def decode(b,banks,cap=24,permuted=False,dummy=0.,certify=False):
    assert cap in (24,32) and dummy in (0.,.5)
    assert not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32
    assert len(banks)==2 and b.pages==2 and b.M==banks[0].n==banks[1].n
    bank=banks[1]
    engine=bank.eng
    cfg=engine.net.config.text_config
    assert cfg._attn_implementation=='sdpa' and ATTENTION not in ALL_ATTENTION_FUNCTIONS
    assert cfg.num_hidden_layers==bank.depth==banks[0].depth
    assert all(layer.self_attn.config is cfg and layer.attention_type=='full_attention'
               for layer in engine.net.model.language_model.layers)
    for part in banks:
        x,p,tags,cut=sources(b,part.choices)
        assert torch.equal(x[:,:cut],part.x) and torch.equal(p[:,:,:cut],part.p)
        assert torch.equal(tags,part.tags) and cut==part.cut
        assert torch.equal(x[0,cut:],b.x[0,b.l:]) and torch.equal(p[:,0,cut:],b.pos[:,0,b.l:])
    form=layout(b.M,permuted)
    paths=form['rows']
    length=len(paths)
    dev=x.device
    seq=x.shape[1]
    cache,prior,visual,first_image=prefix_rows(paths,banks,dummy)
    bias=F.pad(prior,(0,seq-cut))
    mask=causal(seq,cut,dev,bias)
    pos=p[:,:1,cut:].expand(-1,length,-1).contiguous()
    kwargs=dict(inputs_embeds=x[:1,cut:].expand(length,-1,-1).contiguous())
    source=torch.tensor(form['source'],device=dev)
    feed=torch.tensor(form['feed'],device=dev)
    intervention=Enforce(visual,first_image,source,bank.depth,certify)
    hist=[[] for r in paths]
    gaps=[[] for r in paths]
    tops=[[] for r in paths]
    donors=[[] for r in paths]
    live=[True]*length
    emitted=[]
    eos=set(engine.eos)
    identity=[(form['ids'][k+'B'],form['ids']['I'+k]) for k in 'LH']
    checks=[]
    ALL_ATTENTION_FUNCTIONS[ATTENTION]=intervention
    try:
        cfg._attn_implementation=ATTENTION
        with sdpa_kernel(SDPBackend.MATH):
            for t in range(cap):
                assert live==[live[i] for i in form['feed']]
                assert hist==[hist[i] for i in form['feed']]
                if t:
                    want=b.pos[:,:1,-1:]+t
                    assert torch.equal(pos,want.expand_as(pos))
                    assert all(not active or hist[i][-1]==token for i,(active,token) in
                               enumerate(zip(live,kwargs['input_ids'][:,0].tolist(),strict=True)))
                intervention.start(mask,history_ids(form,hist,live),live)
                out=bank.call(mask,pos,past_key_values=cache,**kwargs)
                intervention.end()
                cache=out.past_key_values
                assert cache.get_seq_length()==seq+t
                logits=out.logits[:,-1].float()
                if t==0:initial=logits
                checks.append((torch.isfinite(logits).all(-1)|~intervention.active).all())
                # Check that independent balanced controls and their identity copies have matching logits.
                checks.extend((logits[i]==logits[j]).all() for i,j in identity if live[i] or live[j])
                scores,top=logits.topk(2,-1)
                chosen=logits.argmax(-1,keepdim=True)
                keys=torch.cat((top,chosen),1).tolist()
                margin=(scores[:,0]-scores[:,1]).tolist()
                # Donors only see tokens from their own receiver.
                y=feed_tokens(chosen,feed)
                emitted.append(y)
                for i,v in enumerate(y[:,0].tolist()):
                    if live[i]:
                        hist[i].append(v)
                        gaps[i].append(margin[i])
                        tops[i].append(keys[i])
                        if form['feed'][i]!=i:donors[i].append([keys[i][2],v])
                        live[i]=v not in eos
                if not any(live) or t+1==cap:break
                pos=pos[:,:,-1:]+1
                mask=F.pad(bias,(0,t+1))[:,None,None,:].contiguous()
                kwargs=dict(input_ids=y)
    finally:
        cfg._attn_implementation='sdpa'
        del ALL_ATTENTION_FUNCTIONS[ATTENTION]
    assert torch.stack(checks).all().item()
    assert hist==[hist[i] for i in form['feed']]
    audit=intervention.report()
    assert audit['steps']==list(map(len,hist))
    audit.update(verified=check_cache(banks,paths,cache,dummy),identity_checks=len(checks)-len(emitted),
                 depth=bank.depth,cut=cut,seq=seq,steps_taken=len(emitted))
    audit.update(donor_tokens={row['name']:donors[i] for i,row in enumerate(paths) if donors[i]},
                 permuted=permuted,dummy=dummy)
    answers=engine.unpack(torch.cat(emitted,1))
    output={}
    for key in report_keys():
        i=form['ids'][key]
        ans=answers[i]
        assert ans['generated']==len(hist[i])==len(gaps[i])
        assert ans['capped']==(hist[i][-1] not in eos)
        output[key]=dict(**ans,tokens=hist[i],gaps=gaps[i],top=tops[i])
    for k in 'LH':
        assert output[k+'B']==output['I'+k]
    if permuted:
        order=torch.tensor([form['ids'][r['name']] for r in layout(b.M)['rows']],device=dev)
        initial=initial.index_select(0,order)
    return output,audit,initial

