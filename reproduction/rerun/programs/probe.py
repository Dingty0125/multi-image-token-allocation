"""Training-free assignment diagnostic. Local model and data only, no network."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
from vtc import data, engine, diversity
from vtc.data import MODELS,root_for,grid_image
from vtc.engine import Engine,View,dense
from design import design, baselines, jobs, ROUTES, FIXED

def fingerprint(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def save_json(path,obj):
    t=path.with_suffix('.tmp')
    with t.open('x') as f:
        json.dump(obj,f,allow_nan=False,ensure_ascii=False,sort_keys=True)
        f.write('\n')
    if path.exists():raise FileExistsError(path)
    t.rename(path)

def spec(args):
    sources=[Path(__file__),Path(__file__).with_name('design.py')]+[Path(p.__file__) for p in [data,engine,diversity]]
    return dict(split=args.split,model=args.model,divisor=args.divisor,smoke=args.smoke,
        seed=261216,limit=24,batch=6,first=0,context=12,tau=0.3,
        versions=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(),numpy=np.__version__),
        sources={p.name:fingerprint(p) for p in sources},revisions=data.REVISIONS)

def user_slice(eng,item):
    prompt=item.prompt()
    template=eng.template(prompt)
    # Isolate the instruction, excluding role, image/ChatML delimiters and assistant cue.
    assert template.count(prompt)==1
    b=template.index(prompt)
    enc=lambda t:eng.tokenizer(t,add_special_tokens=False).input_ids
    ids=enc(template)
    left,mid,right=enc(template[:b]),enc(prompt),enc(template[b+len(prompt):])
    assert ids==left+mid+right and mid and ids.count(eng.image_id)==1
    cut=ids.index(eng.image_id)
    return len(left)-cut-1,len(left)+len(mid)-cut-1

def get_probes(eng,item,grid,txt):
    # Save Q/K logits from separate full-view prefill, never reuse its states in sparse evaluations.
    lm=eng.net.model.language_model
    packed=eng.pack(txt,[dense(grid)])
    n=grid.shape[0]*grid.shape[1]
    s=len(txt[0]);e=s+n
    l,r=user_slice(eng,item)
    assert 0<=l<r<=len(txt[1])
    out={}
    def capture(a,args,kw):
        h=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        seq=h.shape[1]
        q=a.q_proj(h).view(1,seq,-1,a.head_dim).transpose(1,2)
        k=a.k_proj(h).view(1,seq,-1,a.head_dim).transpose(1,2)
        q,k=apply_multimodal_rotary_pos_emb(q,k,*kw['position_embeddings'],a.rope_scaling['mrope_section'])
        k=k.repeat_interleave(a.num_key_value_groups,dim=1)
        if a.layer_idx==0:
            scores=(q[:,:,e+l:e+r,:].float()@k[:,:,s:e,:].float().transpose(-2,-1))*a.scaling
            out['first']=scores.softmax(-1).mean((0,1,2))
        elif a.layer_idx==12:
            scores=(q[:,:,-1:,:].float()@k.float().transpose(-2,-1))*a.scaling
            out['context']=scores.softmax(-1)[:,:,:,s:e].mean((0,1,2))
        else:raise AssertionError
    hooks=[lm.layers[j].self_attn.register_forward_pre_hook(capture,with_kwargs=True) for j in (0,12)]
    try:
        pref=eng.prefill(packed)
    finally:
        for h in hooks:h.remove()
    pred=eng.unpack(eng.decode(pref,24))[0]
    assert len(out)==2 and all(v.numel()==n and v.isfinite().all() and v.max()>0 for v in out.values())
    assert abs(out['first'].sum().item()-1)<1e-4
    return out,pred

def top(x,k):
    return x.argsort(descending=True,stable=True)[:k].sort().values.tolist()

def facility(a,w,k):
    # a[i,j] is the positive centered similarity from demand i to candidate j.
    val=torch.zeros_like(w)
    used=torch.zeros_like(w,dtype=torch.bool)
    picked=[]
    for _ in range(k):
        gain=((a-val[:,None]).clamp_min_(0)*w[:,None]).sum(dim=0)
        j=gain.masked_fill_(used,-torch.inf).argmax()
        used.scatter_(0,j.view(1),True)
        val=torch.maximum(val,a.index_select(1,j.view(1)).flatten())
        picked.append(j)
    return torch.stack(picked).sort().values.tolist()

def make_masks(eng,pair,hw,divisor):
    img=grid_image(pair[0].image())
    grid=eng.encode(eng.pixels(img))
    assert grid.shape==hw
    n=hw[0]*hw[1]
    k=n//divisor
    masks=baselines(hw,pair[0].group,divisor)
    x=grid.features.reshape(n,-1)
    masks['div']=sorted(diversity.diverse_groups(grid.features.float().cpu().numpy()).reshape(-1)[:k].tolist())
    z=torch.nn.functional.normalize(x.float(),dim=1)
    sim=z@z.T
    a=(sim-sim.mean(dim=1,keepdim=True)).clamp_min(0)
    masks['cover0']=facility(a,torch.ones_like(sim[0]),k)
    masks.update({m:[] for m in ROUTES})
    dense_resp=[]
    texts=[]
    for item in pair:
        txt=eng.text(item.prompt())
        probes,pred=get_probes(eng,item,grid,txt)
        texts.append(txt)
        dense_resp.append(pred)
        for m in ('first','context'):
            masks[m].append(top(probes[m],k))
        att=probes['first']
        norm=(att-att.min())/(att.max()-att.min()).clamp_min(1e-10)
        masks['cover'].append(facility(a,torch.exp(0.3*norm),k))
    return grid,texts,masks,dense_resp

def make_view(grid,idx):
    h,w=grid.shape
    assert 0<=idx[0] and idx[-1]<h*w and idx==sorted(set(idx))
    src=torch.tensor(idx,dtype=torch.long,device=grid.features.device)
    coords=torch.stack((src//w,src%w))
    return View(grid.features.flatten(0,1).index_select(0,src),coords,max(h,w))

def infer_block(eng,rec,divisor,smoke):
    name,hw,block=rec
    start=time.perf_counter()
    stuff=[make_masks(eng,pair,hw,divisor) for pair in block]
    ms=[s[2] for s in stuff]
    result=dict(name=name,hw=hw,k=hw[0]*hw[1]//divisor,images=[])
    for i,pair in enumerate(block):
        grid,texts,masks,dense_resp=stuff[i]
        image=dict(group=pair[0].group,masks=masks,answers=[])
        for j,item in enumerate(pair):
            todo=jobs(i,j,ms)
            assert len(todo)==18 and all(len(ix)==result['k'] for _,ix in todo)
            views=[make_view(grid,ix) for _,ix in todo]
            seq=[]
            for l in range(0,len(views),6):
                seq+=eng.predict(texts[j],views[l:l+6],24)
            outputs={k:v for (k,ix),v in zip(todo,seq,strict=True)}
            outputs['dense']=dense_resp[j]
            if smoke:
                repeated=eng.predict(texts[j],[views[-4]]*6,24)
                assert all(x['pred']==outputs['context.a']['pred'] for x in repeated)
                clean=eng.predict(texts[j],[dense(grid)],24)[0]
                assert clean['pred']==dense_resp[j]['pred']
                outputs['repeat']=repeated[0]
            for out in outputs.values():out['correct']=data.score(item.split,item.answer,out['pred'])
            image['answers'].append(dict(row=item.row,outputs=outputs))
        result['images'].append(image)
    result['seconds']=time.perf_counter()-start
    return result

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',choices=['3b','7b'],required=True)
    parser.add_argument('--split',choices=['dev','test'],required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--divisor',type=int,choices=(4,8),default=4)
    args=parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1'
    blocks=design(args.cache,args.split)
    if args.smoke:blocks=blocks[:2]
    config=spec(args)
    config['blocks']=len(blocks)
    args.out.mkdir(exist_ok=True)
    dest=args.out/'spec.json'
    if dest.exists():assert json.loads(dest.read_bytes())==config
    else:save_json(dest,config)
    print(json.dumps(config),flush=True)
    eng=Engine(root_for(args.cache,MODELS[args.model]))
    start=time.perf_counter()
    done=0
    for t,b in enumerate(blocks):
        p=args.out/f'{t:04d}.json'
        if p.exists():
            assert json.loads(p.read_bytes())['name']==b[0]
            continue
        res=infer_block(eng,b,args.divisor,args.smoke)
        save_json(p,res)
        done+=1
        if done<=3 or done%5==0 or t==len(blocks)-1:
            dt=time.perf_counter()-start
            print(json.dumps(dict(block=t+1,seconds=round(dt,2),remaining=round(dt/done*(len(blocks)-t-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
