"""Physical input assembly for fixed-size, independent receipt images. No extra attention mask."""
import torch,io,hashlib,itertools
from PIL import Image,ImageOps
from bundle_pack import user_template,predict
from cord_design import H,W,R,NAMES,text,proof,resolve,route_instruction,GENERIC,BASIC

def bits(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def canvas(blob):
    with Image.open(io.BytesIO(blob)) as x:
        img=ImageOps.exif_transpose(x).convert('RGB')
        return ImageOps.pad(img,(W*28,H*28),method=Image.Resampling.BICUBIC,color=(255,255,255),centering=(.5,.5))

def encode(eng,s):
    return eng.tokenizer(s,add_special_tokens=False).input_ids

def template_ids(eng,s,n):
    t=user_template(eng,s,n)
    assert t.count(s)==1
    left,right=t.split(s)
    a,u,c=(encode(eng,z) for z in (left,s,right))
    assert encode(eng,t)==a+u+c and a.count(eng.image_id)==n and eng.image_id not in u+c
    orig=[w for v in a+u+c for w in ([v]*R if v==eng.image_id else [v])]
    start=len(a)+n*(R-1)
    return orig,u,start,start+len(u)

def names(eng,n):
    toks=[encode(eng,' '+s) for s in NAMES[:n]]
    assert all(len(t)==1 for t in toks),toks
    return [q[0] for q in toks]

def gallery_vectors(eng,images):
    vals=[]
    for x in images:
        grid=eng.encode(eng.pixels(x))
        assert grid.shape==(H,W)
        vals.append(grid.features.flatten(0,1))
    result=torch.cat(vals)
    assert torch.isfinite(result).all()
    return result

class Pack:
    def __init__(self,eng,images,vals,perm,smoke=False):
        self.eng=eng;self.n=n=len(images)
        self.device=dev=eng.device
        self.values=vals
        self.N=N=len(vals)
        assert N==n*R and n==len(perm)
        self.prompts=[text(perm,j) for j in range(n)]
        raw=[template_ids(eng,p,n) for p in self.prompts]
        self.l,self.r=raw[0][2:]
        assert all(u[2:]==(self.l,self.r) for u in raw)
        self.uid=[u[1] for u in raw]
        self.name_ids=names(eng,n)
        self.proof=proof(perm,self.uid,self.name_ids)
        self.target=[resolve(p) for p in self.prompts]
        assert self.target==self.proof['route']
        self.ids=idx=torch.tensor([r[0] for r in raw],device=dev,dtype=torch.long)
        grids=torch.tensor([[1,H*2,W*2]]*n,device=dev)
        po=eng.net.model.get_rope_index(input_ids=idx[:1],image_grid_thw=grids,attention_mask=torch.ones_like(idx[:1]))[0]
        self.pos=po.expand(3,n,-1)
        self.vi=(idx[0]==eng.image_id).nonzero().flatten()
        self.non=(idx[0]!=eng.image_id).nonzero().flatten()
        vi=self.vi.reshape(n,R)
        assert all(torch.equal(v-v[0],torch.arange(R,device=dev)) for v in vi)
        assert (vi[1:,0]-vi[:-1,-1]==3).all() and int(vi[-1,-1])<self.l
        assert torch.equal(idx==eng.image_id,torch.zeros_like(idx,dtype=torch.bool).index_fill(1,self.vi,True))
        self.x=eng.net.get_input_embeddings()(idx)
        self.x[:,self.vi]=vals[None]
        self.checks=dict(start=int(self.vi[0]),full_len=idx.shape[1],end=int(po[0,0,-1]),
                         value_sha256=bits(vals),pos_sha256=bits(po),text_sha256=bits(self.x[:,self.non]))
        if smoke:
            batch=eng.proc(text=[user_template(eng,self.prompts[0],n)],images=images,do_resize=False,return_tensors='pt')
            assert batch.image_grid_thw.tolist()==grids.tolist()
            assert batch.input_ids.tolist()==idx[:1].tolist() and batch.attention_mask.min()==1
            built=eng.net(**{k:v.to(dev) for k,v in batch.items()},logits_to_keep=1,use_cache=True,return_dict=True)
            v=built.logits[:,-1].float()
            del built
            w=eng.prefill((self.x[:1],self.pos[:,:1]))[0].float()
            self.checks.update(official_ids=True,official_top=bool(v.argmax()==w.argmax()),
                   official_cos=float(torch.nn.functional.cosine_similarity(v,w).item()),official_err=float((v-w).abs().max()))
            assert self.checks['official_cos']>.999
            a,b=self.subset([(0,list(range(N)))])
            assert torch.equal(a,self.x[:1]) and torch.equal(b,self.pos[:,:1])

    def subset(self,choices):
        dev=self.device
        j=torch.tensor([p[0] for p in choices],device=dev,dtype=torch.long)
        ids=torch.tensor([p[1] for p in choices],device=dev,dtype=torch.long)
        assert ids.shape[0]==len(j)
        if ids.numel():
            assert 0<=ids.min() and ids.max()<self.N and (ids[:,1:]>ids[:,:-1]).all()
        index=torch.cat((self.vi[ids],self.non.expand(len(j),-1)),dim=1).sort(dim=1).values
        q=j[:,None]
        x=self.x[q,index]
        pos=self.pos[:,q,index]
        assert torch.equal(pos[:,:,-1],self.pos[:,j,-1])
        assert x.shape[1]==len(self.non)+ids.shape[1]
        assert torch.equal(x[self.ids[q,index]==self.eng.image_id].reshape(len(j),ids.shape[1],x.shape[-1]),self.values[ids])
        assert torch.equal(x[self.ids[q,index]!=self.eng.image_id].reshape(len(j),-1,x.shape[-1]),self.x[j][:,self.non])
        return x,pos

def language(eng,prompts):
    # Text-only position prediction. No label table or images given to this pass.
    n=len(prompts)
    route=[route_instruction(p) for p in prompts]
    if n>9:
        route=[s.replace('only the digit.','only the two-digit number, from 01 to 16.') for s in route]
    prefix=[encode(eng,user_template(eng,p,0)) for p in route]
    assert len(set(map(len,prefix)))==1
    def logits(ids):
        idx=torch.tensor(ids,device=eng.device)
        x=eng.net.get_input_embeddings()(idx)
        pos=torch.arange(x.shape[1],device=x.device).expand(3,len(x),-1)
        return eng.prefill((x,pos))[0].float().log_softmax(-1)
    digits=[encode(eng,str(i)) for i in range(10)]
    assert all(len(t)==1 for t in digits)
    ids=[t[0] for t in digits]
    a=logits(prefix)
    length=len(prefix[0])
    if n<=9:
        table=a[:,ids[1:n+1]]
        tokens=length
    else:
        assert n==16
        choices=[encode(eng,f'{j:02d}') for j in range(1,17)]
        assert choices==[[ids[j//10],ids[j%10]] for j in range(1,17)]
        b=logits([t+[d] for d in ids[:2] for t in prefix]).view(2,n,-1)
        table=torch.stack([a[:,ids[c//10]]+b[c//10,:,ids[c%10]] for c in range(1,17)],dim=1)
        tokens=length+2*(length+1)
    assert table.shape==(n,n) and torch.isfinite(table).all()
    return dict(text_tokens=tokens,read_tokens=length,scores=table.tolist(),pick=table.argmax(1).tolist())

def literal(eng,values):
    from vtc.engine import Grid,dense
    views=[dense(Grid(v.view(H,W,-1))) for v in values.split(R)]
    return predict(eng,eng.pack(eng.text(BASIC),views),24)
