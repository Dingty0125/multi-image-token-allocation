"""One-query timings with freshly scored previews, crossed with precomputed static galleries."""
from itertools import product
import torch
from cost_reader import (Clock,capture,read_prefix,adjustment,ordinary,summarize,serve,construct,
                         usage,nbytes,One,suffix,stamp)
from cost_design import COLD,CONTROL,REPEATS,cycle,dims,orders,need,ideal,schedule
from cord_pack import encode,bits
from mp_design import PROMPT as DOC,ranking,cue
from implicit_design import PROMPT as CHART
from polar_design3 import parse,det_text,read,request
from query_page import view
from observed_pack import integer_rank
from chart_vision import vision
from natural_mass import decode as control_reference
from natural_design import masks,document
from vtc.data import grid_image
from mp_run import resize

class Frame:
    def __init__(self,e,d,images,ranked):
        self.d=d
        if ranked:
            out=[vision(e,x,False) for x in images]
            self.values=torch.cat([q[0] for q in out])
            self.weights=[q[1].tolist() for q in out]
            self.rank=orders(self.weights,d)
        else:
            self.values=torch.cat([e.encode(e.pixels(x)).features.flatten(0,1) for x in images])
    def compact(self,e):
        d=self.d
        # view uses advanced indexing for each slice. No view refers to the full image feature storage.
        v=[view(self.values,sorted(q[:d['p']]),d['h'],d['w']) for q in self.rank]
        assert all(t.values.untyped_storage().nbytes()==nbytes(t.values) and
                   t.coords.untyped_storage().nbytes()==nbytes(t.coords) for t in v)
        return v
    def seal(self,parent):
        d=self.d;p=d['pages']
        values=self.values.chunk(p)
        if 'value_sha' in parent:
            assert bits(self.values)==parent['value_sha']
            assert [w for row in self.weights for w in row]==parent['weights']
        else:
            assert [bits(q) for q in values]==parent.get('value',parent.get('visual'))
            assert self.weights==parent['weights']
        return dict(vision=[bits(q) for q in values],dtype=str(self.values.dtype),
            dimensions=list(self.values.shape),bytes=nbytes(self.values))
def selector(e,q,views):
    source=q['src'];step=0;negative=0
    if source in ('photo','cord'):
        src,name,negative=parse(q['prompt']);assert src==source
        text=det_text(src,name) if src=='photo' else read(src)
        target=name
    else:
        target=q['question']
        text=CHART if source=='charts' else DOC
    engine_text=e.text(text)
    log=[];words=0
    if source=='photo':
        syms=[encode(e,k) for k in ('Yes','No')]
        opt=[a[0] for a in syms]
        assert all(len(k)==1 for k in syms)
        x,p=e.pack(engine_text,views)
        logits=e.prefill((x,p))[0].float()[:,opt]
        log=(logits[:,0]-logits[:,1]).tolist()
        words=len(views)*(x.shape[1]-views[0].values.shape[0])
    else:
        ids=encode(e,target)
        step=len(ids)
        assert 0<step<=512
        tokens=torch.tensor(ids,device=e.device)
        embeddings=e.net.get_input_embeddings()(tokens)
        for i in range(0,len(views),4):
            vv=views[i:i+4]
            x,p=e.pack(engine_text,vv)
            seq=torch.cat((x,embeddings.expand(len(vv),-1,-1)),1)
            pos=torch.cat((p,p[:,:,-1:]+torch.arange(1,step+1,device=e.device)[None,None,:]),-1)
            logits=e.net(inputs_embeds=seq,position_ids=pos,use_cache=False,return_dict=True,
                logits_to_keep=step+1).logits[:,:step,:].float()
            prob=logits.log_softmax(-1).gather(-1,tokens.expand(len(vv),-1)[:,:,None])[:,:,0]
            log.extend(prob.mean(1).tolist())
            words+=len(vv)*(seq.shape[1]-vv[0].values.shape[0])
            del prob,logits
    return dict(order=ranking([-z for z in log] if negative else log),scores=log,text=words,steps=step,
                visual=sum(t.values.shape[0] for t in views),neg=int(negative))

def kvcheck(state):
    import hashlib
    kv,counts,cut,base=state
    arrays=[v for layer in kv.layers for v in (layer.keys,layer.values)]
    assert all(v.shape[0]==1 and v.shape[2]==cut for v in arrays)
    codes=''.join(bits(v) for v in arrays).encode('ascii')
    return hashlib.sha256(codes).hexdigest()
def storage(cache):
    values=[v for x in cache.blocks for layer in x[0].layers for v in (layer.keys,layer.values)]
    values+=[v for obj in cache.views or [] for v in (obj.values,obj.coords)]
    assert all(v.device==values[0].device for v in values)
    unique={v.untyped_storage().data_ptr():v.untyped_storage().nbytes() for v in values}
    assert len(unique)==len(values)
    return sum(unique.values())

def fresh(e,mode,d,q,images=None,frame=None,proof=False):
    assert (frame is None)!=(images is None)
    timer=Clock(e)
    if images is not None:
        frame=Frame(e,d,images,mode not in ('dense','probe'))
        timer.mark('vision')
    b=One(e,frame.values,d['h'],d['w'],q['prompt'])
    timer.mark('input')
    route=None;ids=None;counts=[];nominal=[]
    if mode=='probe':
        tokens=integer_rank(b)
        ids=sorted(sorted(range(len(tokens)),key=lambda j:(-tokens[j],j))[:d['total']])
    elif mode!='dense':
        if need(mode,d):
            route=selector(e,q,frame.compact(e))
        ids,counts,nominal=schedule(mode,d,frame.rank,route['order'] if route else None)
    timer.mark('route')
    if mode in CONTROL:
        state=capture(e,b,ids,counts)
        timer.mark('prefix')
        x,p=b.x[:,b.l:],b.pos[:,:,b.l:]
        v=adjustment(counts,nominal,e.device)
        timer.mark('pack')
        tokens,logits=read_prefix(e,state,x,p,v,timer)
        prefix=state[2]
    else:
        tokens,logits=ordinary(e,b,ids,timer)
        prefix=0
    assert ideal(mode,d)==[len(ids) if ids is not None else b.N,route['visual'] if route else 0]
    ans=summarize(timer,tokens,logits,route,ids,
            dict(counts=counts,nominal=nominal,reader_text=b.x.shape[1]-(b.l if prefix else b.N),prefix=prefix),b)
    if mode in CONTROL and proof:ans["kv_digest"]=kvcheck(state)
    return ans

def requests(src,payload):
    if src in ('photo','cord'):
        images,items=payload
        q=[dict(src=src,prompt=request(src,items,0,j)) for j in (0,1)]
    elif src=='charts':
        hw,rows=payload
        images=[grid_image(v.image()) for v in rows]
        q=[dict(src=src,prompt=a.prompt(),question=a.question.strip()) for a in rows]
    else:
        assert src=='mp'
        row,text,raw=payload
        images=[resize(x) for x in raw]
        q=[dict(src=src,prompt=cue(text),question=text.strip())]
    h,w=images[0].height//28,images[0].width//28
    assert all(v.size==(w*28,h*28) for v in images)
    return images,q,dims(src,h,w,len(images))

def compare(trial,ref):
    assert trial.get("kv_digest")==ref.get("kv_digest")
    assert trial['ids']==ref['ids'] and trial['counts']==ref['counts'] and trial['nominal']==ref['nominal']
    assert trial['prefix']==ref['prefix'] and trial['reader_text']==ref['reader_text'] and trial['route']==ref['route']
    return dict(same=trial['output']==ref['output'],first=trial['output'][0]==ref['output'][0],logits=trial['logits']==ref['logits'])

def gallery_run(e,d,q,features,mode,witness,proof=False):
    cache,detail=construct(e,features,mode)
    detail["backing_storage"]=storage(cache)
    if proof:detail["kv_digests"]=[kvcheck(x) for x in cache.blocks]
    shots=[]
    for j in (0,1):
        shots.append(serve(e,cache,q[j],selector,witness[j]))
        if proof:
            digests=[kvcheck(x) for x in cache.blocks]
            assert digests==detail["kv_digests"]
            idx=cache.selections.index(shots[-1]['ids'])
            shots[-1]['kv_digest']=digests[idx]
    assert all(x[0].get_seq_length()==x[2] for x in cache.blocks)
    assert detail['bytes']==cache.bill()
    return dict(**detail,shots=shots)

def one_cycle(e,d,q,images,parent,i,rep,smoke):
    cold={}
    order=list(cycle(COLD,i,rep))
    for name in order:
        cold[name]=fresh(e,name,d,q[0],images=images,proof=smoke)
    data=dict(cold=cold,order=order)
    prep=Clock(e)
    features=Frame(e,d,images,True)
    prep.mark('vision')
    data['preparation']=prep.report()
    data['frame']=features.seal(parent)
    rows=[]
    for prompt in q:
        rows.append(One(e,features.values,d['h'],d['w'],prompt['prompt'],images,smoke))
    for b in rows:
        assert b.l-b.N==14+2*d['pages']
    data['inputs']=[dict(user=b.user,pack=b.checks) for b in rows]
    if d['pages']==2:
        warm={};rebuild={};drift={}
        ids=[]
        for name in cycle(CONTROL,i,rep):
            calls=('saved','fresh') if (i+rep)%2==0 else ('fresh','saved')
            for phase in calls:
                ids.append(phase+'.'+name)
                if phase=='fresh':rebuild[name]=fresh(e,name,d,q[1],frame=features,proof=smoke)
                else:warm[name]=gallery_run(e,d,q,features,name,rows,smoke)
            drift[name]=[compare(cold[name],warm[name]['shots'][0]),compare(rebuild[name],warm[name]['shots'][1])]
            assert all(z['logits'] and z['same'] for z in drift[name])
        data.update(saved=warm,fresh=rebuild,agreement=drift,reuse_order=ids)
    if smoke:
        ref=[]
        for j,b in enumerate(rows):
            choice=(cold if not j else data['fresh'])['M']['route']['order']
            k=d['k']
            chosen=sorted(choice[:2])
            if d['pages']==2:
                layout=masks(k,features.weights)
            else:
                b.active_pages=chosen
                layout=document(k,sum(features.weights,[]),chosen,d['n'])
            y,_,_=control_reference(e,b,layout,'text',True,maxlen=4)
            test={}
            for name,z in [('B',4),('M',5),('O',8)]:
                loc=z if choice[0]==chosen[0] else 8-z
                actual=(cold if not j else data['fresh'])[name]
                assert actual['ids']==layout[loc]
                full=e.unpack(torch.tensor([actual['output']],device=e.device))[0]
                test[name]=dict(reference=y[loc],measured=full,same=full['pred']==y[loc]['pred'])
            ref.append(test)
        data['reference']=ref
    return data

def run(e,src,payload,parent,i,smoke):
    images,q,d=requests(src,payload)
    assert len(q)==(1 if src=='mp' else 2)
    if i==0:
        warmup=one_cycle(e,d,q,images,parent,i,1,False)
        del warmup
    measurements=[]
    for rep in range(REPEATS):
        measurements.append(one_cycle(e,d,q,images,parent,i,rep,smoke))
    return dict(dims=d,runs=measurements,preheated=(i==0))
