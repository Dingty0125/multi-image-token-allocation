"""Development timing only. Include complete diagnostic computations and hook overhead."""
import hashlib,time,torch
from twoblock_core import Blocks,Upper,compare_logits,timer
from twoblock_design import choices,paired
from block_cost_design import OUTPUT,METHODS,shape,positions,schedule
from one_gallery import One
from chart_vision import vision

def checksum(x):
    return hashlib.sha256(repr(x).encode()).hexdigest()

class Events:
    def __init__(self,cuda,depth):
        self.cuda=cuda
        self.history=[[] for i in range(depth)]
        self.last=None
    def now(self):
        if self.cuda:
            x=torch.cuda.Event(enable_timing=True)
            x.record()
            return x
        return time.perf_counter_ns()
    def before(self,layer,args,kw):
        assert self.last is None
        i=layer.self_attn.layer_idx
        h=args[0]
        assert h.ndim==3 and h.shape[0]==1
        self.last=(i,h.shape[1],self.now())
    def after(self,layer,args,kw,out):
        end=self.now()
        i,n,start=self.last
        assert i==layer.self_attn.layer_idx and out[0].shape[1]==n
        self.last=None
        self.history[i].append((n,start,end))
    def report(self):
        assert self.last is None
        out=[]
        for row in self.history:
            v=[[n,a.elapsed_time(b) if self.cuda else (b-a)/1.e6] for n,a,b in row]
            assert all(x[1]>=0 for x in v)
            out.append(v)
        return out

def evaluate(views,mode):
    b=views[0];e=b.eng
    if mode=='Dense':
        a=e.unpack(e.decode(e.prefill((b.x,b.pos)),OUTPUT,fixed=True))
        return a,dict()
    if mode=='S':
        backward=Blocks(views[1],False)
        alt=backward.scores
        del backward
    stage=Blocks(b,False)
    policy=choices(stage.scores['L1.final'],b.M)
    desc=dict(top=checksum(policy['top']),direct=checksum(policy['direct']),original=policy['unclipped'],q=policy['q'])
    if mode=='Raw':
        a,_,_,dims=stage.ordinary([policy['top']],OUTPUT)
        assert dims['width']==1
        return a,desc
    if mode=='S':
        entry=paired([stage.scores,alt],b.M)[0]
        weight=entry['rules'][3][1]
        assert entry['direct']==policy['direct']
        desc['other']=b.M-choices(alt['L1.final'],b.M)['q']
    else:weight=policy['q'] if mode=='O' else b.M//2
    one=Upper(stage,dict(masks=[policy['direct']]))
    y,z,checks=one.run([[0,weight,b.M-weight]],OUTPUT,False)
    assert checks['active']==[[policy['q'],b.M-policy['q']]]
    desc.update(weight=weight)
    return y,desc

def trial(views,mode):
    b=views[0];e=b.eng;device=b.device
    cuda=device.type=='cuda'
    layers=e.net.model.language_model.layers
    tracker=Events(cuda,len(layers));hooks=[]
    for layer in layers:
        hooks.extend([layer.register_forward_pre_hook(tracker.before,with_kwargs=True),
                      layer.register_forward_hook(tracker.after,with_kwargs=True)])
    backup=e.eos;e.eos=[]
    try:
        start=timer(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            base=torch.cuda.memory_allocated(device)
        else:base=0
        answers,info=evaluate(views,mode)
        elapsed=timer(device)-start
        peak=torch.cuda.max_memory_allocated(device) if cuda else 0
    finally:
        e.eos=backup
        for h in hooks:h.remove()
    assert len(answers)==1 and answers[0]['generated']==OUTPUT
    events=tracker.report()
    seq=b.x.shape[1];n=b.M;depth=len(layers)
    assert [[x[0] for x in v] for v in events]==shape(mode,n,seq,depth)
    units=positions(mode,n,seq,depth)
    return dict(method=mode,answer=checksum(answers[0]['pred']),peak=peak,base=base,wall=elapsed,history=events,
                units=units,details=info)

def run(e,inputs,prompt,hw,smoke,index):
    h,w=hw;uv=[vision(e,img,False)[0] for img in inputs]
    views=[One(e,torch.cat(uv[::t]),h,w,prompt,inputs[::t],smoke) for t in (1,-1)]
    assert views[0].checks==views[1].checks
    if index==0:
        for mode in METHODS:trial(views,mode)
    runs=[[trial(views,k) for k in schedule(index,i)] for i in range(1 if smoke else 2)]
    assert len({r['details']['top'] for trial0 in runs for r in trial0 if r['method']!='Dense'})==1
    assert len({r['details']['direct'] for trial0 in runs for r in trial0 if r['method']!='Dense'})==1
    return dict(pack=views[0].checks,n=h*w,depth=len(e.net.model.language_model.layers),runs=runs)

