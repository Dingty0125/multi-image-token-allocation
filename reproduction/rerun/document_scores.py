"""Verify complete-document likelihoods, development replays and token accounting."""
from pathlib import Path
from base64 import b64decode
from collections import Counter,defaultdict
from struct import iter_unpack
from statistics import median
import argparse,math
from .score import read,digest,item,plan,checked,check_modules
from .inputs import MODULES
from .geometric import check_sha
import window_design as d
from mp_design import ranking

SCRIPTS=('document_inventory','document_assets','document_source','document_pdf',
         'document_inputs','document_check','document_measure','document_run')
JOBS=('lfsm3','lfeval3')
ORDER=('external','long')
K=192
S=768


def verify_sources(root,key):
    check_modules()
    assert key in JOBS
    for task in plan(['aoweval3']):checked(task,root)
    smoke=key==JOBS[0]
    cfg=read(root/key/'spec.json')
    parent=root/'aoweval3/spec.json'
    orig=read(parent)
    meta=read(root/'full-inputs.json')
    inv=read(root/'full-pixels.json')
    assert cfg['sources'].keys()==orig['sources'].keys()|{n+'.py' for n in SCRIPTS}
    for name,h in cfg['sources'].items():
        base='vtc/' if name in ('data.py','engine.py','diversity.py') else ''
        assert MODULES['programs/'+base+name]==h
    assert orig['sources'].items()<=cfg['sources'].items()
    for group in (meta['source'],inv['code']):
        for name,h in group.items():assert cfg['sources'][name+'.py']==h
    assert cfg['parents']=={'aoweval3':digest(parent)}
    assert cfg['inputs']==digest(root/'full-inputs.json')
    assert cfg['inventory']==meta['inventory']==digest(root/'full-pixels.json')
    assert cfg['index']==meta['index']==orig['index']==digest(root/'mp_data/index.json')
    assert cfg['revisions']==meta['revisions']==orig['revisions']
    assert cfg['versions']==orig['versions'] and cfg['extras']==meta['versions']
    assert not any(cfg['versions'][name]!=cfg['extras'][name] for name in ('torch','transformers'))
    assert cfg['pymupdf']==inv['versions']['pymupdf'] and cfg['extras']['pillow']==inv['versions']['pillow']
    assert cfg['smoke']==smoke and cfg['split']==('dev' if smoke else 'eval')
    assert cfg['treatment']=='documents' and cfg['model']=='3b'
    assert cfg['prefix']==meta['prefix'] and cfg['text_prefix']==meta['prefix_length']==39
    check_sha(cfg['prefix'])
    assert cfg['width']==K and cfg['order']==list(ORDER)
    assert cfg['maximum']==max(z['length'] for k in ORDER for e in meta['rows'][k] for z in e['questions'])==76
    assert cfg['limit']==cfg['offset']==0 and cfg['blocks']==(2 if smoke else 519)
    return cfg,meta


def unpack(code,n):
    u=b64decode(code,validate=True)
    assert len(u)==4*n
    values=[v for v, in iter_unpack('<f',u)]
    assert all(map(math.isfinite,values))
    return values


def finite(x):
    assert type(x) is float and 0<x and math.isfinite(x)
    return x


def verify_image(row,dev,known,c):
    assert len(row['pixels'])==len(row['visual'])>0
    ids=[]
    for j,((px,constant),v) in enumerate(zip(row['pixels'],row['visual'],strict=True)):
        info=v['check']
        for h in (v['feature'],info['order_sha'],px):check_sha(h)
        scores=unpack(v['saliency'],S)
        assert min(scores)>=0 and info['layer']==31
        assert abs(info['mean']-1)<3e-5 and abs(math.fsum(scores)/S-info['mean'])<1e-6
        ptr=sorted(range(S),key=lambda t:(-scores[t],t))
        local=sorted(ptr[:K])
        assert len(set(local))==K
        ids.append([j*S+t for t in local])
        c['boundary_ties']+=int(scores[ptr[K-1]]==scores[ptr[K]])
        c['constant_pages']+=int(constant)
        c['page_repeats']+=int(px in known)
        state=v['feature'],info['order_sha'],local,v['saliency']
        assert known.setdefault(px,state)==state
        if dev:assert info['merger'] and info['out_cosine']>.999
    assert row['ids']==d.digest(ids)


def likelihood(z,count,ref,dev,counts):
    q=z['visible']
    assert q['question_sha']==ref['key'] and q['encoded']==ref['encoded']
    for name in ('question_sha','encoded','raw'):check_sha(q[name])
    n=q['words']
    rec=z['original']
    assert 1<=n==ref['length']==rec['steps']<=76 and rec['aligned']
    assert rec['prefix']==39 and rec['extra_text']==count*(39+n)
    assert rec['visual']==K*count
    scores=rec['scores']
    assert len(scores)==count and rec['rank']==ranking(scores)
    chosen=rec['rank'][0]
    assert chosen==max(range(count),key=scores.__getitem__)
    logp=unpack(z['f32'],count*n)
    assert max(logp)<=1e-6
    for i,v in enumerate(scores):
        value=math.fsum(logp[i*n:(i+1)*n])/n
        assert math.isclose(value,v,rel_tol=5e-6,abs_tol=6e-6)
    counts.update(questions=1,comparisons=count,calls=(count+3)//4,visual=K*count,
                  query_tokens=n,text=count*(39+n),ties=int(scores.count(scores[chosen])>1))
    finite(z['seconds'])
    assert ('first_cos' in rec)==dev and bool(z['checks'])==dev
    return dict(length=n,scores=scores)


def controls(z):
    ref=z['original'];s=z['checks'];k=len(ref['scores'])
    assert s['cosine']==ref['first_cos']>.999
    assert s['repeat_batches']==len(s['ref'])==(k+3)//4
    more=[]
    for t,rec in enumerate(s['ref']):
        check_sha(rec['pos']);check_sha(rec['hidden'])
        x=ref['scores'][4*t:4*t+4]
        y=rec['scores']
        assert len(x)==len(y) and rec['slot']==ranking(x)[0]==ranking(y)[0]
        assert rec['prefix']==39+K and rec['length']==rec['prefix']+ref['steps']
        assert 0<=rec['delta']<.002 and 0<=rec['max_token']<.002
        assert max(abs(a-b) for a,b in zip(x,y,strict=True))==rec['delta']
        more.extend(y)
    assert more==s['other']
    out={}
    for label in ('other','single','reverse'):
        values=s[label]
        assert len(values)==k and ranking(values)[0]==s[label+'_top']
        diff=[i for i,j in enumerate(ranking(values)) if j!=ref['rank'][i]]
        out[label]=dict(top=s[label+'_top'],moved=diff,
                        max_gap=max(abs(a-b) for a,b in zip(ref['scores'],values,strict=True)))
    return dict(top=ref['rank'][0],cosine=ref['first_cos'],comparisons=out)

def prediction(meta,rows):
    """Project main wall time from development-only page stages and batch timings."""
    assert len(rows)==len(ORDER)
    batch=defaultdict(list)
    by_panel={}
    for g,row in zip(ORDER,rows,strict=True):
        assert len(row['profile'])==8
        sizes=Counter()
        tokens=set()
        for v in row['profile']:
            assert len(v['times'])==3 and all(finite(x) for x in v['times'])
            sizes[v['batch']]+=1
            tokens.add(v['tokens'])
            batch[v['batch']].append(median(v['times']))
        assert sizes=={k:2 for k in range(1,5)}
        assert len(tokens)==2 and min(tokens)==row['queries'][0]['visible']['words'] and max(tokens)>=76
        n=sum(len(r['positions']) for r in meta['rows'][g])
        by_panel[g]=n*row['stage']/len(row['pixels'])
    seconds=0.
    for g in ORDER:
        for r in meta['rows'][g]:
            n=len(r['positions'])
            b,last=divmod(n,4)
            seconds+=len(r['questions'])*(b*max(batch[4])+(max(batch[last]) if last else 0.))
    # Timed staging includes rendering, encoder, saliency, transfer and order checks.
    # The once-only setup pass and loading are budgeted separately from the panel work.
    raw=sum(by_panel.values())+seconds
    return dict(page=by_panel,reading=seconds,nominal=raw,budgeted=raw*1.2,
                one_time=max(r['inputs_seconds']+r['model_seconds'] for r in rows))


def generate(root,key):
    if not __debug__:raise RuntimeError('enable assertions')
    if key==JOBS[1]:
        from .document_admission import admit
        admit(root)
    cfg,meta=verify_sources(root,key)
    dev=cfg['smoke']
    counts=Counter()
    checks=[];timing=[];known={};grade={};seen=0
    setup=[];load=[]
    for g in ORDER:
        grade[g]=[]
        slots=meta['rows'][g+('_pilot' if dev else '')]
        for slot in slots:
            row=read(item(root,key,seen))
            assert row['panel']==g and row['id']==seen and row['input']==slot['index']
            assert row['unit']==slot['unit'] and row['pixels']==slot['positions']
            assert len(row['queries'])==len(slot['questions'])
            assert len(set(q['encoded'] for q in slot['questions']))==len(slot['questions'])
            n=len(row['pixels'])
            verify_image(row,dev,known,counts)
            trials=[likelihood(z,n,q,dev,counts) for z,q in zip(row['queries'],slot['questions'],strict=True)]
            assert (len(trials)==1)==dev and bool(row['profile'])==dev
            if dev:checks.extend(controls(z) for z in row['queries'])
            assert n==len(row['encode'])==len(row['io'])
            enc=sum(map(finite,row['encode']))
            io=sum(map(finite,row['io']))
            assert enc+io<=row['stage']+1.e-6
            assert sum(q['seconds'] for q in row['queries'])<=finite(row['read'])
            assert row['stage']+row['read']<=finite(row['total'])+1.e-6
            assert row['total']<=finite(row['seconds'])
            setup.append(finite(row['inputs_seconds']))
            load.append(finite(row['model_seconds']))
            counts.update(pages=n,displays=1,pixels=n*S)
            grade[g].append(dict(file=row['input'],queries=trials))
            timing.append(dict(panel=g,pages=n,questions=len(trials),encode=enc,io=io,
                               stage=row['stage'],read=row['read'],total=row['seconds']))
            seen+=1
    assert seen==cfg['blocks'] and not (root/key/f'{seen:04d}.json').exists()
    assert [counts[x] for x in ('pages','questions','comparisons','calls')]==(
        [28,2,28,8] if dev else [9846,2393,42672,11431])
    cols=('pages','questions','encode','io','stage','read','total')
    cost={g:{k:sum(z[k] for z in timing if z['panel']==g) for k in cols} for g in ORDER}
    projection=prediction(meta,[read(item(root,key,i)) for i in range(2)]) if dev else {}
    out=dict(key=key,spec=digest(root/key/'spec.json'),blocks=seen,counts=dict(counts),timing=cost,
             checks=checks,prediction=projection,seconds=sum(z['total'] for z in timing),
             setup=max(setup),load=max(load),profiles=timing)
    return grade,out


def gate(z):
    assert z['key']==JOBS[0] and len(z['checks'])==2
    assert z['prediction']['budgeted']<=5760 and z['prediction']['one_time']<=1080
    for q in z['checks']:
        assert q['comparisons']['other']['top']==q['top']
        assert not any(v['moved'] for v in q['comparisons'].values())
    return True


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('key',choices=JOBS)
    a=p.parse_args()
    _,z=generate(a.work,a.key)
    print(z['counts'],z['timing'],z['prediction'],z['checks'])
    if a.key==JOBS[0]:gate(z)
