"""Independent reconstruction of the display geometry, positional IDs and origins."""
from collections import Counter
from functools import lru_cache
from math import fsum,isfinite
import numpy as np
from . import balanced_layout as bp
from .score import read,digest,item,plan,checked,check_modules,selection
from .geometric import check_sha
from mp_design import tasks,PROMPT
import window_design as d

FILES={'window_run','window_proof','window_reader','window_selector','window_design',
       'ordinary_proof3','balanced_pack','balanced_design'}


def link_panel(work,key):
    check_modules()
    steps=plan([key])
    for step in steps:checked(step,work)
    spec=read(work/key/'spec.json')
    index=work/'mp_data/index.json'
    assert spec['index']==digest(index)
    data=read(index)['rows']
    refs={x['qid']:x for x in data}
    assert len(refs)==len(data)==5187
    dev=spec['smoke']
    panel=spec['treatment']
    m=key[-1]
    select=spec['select']
    name,deps=d.ancestry(panel,dev,m,select)
    groups,donors,hit=d.schedule(data,panel,dev)
    assert name==key and spec['source']==deps[0] and spec['model']==d.READERS[m]
    assert spec['order']==d.digest(groups) and spec['donors']==d.digest(donors)
    assert spec['collision']==hit==(None if panel=='window' else 27)
    assert spec['selector']==PROMPT and spec['cap']==32
    assert sorted(set(spec['eos']))==spec['eos'] and spec['eos']
    shape=d.size(panel,dev,groups,select)
    assert all(spec[k]==v for k,v in shape.items())
    assert spec['parents']=={k:digest(work/k/'spec.json') for k in deps}
    programs={}
    for k in deps:
        before=read(work/k/'spec.json')
        assert before['index']==spec['index'] and before['versions']==spec['versions']
        for f,v in before['sources'].items():assert programs.setdefault(f,v)==v
    assert programs.items()<=spec['sources'].items()
    assert set(spec['sources'])==set(programs)|{p+'.py' for p in FILES}
    native=read(work/('mppsm'+m)/'spec.json')
    assert native['revisions']==spec['revisions']
    if not select:
        source=read(work/spec['source']/'spec.json')
        assert source['model']=='3b' and source['select']
        for k in ('order','index','donors','collision','selector','limit','offset','blocks','unique',
                  'smoke','questions','versions','split','galleries','treatment'):assert spec[k]==source[k]
    if panel!='window':
        assert donors==[d.project(v['row']) for v in tasks(data,'dev')]
        for i,r in enumerate(donors):
            past=read(item(work,'mpdev3',i))
            assert all(past[k]==r[k] for k in ('qid','n','doc'))
    if panel=='double':
        earlier=selection(data,dev,0,int(dev))
        for unit in earlier:
            for g in unit['galleries']:g['items']=[d.project(v) for v in g['items']]
        assert groups==earlier
    return spec,groups,donors,refs


def block(work,key,spec,index,part):
    select=spec['select'];panel=spec['treatment']
    meta=read(item(work,key,index))
    assert meta['key']==part['key'] and meta['order']==d.digest(part) and meta['seconds']>0
    assert len(meta['galleries'])==len(part['galleries'])
    keys=[]
    if not select or panel=='double':keys.append(spec['source'])
    if panel=='double':keys.append('mpp'+spec['source'][2:])
    if panel=='window' and spec['smoke'] and not select:keys.append('mppsm'+key[-1])
    assert meta['parents']=={k:digest(item(work,k,index)) for k in keys}
    other={k:read(item(work,k,index)) for k in keys}
    assert all(z['key']==part['key'] for z in other.values())
    if not select:assert other[spec['source']]['order']==meta['order']
    return meta,other


def ranks(meta,m,smol,smoke):
    assert len(meta['visual'])==m
    for v in meta['visual']:check_sha(v)
    if smol:
        assert set(meta)=={'tiles','prefix','suffix','token','visual'}
        assert meta['tiles']==m*5 and meta['prefix'].count(meta['token'])==405*m
        assert meta['token'] not in meta['suffix']
        return [[i+405*j for i in bp.tiled()] for j in range(m)]
    assert set(meta)=={'weights','vision','visual'} and len(meta['weights'])==len(meta['vision'])==m
    ranked=[]
    for j,(w,v) in enumerate(zip(meta['weights'],meta['vision'],strict=True)):
        check_sha(v['order_sha'])
        assert len(w)==768 and all(isfinite(x) and x>=0 for x in w)
        assert abs(fsum(w)/768-1)<3e-5 and abs(fsum(w)/768-v['mean'])<3e-6
        if smoke:assert v['merger'] and v['out_cosine']>.999
        ranked.append([i+768*j for i in sorted(range(768),key=w.__getitem__,reverse=True)])
    return ranked


def rebuild(meta,panel,n,smol,dev):
    m=2 if panel=='window' else 3
    ranked=ranks(meta,m,smol,dev)
    rows={}
    for j in range(m):
        rows['one'+str(j)]=sorted(ranked[j][:384])
        rows['ratio'+str(j)]=sorted(v for slot,seq in enumerate(ranked) for v in seq[:336 if slot==j else 48//(m-1)])
    widths={384,576,768}
    if m==3:
        widths.add(480)
        for r in (d.COUNT if dev else (n,)):
            widths.update(384+3*j for j in {128//r,-(-128//r)})
    for k in sorted(widths):rows['b'+str(k)]=sorted(v for seq in ranked for v in seq[:k//m])
    rows['dense']=list(range((405 if smol else 768)*m))
    assert rows==d.plans(panel,n,dev,meta.get('weights'))
    return rows


@lru_cache(None)
def qwen(m,words):
    """768 visual sites per processed page, 32 rows and 24 columns in the full prompt."""
    rows=[(j,)*3 for j in range(15)]
    vi=[]
    for j in range(m):
        low=15+34*j
        vi.extend(range(len(rows),len(rows)+768))
        rows.extend((low,low+k//24,low+k%24) for k in range(768))
        rows.append((low+32,)*3)
        if j<m-1:rows.append((low+33,)*3)
    start=len(rows)
    rows.extend((low+33+k,)*3 for k in range(words+5))
    return np.asarray(rows,dtype='<i8').T,np.asarray(vi),start


def positions(rec,meta,m,smol,bank):
    q=rec['pack']
    if smol:
        start=len(meta['prefix'])
        vi=np.flatnonzero(np.asarray(meta['prefix'])==meta['token'])
        assert len(vi)==m*405 and np.all(np.diff(vi.reshape(-1,81),axis=1)==1)
        n=start+rec['user_count']+len(meta['suffix'])
        pos=np.tile(np.arange(n,dtype='<i8'),(3,1))
    else:
        pos,vi,start=qwen(m,rec['user_count'])
    n=pos.shape[-1]
    assert q['pos_sha']==bp.fingerprint(pos) and q['start']==vi[0] and q['end']==pos[0,-1] and q['full_len']==n
    assert set(bank)==set(rec['answers'])==set(rec['shapes'])
    non=np.setdiff1d(np.arange(n),vi)
    for name,x in bank.items():
        indices=np.sort(np.r_[non,vi[x]])
        cut=start-len(vi)+len(x)
        assert np.array_equal(indices[cut:],np.arange(start,n))
        shape=dict(seq=len(indices),cut=cut,pos=bp.fingerprint(pos[:,indices]),prefix=bp.fingerprint(pos[:,indices[:cut]]))
        assert shape==rec['shapes'][name]
    return n-len(vi)


def official(rec,eos,smol):
    dev=rec['controls']
    manual=bp.trace(dev['manual'],eos)
    dense=bp.trace(rec['answers']['dense'],eos)
    assert dev['reverse']==rec['answers']
    v=dev['stock']
    assert v['generated']==v['manual']==manual['tokens'] and v['same'] and v['top1']
    assert v['exact_vision'] and v['cos']>.99 and v['visual_cos']>.999 and v['max_abs']>=0
    assert v['official_x']==v['manual_x']==dev['stock_sha'] and v['ids']==rec['ids_sha']
    assert v['pred'].items()<=manual.items() and sorted(v['eos'])==eos
    assert len(v['steps'])==len(v['manual'])
    check_sha(dev['stock_sha'])
    if smol:assert manual==dense and dev['stock_sha']==rec['input_sha']
    return dict(cos=v['cos'],max_abs=v['max_abs'],length=manual['generated'],cap=manual['capped'],
                features_changed=rec['input_sha']!=dev['stock_sha'],changed=dense['tokens']!=manual['tokens'],
                reverse=len(dev['reverse']))
