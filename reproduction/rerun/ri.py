"""Verify the saved priority components, reconstructed masks, predictor and real decoder traces."""
from collections import Counter
from .inputs import check_modules
from . import ri_dual_checks as dual
from ri_controls import EXTRA
from hashlib import sha256
from pathlib import Path
import argparse,json,os,math
import numpy as np
from analysis import ri as app
from .score import (amount,digest,read,item,inventory,request,request_choice,plan,checked,store_grade)
from .encoding import geo,validate_level,compare,metric
from .mixed import spatial,verify_masks
from geometric_design import positions
from fraction_design import schedule
from polar_design3 import parse
from ri_design import transform,canonical,same_bag,menu,design,REPEATED

# Independent CPU preflight with stock 3B and 7B processors. Each digest covers, in inventory
# order, the SHA256 of the prompt, serialized user IDs, and little-endian packed int64 IDs.
TEMPLATE={'dev':'ae4c64defa96e308c8c1228c035666dee04a336f1bf2550de35f177c1540f508',
          'train':'62fb216c676e3ac9803c64ad1158726a7b5f308c0bbb2fb9f659c5aeac2fb744'}


def route(text,signals,form):
    """Only the visible words and the original two 3B presence scores determine the slot."""
    source,text_name,neg=parse(canonical(text) if form=='W' else text)
    assert source=='cord'
    x,y=signals[text_name]['ll']['scores']
    assert math.isfinite(x) and math.isfinite(y)
    pick=int(y<x if neg else y>x)
    assert pick==request_choice(canonical(text) if form=='W' else text,signals)
    return pick


def verify_scores(record):
    raw,z=map(np.array,(record['raw'],record['scores']))
    assert raw.shape==(3,768) and z.shape==(768,) and np.isfinite(raw).all() and np.isfinite(z).all()
    assert np.array_equal(raw,raw.astype('f')) and np.array_equal(z,z.astype('f'))
    assert np.max(np.abs(raw[:2]))<1.0001 and 0<=min(raw[2])<=max(raw[2])<math.log(384)+.001
    for i,a in enumerate(record['counts']):
        idx=record['member'][384*i:384*(i+1)]
        assert len(idx)==384 and len(a)==16 and sum(a)==384
        assert all(type(v) is int and 0<=v<16 for v in idx)
        assert a==np.bincount(idx,minlength=16).tolist()
        assigned=np.asarray(a)[idx]
        upper=np.log(384/assigned)
        u=raw[2,384*i:384*(i+1)]
        assert np.all(u<=upper+.0001)
    assert len(record['member'])==768 and len(record['counts'])==2
    r=raw.astype('f')
    calc=sum((v-v.mean())/(v.std()+np.float32(1.e-6)) for v in r)
    diff=float(abs(calc-z).max())
    assert diff<.0001
    return diff


def ids(h):
    assert isinstance(h,str) and len(h)==192 and set(h)<=set('0123456789abcdef')
    return [i for i,c in enumerate(f'{int(h,16):0768b}'[::-1]) if c=='1']


def rebuild(rec,sal,prior,stats):
    r=rec['ri']
    stats['score_check']=max(stats['score_check'],verify_scores(r))
    scores=r['scores']
    whole=sorted(range(768),key=lambda i:(-scores[i],i))
    def ranked(tag,j):
        if tag=='R':return sorted(range(j*384,(j+1)*384),key=lambda i:(-scores[i],i))
        if tag=='G':return [j*384+i for i in spatial()]
        assert tag=='S'
        return sorted(range(j*384,(j+1)*384),key=lambda i:(-sal[j][i%384],i))
    orders={t:[ranked(t,j) for j in range(2)] for t in 'SGR'}
    expected=design(sal,scores)
    output=[]
    for k,h,b,m in zip(app.WIDTHS,rec['membership'],prior,expected,strict=True):
        assert k==b['k']==m['k'] and m['schedule']==b['schedule']==schedule(384,k)
        names=app.RANKS+(('R0','R1') if k==96 else ())
        assert names==menu(k) and set(h)==set(names)
        masks={t:ids(h[t]) for t in names}
        for t,v in masks.items():
            assert len(v)==k
            if t in app.BAL:
                want=orders[t[0]][0][:k//2]+orders[t[1]][1][:k//2]
            elif t=='Pool':want=whole[:k]
            elif t in ('R0','R1'):want=orders['R'][int(t[-1])][:k]
            else:
                left=k//8 if t[-1]=='1' else 7*k//8
                want=orders[t[0]][0][:left]+orders[t[0]][1][:k-left]
            assert v==sorted(want)==m['images'][t]
            if t in REPEATED:assert v==b['images'][REPEATED[t]]
        output.append(masks)
    return output


def prompt(rec,text,form,source,prior,j,dev):
    assert rec['key']==j and rec['prompt_sha']==sha256(text.encode()).hexdigest()
    u=rec['user']
    assert len(u)>0 and all(type(v) is int and v>=0 for v in u)
    assert rec['user_sha']==sha256(str(u).encode('ascii')).hexdigest()
    assert rec['span']==[786,786+len(u)]
    p=rec['pack']
    for v in (p['text_sha'],p['pos_sha'],rec['ids_sha']):geo.check_sha(v)
    assert p['full_len']==791+len(u) and p['start']==15 and p.get('ids',False)==dev
    if form=='A':
        assert u==source['user'] and p==source['pack']
        assert all(rec[t]==prior[t] for t in ('prompt_sha','user_sha','pack','key'))
    return (' '.join(rec[t] for t in ('prompt_sha','user_sha','ids_sha'))+'\n').encode('ascii')


def smoke(rec,form,prior,stats,s):
    c=rec['official'];check=rec['fp64']
    if not s['smoke']:
        assert not c and not check
        return
    info=c['stock']
    ans=rec['full']['answers'][0]
    assert info['same'] and info['top1'] and info['exact_vision']
    assert info['generated']==info['manual']==ans['tokens']
    assert len(info['steps'])==len(ans['tokens']) and info['pred'].items()<=ans.items()
    assert sorted(info['eos'])==s['eos'] and .99<info['cos']<1.01 and .999<info['visual_cos']<1.01
    assert info['official_x']==info['manual_x'] and info['ids']==rec['ids_sha']
    if form=='A':
        assert rec['full']==prior['sanity']['full']
        assert info['official_x']==prior['sanity']['official']['stock']['official_x']
    stats['official'][form]+=1
    f=stats['fp64']
    assert len(check['raw'])==3 and all(math.isfinite(v) and v>=0 for v in check['raw']+[check['score']])
    assert len(check['changed'])==14
    for k,v in check['changed'].items():
        assert 0<=v<=int(k.split('.')[1])
        f['replaced.'+k]+=v
    f['assignments']+=check['member']
    for t,v in zip(['r','c','u','score'],check['raw']+[check['score']],strict=True):
        f['max.'+t]=max(f.get('max.'+t,0),v)


def extract(s,rec,word,prior,origin,loc,target,masks,stats,controls=None):
    dev=s['smoke'];length=rec['pack']['full_len']
    got={};links={};pool=[];dups=[]
    for idx,(k,q,plan,mask) in enumerate(zip(app.WIDTHS,rec['levels'],prior['levels'],masks,strict=True)):
        assert k==q['k']==plan['k']
        geo.direct(q['direct'],len(menu(k)),length-768+k,s['eos'])
        row=dict(zip(menu(k),q['direct']['answers'],strict=True))
        seen={}
        for t,y in row.items():
            got[f'{word}.{k}.{t}']=y
            assert y==seen.setdefault(tuple(mask[t]),y)
        dups.append(len(row)-len(seen))
        pool.append(sum(i<384 for i in mask['Pool']))
        step=q['split']
        if word=='W':
            if controls is not None:
                dual.reverse(q['direct'],q['reverse'])
                dual.reverse(rec['one'],rec['one_reverse'])
            assert not step
            continue
        for t,i in REPEATED.items():
            links[f'repeat.{k}.{t}']=(row[t],plan['direct']['answers'][i])
        validate_level(step,dict(k=k,schedule=schedule(384,k)),s,length)
        for tag,(level,which) in positions().items():
            if level==idx:got[tag]=step['outputs'][which]
        base=[row[t] for t in ('RR','RO0','RO1')]
        for lab,y,i in zip(('RR','RO0','RO1'),base,(0,3,6),strict=True):
            name=f'{k}.{lab}'
            assert got[app.reverse_map(name)]==step['outputs'][i]
            links['native.'+name]=(y,step['outputs'][i])
        if not dev:
            assert not step['combined']
            continue
        if controls is not None:
            ref=controls[(*loc,k)]
            assert ref['masks']==rec['membership'][idx]
            dual.verify(s,q,length,stats,loc,lambda p:metric(p,target),ref)
            continue
        for name,cmp,data in [('triple',step['anchors'],step['anchors']['direct']['answers']),
                              ('combined',step['combined'],base)]:
            for i,top,cos,y in zip([0,3,6],cmp['top'],cmp['cos'],data,strict=True):
                assert type(top) is bool and .99<cos<1.01
                a=step['outputs'][i]
                compare(stats,name,a,y,top,cos,loc+[k,i],lambda p:metric(p,target))
                flags=dict(sequence=a['tokens']!=y['tokens'],trace=a!=y,cap=a['capped']!=y['capped'],
                           tie=(0 in a['gaps'])!=(0 in y['gaps']))
                for label,flag in flags.items():stats[name][label]+=int(flag)
                if any(flags.values()):
                    stats['traces'].append(dict(check=name,row=loc+[k,i],changed=[k for k,b in flags.items() if b]))
    if word=='A':
        assert not rec['one'] and bool(rec['full'])==dev
        full=origin['full']['joint']
        one=origin['one']['joint']
        if dev:assert rec['full']==full
    else:full=rec['full'];one=rec['one']
    geo.direct(full,1,length,s['eos'])
    geo.direct(one,2,length-384,s['eos'])
    got[word+'.Full']=full['answers'][0]
    for j,v in enumerate(one['answers']):got[f'{word}.384.R{j}']=v
    return got,links,pool,dups


def score_record(outputs,pairs,columns,items):
    target,other=items
    def values(a):
        v,s,g=metric(a['pred'],target)
        _,r,h=metric(a['pred'],other)
        return [s,g,r,h,int(v is None),int(a['capped']),int(a['margin']==0),int(0 in a['gaps'])]
    def change(a,b):
        u=metric(a['pred'],target);v=metric(b['pred'],target)
        x=[a['pred']!=b['pred'],u[0]!=v[0],u[1]!=v[1],u[2]!=v[2],
           a['generated']!=b['generated'],a['tokens'][0]!=b['tokens'][0],a['tokens']!=b['tokens'],
           a['capped']!=b['capped'],a!=b,(0 in a['gaps'])!=(0 in b['gaps'])]
        return list(map(int,x))
    assert set(pairs)==set(columns)
    y=[values(outputs[t]) for t in app.COLS]
    c=[change(*pairs[t]) for t in columns]
    result=dict(zip(app.FIELDS,map(list,zip(*y)),strict=True))
    result['changes']=dict(zip(app.DIFF,map(list,zip(*c)),strict=True))
    return result


def movement(v,group,f):
    def removed(a,b,tag):
        return [len(set(x[tag])-set(y[tag])) for x,y in zip(a,b,strict=True)]
    out=[]
    for c in (0,1):
        a,b=v[2*c:2*c+2]
        x,y=a['W'],b['W']
        assert x['ri']==y['ri'] and x['membership']==y['membership'] and x['pack']['pos_sha']==y['pack']['pos_sha']
        assert x['span']==y['span']
        r,u=a['A']['ri'],b['A']['ri']
        assert r['raw'][1:]==u['raw'][1:] and r['member']==u['member']
        diff=sum(int(x!=y) for x,y in zip(r['raw'][0],u['raw'][0],strict=True))
        d=dict(group=group,display=f,cue=c,length=len(x['user']),exchange=same_bag(x['user'],y['user']),relevance=diff)
        for w in app.FORMS:
            left,right=([{t:ids(q[t]) for t in ('RR','Pool')} for q in rec[w]['membership']] for rec in (a,b))
            d[w]=removed(left,right,'RR')+removed(left,right,'Pool')
        out.append(d)
    return out


def generate(work,key):
    if not __debug__:raise RuntimeError('enable assertions')
    check_modules()
    if key not in app.KEYS+app.SMOKE:raise KeyError(key)
    if key in app.KEYS:dual.require_both(work)
    for job in plan([key]):checked(job,work)
    s=read(work/key/'spec.json')
    dev=key in app.SMOKE
    src='mx'+key[2:]
    ez='ez'+key[2:]
    rank='rk'+key[2:]
    det=rank[:-1]+'3'
    parents=(src,ez,rank,det)
    assert s['model']==key[-1]+'b' and s['dataset']=='cord' and s['smoke']==dev
    assert s['backend']=='math' and s['direct_backend']=='default_sdpa'
    assert tuple(s['widths'])==app.WIDTHS and tuple(s['orders'])==app.BAL
    assert s['eps']==1e-6 and s['prototypes']==16 and s['menus']==[list(menu(k)) for k in app.WIDTHS]
    assert (s['source'],s['layout_key'],s['rank'],s['retriever'])==parents
    assert s['parents']=={k:digest(work/k/'spec.json') for k in parents}
    old=read(work/src/'spec.json')
    assert s['versions']==old['versions'] and s['eos']==old['eos'] and s['cap']==old['cap']==24
    assert old['sources'].items()<=s['sources'].items()
    amended=key=='rism7'
    assert ('development_control' in s)==amended
    extra=set(EXTRA) if amended else set()
    assert set(s['sources'])-set(old['sources'])=={'ri_'+a+'.py' for a in ('design','run','pack')}|extra
    tasks,desc,index=inventory(work,'cord',s['split'])
    if dev:tasks=tasks[:1]
    assert len(tasks)==s['blocks']==(1 if dev else 186) and s['questions']==16*len(tasks)
    assert s['stats']==desc==old['stats'] and s['index']==index==old['index']
    mapping={u:i for i,u in enumerate(sorted(k for k,_ in tasks))}
    assert len(mapping)==len(tasks)
    stats=dict(official=Counter(),triple=Counter(),combined=Counter(),exceptions=[],traces=[],fp64=Counter(),score_check=0.)
    records=[];swaps=[]
    token=[sha256(),sha256()]
    for i,(uid,pair) in enumerate(tasks):
        b,prev,raw,sal,detector=[read(item(work,k,i)) for k in (key,*parents)]
        controls=dual.start(s,b,stats) if amended else None
        assert uid==b['key']==prev['key']==raw['key']==sal['key']==detector['key']
        assert math.isfinite(b['seconds']) and b['seconds']>0
        assert b['uids']==prev['uids']==sal['uids']==raw['uids']==detector['uids']==[o['uid'] for o in pair]
        assert b['value']==prev['value']==sal['value']==raw['value']
        assert b['parents']=={k:digest(item(work,k,i)) for k in parents}
        assert prev['parents']=={k:b['parents'][k] for k in (ez,rank,det)}
        assert raw['parents']=={k:b['parents'][k] for k in (rank,det)}
        assert sal['detector']==(None if rank==det else b['parents'][det])
        equal=len(set(amount(r['totals'][0]) for r in pair))==1
        assert len(b['galleries'])==2
        group=mapping[uid]
        for f,(g,h,m,d) in enumerate(zip(b['galleries'],prev['galleries'],raw['galleries'],detector['orders'],strict=True)):
            assert d['flip']==f and g['meta']==h['meta']==m['meta']
            weights=sal['weights'][::1-2*f]
            verify_masks(h['configs'],weights)
            assert len(g['answers'])==4
            for j,(entry,base,original) in enumerate(zip(g['answers'],h['answers'],m['answers'],strict=True)):
                text=request('cord',pair,*divmod(j,2))
                assert set(entry)=={'A','W'}
                y=(j//2)^(j%2)
                slots=[];got={};links={};pools=[];dups=[]
                for w,sentence in (('A',text),('W',transform(text))):
                    rec=entry[w]
                    token[f].update(prompt(rec,sentence,w,sal['orders'][f]['prompts'][j],base,j,dev))
                    if not j and w=='A':assert rec['ids_sha']==g['meta']['ids']
                    slots.append(route(sentence,d['signals'],w))
                    masks=rebuild(rec,weights,h['configs'],stats)
                    smoke(rec,w,base,stats,s)
                    v,c,t,u=extract(s,rec,w,base,original,[f,j],pair[y],masks,stats,controls)
                    assert v.keys().isdisjoint(got) and c.keys().isdisjoint(links)
                    got.update(v);links.update(c);pools.extend(t);dups.extend(u)
                assert slots[0]==slots[1]==request_choice(text,d['signals'])
                assert got.keys()==set(app.COLS)
                for name in app.READS:links['word.'+name]=(got['A.'+name],got['W.'+name])
                scores=score_record(got,links,app.LINKS,(pair[y],pair[1-y]))
                records.append(dict(group=group,display=f,prompt=j,slot=slots[0],annotated=y^f,
                                    same=equal,pool=pools,duplicates=dups,**scores))
            swaps.extend(movement(g['answers'],group,f))
    assert token[0].hexdigest()==token[1].hexdigest()==TEMPLATE[s['split']]
    result=dict(name=key,groups=len(tasks),columns=list(app.COLS),links=list(app.LINKS),
                examples=sorted(records,key=lambda r:r['group']),movement=sorted(swaps,key=lambda r:r['group']))
    app.validate(result,dev)
    summary=app.summary(result)
    if dev:
        assert stats['official']=={'A':8,'W':8}
        assert stats['triple']['comparisons']==stats['combined']['comparisons']==48
        stats.update({k:summary[k] for k in ('drift','misses','duplicates','flags')})
        sanity=dual.decision(stats) if amended else True
        return result,dict(name=key,sanity=sanity,**stats)
    return result,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=app.SMOKE+app.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    for key in a.keys:
        out,summary=generate(a.work,key)
        if key in app.SMOKE:
            print(json.dumps(summary,indent=2,allow_nan=False))
            continue
        path=a.work/'graded'/app.DATA.name/(key+'.json.gz')
        store_grade(out,path)
        assert out==app.read(path)
        if a.require_identical:assert out==app.read(app.DATA/path.name)
        print(key,summary['traces'],summary['drift'])


if __name__=='__main__':main()
