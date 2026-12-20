"""Rebuild every mixed mask, trace comparison, score and predicted orientation on local data."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,os,json,math
from analysis import mixed as app
from .encoding import validate_level,geo,metric,compare
from .score import read,digest,item,inventory,request,request_choice,plan,checked,store_grade,amount
from fraction_design import schedule
from mixed_design import design
from functools import lru_cache


@lru_cache(None)
def spatial():
    grid=[divmod(i,16) for i in range(384)]
    d=[[sum((a-b)**2 for a,b in zip(u,v)) for v in grid] for u in grid]
    chosen=[183]
    remaining=set(range(384))-{183}
    nearest=d[183][:]
    while remaining:
        i=min(remaining,key=lambda j:(-nearest[j],j))
        chosen.append(i);remaining.remove(i)
        for j in remaining:nearest[j]=min(nearest[j],d[i][j])
    return chosen


def verify_masks(cfg,weights):
    assert cfg==design(weights)
    orders={'G':[spatial()]*2,'S':[sorted(range(384),key=lambda i,w=w:(-w[i],i)) for w in weights]}
    out=[]
    for v,k in zip(cfg,[96,384],strict=True):
        assert v['k']==k and v['schedule']==schedule(384,k)
        x=v['images']
        assert len(x)==(16 if k==96 else 14)
        assert all(t==sorted(set(t)) and len(t)==k and min(t)>=0 and max(t)<768 for t in x)
        for i,tag in enumerate(('SS','SG','GS','GG')):
            for j,n in enumerate((k//2,k*7//8,k//8)):
                mask=x[3*i+j]
                want=sorted(orders[tag[0]][0][:n])+sorted(384+a for a in orders[tag[1]][1][:k-n])
                assert mask==want
                for m,r in enumerate(app.RANKS):
                    for h in (0,1):
                        if tag[h]==r[h]:
                            f=lambda z:[a for a in z if a//384==h]
                            assert f(mask)==f(x[3*m+j])
        assert v['sole']==dict(S0=12,S1=13,G0=14 if k==96 else 12,G1=15 if k==96 else 13)
        for tag,i in v['sole'].items():
            side=int(tag[-1])
            assert x[i]==sorted(384*side+a for a in orders[tag[0]][side][:k])
    for i in range(2):
        out.append([len(set(orders['S'][i][:k])&set(spatial()[:k])) for k in app.SIZES])
    return out


def diagnostics(s,cur,orig,stats):
    q=cur['sanity']
    if not s['smoke']:
        assert not q and not orig['calibration']
        return
    assert q['full']==orig['full']['joint']
    geo.direct(q['full'],1,cur['pack']['full_len'],s['eos'])
    c=q['official']
    stock=c['stock']
    assert stock['same'] and stock['top1'] and stock['exact_vision']
    assert .999<stock['visual_cos']<1.01 and .99<stock['cos']<1.01
    assert stock['official_x']==stock['manual_x']==orig['calibration']['stock']['official_x']
    assert stock['ids']==orig['calibration']['stock']['ids']
    generated=q['full']['answers'][0]
    assert generated['tokens']==stock['generated']==stock['manual']
    assert stock['pred'].items()<=generated.items()
    assert c['solo_top']==orig['calibration']['solo_top']
    assert abs(c['solo_cos']-orig['calibration']['solo_cos'])<2.e-6
    assert len(stock['steps'])==len(generated['tokens'])
    stats['official']+=1


def extract(s,cur,prior,cfg,loc,target,stats,reference=None):
    amended=reference is not None
    assert amended==('development_control' in s)
    if amended:
        from . import mixed_dual_checks as dual
        assert s['model']=='7b' and s['smoke'] and cur['sanity']['official']['stock']['max_abs']==0
    dev=s['smoke'];length=cur['pack']['full_len']
    got={};ref={}
    for q,v in zip(cur['levels'],cfg,strict=True):
        k=v['k'];assert k==q['k']
        main=q['direct']
        geo.direct(main,len(v['images']),length-768+k,s['eos'])
        records=main['answers']
        if amended:dual.supplement(s,q,len(records),length-768+k,lambda a:metric(a,target),stats)
        assert set(q['results'])==set(app.RANKS)
        for i,tag in enumerate(app.RANKS):
            step=q['results'][tag]
            if amended:
                at=loc+[k,tag]
                dual.verify_bank(s,q,step,v,length,stats,at,slice(i*3,i*3+3),
                                 lambda a:metric(a,target),reference[tuple(at)])
            else:validate_level(step,v,s,length)
            for j,arm in enumerate(app.WIDE):
                got[f'{k}.{tag}.{arm}']=records[i*3+j]
            for t in (('n1','f1') if k==96 else ('n4',)):
                table=v['schedule']['lookup']['fixed' if t.startswith('f') else 'native']
                for arm in app.ARMS:
                    side=0 if arm=='B' else int(arm[1])
                    ix=table[side][arm[0]]
                    got[f'{t}.{tag}.{arm}']=step['outputs'][ix]
            if not dev:
                assert not step['combined']
                continue
            if amended:continue
            grade=lambda p:metric(p,target)
            for name,cmp,base in [('triple',step['anchors'],step['anchors']['direct']['answers']),
                                 ('combined',step['combined'],records[i*3:i*3+3])]:
                assert len(cmp['top'])==len(cmp['cos'])==len(base)==3
                for n,(idx,t,sim,a) in enumerate(zip([0,3,6],cmp['top'],cmp['cos'],base,strict=True)):
                    assert type(t) is bool and .99<sim<1.01
                    compare(stats,name,step['outputs'][idx],a,t,sim,loc+[k,tag,n],grade)
        for u,i in v['sole'].items():
            if k==96 or u[0]=='S':got[f'{k}.{u}']=records[i]
    assert len(got)==114 and got.keys()==set(app.COLS)
    for label in app.DIRECT:
        width,t=label.split('.',1)
        ref['direct.'+label]=(got[label],got[('n1.' if width=='96' else 'n4.')+t])
    for label,y in zip(app.SOLE[-2:],prior['one']['joint']['answers'],strict=True):
        ref['one.'+label]=(got[label],y)
    for mode,levels in prior['variants']['joint'].items():
        t='SS' if mode=='saliency' else 'GG'
        for r in ('f1','n1','n4'):
            h=int(r=='n4')
            m=cfg[h]['schedule']['lookup']['fixed' if r=='f1' else 'native']
            for a in app.ARMS:
                j=m[0 if a=='B' else int(a[1])][a[0]]
                label=f'{r}.{t}.{a}'
                ref['replay.'+label]=(got[label],levels[h]['outputs'][j])
    return got,ref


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
           a['capped']!=b['capped'],a!=b]
        return list(map(int,x))
    assert set(pairs)==set(columns)
    y=[values(outputs[t]) for t in app.COLS]
    c=[change(*pairs[t]) for t in columns]
    result=dict(zip(app.FIELDS,map(list,zip(*y)),strict=True))
    result['changes']=dict(zip(app.DIFF,map(list,zip(*c)),strict=True))
    return result


def generate(work,key):
    from .inputs import check_modules
    check_modules()
    if key not in app.KEYS+app.SMOKE:raise KeyError(key)
    for job in plan([key]):checked(job,work)
    s=read(work/key/'spec.json')
    dev=key in app.SMOKE
    src='ez'+key[2:]
    rank='rk'+key[2:]
    det=rank[:-1]+'3'
    parents=(src,rank,det)
    assert s['model']==key[-1]+'b' and s['dataset']=='cord' and s['smoke']==dev
    assert s['backend']=='math' and s['direct_backend']=='default_sdpa'
    assert tuple(s['widths'])==app.WIDTHS and tuple(s['orders'])==app.RANKS
    assert (s['source'],s['rank'],s['retriever'])==parents
    assert s['parents']=={k:digest(work/k/'spec.json') for k in parents}
    old=read(work/src/'spec.json')
    assert s['versions']==old['versions'] and s['eos']==old['eos'] and s['cap']==old['cap']==24
    assert old['sources'].items()<=s['sources'].items()
    added={'mixed_'+t+'.py' for t in ('design','run','pack')}
    if key=='mxsm7':
        from . import mixed_dual_checks as dual
        added.update(dual.EXTRA)
        assert s['development_control']==dual.CONTROL and dev
    else:
        assert 'development_control' not in s and 'diagnostic' not in s
    assert set(s['sources'])-set(old['sources'])==added
    tasks,desc,index=inventory(work,'cord',s['split'])
    if dev:tasks=tasks[:1]
    assert len(tasks)==s['blocks']==(1 if dev else 186) and s['questions']==8*len(tasks)
    assert s['stats']==desc==old['stats'] and s['index']==index==old['index']
    mapping={u:i for i,u in enumerate(sorted(k for k,_ in tasks))}
    assert len(mapping)==len(tasks)
    links=app.links(key)
    stats=dict(official=0,triple=Counter(),combined=Counter(),exceptions=[])
    rows=[];overlap=[]
    for i,(uid,pair) in enumerate(tasks):
        b,prev,sal,detector=[read(item(work,k,i)) for k in (key,*parents)]
        assert uid==b['key']==prev['key']==sal['key']==detector['key']
        assert math.isfinite(b['seconds']) and b['seconds']>0
        assert b['uids']==prev['uids']==sal['uids']==detector['uids']==[o['uid'] for o in pair]
        assert b['value']==prev['value']==sal['value']
        assert b['parents']=={k:digest(item(work,k,i)) for k in parents}
        assert prev['parents']=={k:b['parents'][k] for k in (rank,det)}
        assert sal['detector']==(None if rank==det else b['parents'][det])
        equal=len(set(amount(r['totals'][0]) for r in pair))==1
        assert len(b['galleries'])==2
        reference=dual.development(s,key,b,stats) if key=='mxsm7' else None
        group=mapping[uid]
        for f,(v,base,d) in enumerate(zip(b['galleries'],prev['galleries'],detector['orders'],strict=True)):
            assert d['flip']==f and v['meta']==base['meta']
            q=v['configs']
            ov=verify_masks(q,sal['weights'][::1-2*f])
            if f==0:
                overlap.extend(dict(group=group,source=m,intersection=w) for m,w in enumerate(ov))
            else:
                assert ov==[a['intersection'] for a in overlap[-2:]][::-1]
            assert [p['images'][:3] for p in q]==base['masks'] and len(v['answers'])==4
            for j,(cur,orig) in enumerate(zip(v['answers'],base['answers'],strict=True)):
                text=request('cord',pair,*divmod(j,2))
                signature=sha256(text.encode()).hexdigest()
                user=sal['orders'][f]['prompts'][j]
                assert cur['prompt_sha']==signature==user['prompt_sha']
                assert cur['key']==j and cur['user_sha']==sha256(str(user['user']).encode('ascii')).hexdigest()
                assert cur['pack']==user['pack'] and cur['pack'].get('ids',False)==dev
                assert all(cur[k]==orig[k] for k in ('key','prompt_sha','user_sha','pack'))
                loc=[f,j]
                diagnostics(s,cur,orig,stats)
                y=(j//2)^(j%2)
                slot=request_choice(text,d['signals'])
                a,c=extract(s,cur,orig,q,loc,pair[y],stats,reference)
                scores=score_record(a,c,links,(pair[y],pair[1-y]))
                rows.append(dict(group=group,display=f,prompt=j,slot=slot,annotated=y^f,same=equal,**scores))
    result=dict(name=key,groups=len(tasks),columns=list(app.COLS),links=links,
                examples=sorted(rows,key=lambda r:r['group']),overlap=sorted(overlap,key=lambda r:r['group']))
    app.validate(result,dev)
    if dev:
        assert stats['official']==8 and stats['triple']['comparisons']==stats['combined']['comparisons']==192
        for name in ('one','direct','replay'):
            cols=[j for j,k in enumerate(links) if k.startswith(name+'.')]
            stats[name+'_drift']=dict(rows=8*len(cols),**{k:sum(r['changes'][k][j] for r in rows for j in cols)
                                         for k in app.DIFF})
        stats['misses']=sum(r['slot']!=r['annotated'] for r in rows)
        original=dual.decision(stats) if key=='mxsm7' else True
        return result,dict(name=key,sanity=original,**stats)
    return result,app.summary(result)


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
