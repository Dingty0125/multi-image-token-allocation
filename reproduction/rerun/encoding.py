"""Verify the image-encoding comparison from local token records. Development refuses failed gates."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse,json,math,os
from . import geometric as geo
from .geometric_check import compare
from .score import amount,score,plan,checked,read,item,digest,inventory,store_grade,request,request_choice
from .strength import verify_token
from geometric_design import masks,positions,CAP
from fraction_design import planner

SMOKE=('ezsm3','ezsm7')
KEYS=('eztrain3','eztrain7')


def metric(x,target):
    a=score('cord',x,target)
    return amount(x),int(a['correct']),int(a['strict'])


def validate_level(q,cfg,s,full_len):
    k=cfg['k']
    depth,unit={'3b':(36,36864),'7b':(28,57344)}[s['model']]
    assert q['kv']==3*(18+k)*unit
    y=q['outputs']
    for v in y:verify_token(v,s['eos'])
    n=max(v['generated'] for v in y)
    a=cfg['schedule']
    assert len(y)==len(a['outputs']) and a['anchors']==[0,3,6]
    active=[[a['sizes'][i],k-a['sizes'][i]] for i,_,_ in a['outputs']]
    check=dict(cut=k+18,seq=full_len-768+k,layers=depth,verified=depth*2,steps=n,
               hooks=depth*n if s['smoke'] else 0,active=active)
    assert q['check']==check
    z=q['anchors']
    if not s['smoke']:
        assert not z
        return
    assert len(z['cos'])==len(z['top'])==3 and all(.99<t<1.01 for t in z['cos'])
    assert z['reverse']['answers']==y[::-1] and z['reverse']['check']==dict(check,active=active[::-1])
    geo.direct(z['direct'],3,check['seq'],s['eos'])


def test_question(s,rec,old,q,j,loc,pair,stats):
    y=j//2^(j%2)
    text=request('cord',pair,*divmod(j,2))
    assert q['key']==j and q['prompt_sha']==sha256(text.encode()).hexdigest()==rec['prompt_sha']
    assert q['user_sha']==sha256(str(rec['user']).encode('ascii')).hexdigest()
    assert rec['pack']==q['pack'] and q['pack'].get('ids',False)==s['smoke']
    length=q['pack']['full_len']
    assert length>786
    for k in ('pos_sha','text_sha'):geo.check_sha(q['pack'][k])
    for g in old:
        r=g['answers'][j]
        for name in ('pack','user_sha','key','prompt_sha'):assert r[name]==q[name]
    for v in ('joint','separate'):
        geo.direct(q['full'][v],1,length,s['eos'])
        geo.direct(q['one'][v],2,length-384,s['eos'])
    modes=('joint','separate') if s['smoke'] else ('joint',)
    assert sorted(q['variants'])==list(modes)
    grade=lambda p:metric(p,pair[y])
    if s['smoke']:
        c=q['calibration']
        a=c['stock']
        assert a['top1'] and a['exact_vision'] and a['same']
        assert a['official_x']==a['manual_x'] and .999<a['visual_cos']<1.01 and .99<a['cos']<1.01
        for val in ('ids','official_x','manual_x'):geo.check_sha(a[val])
        assert sorted(a['eos'])==s['eos'] and 1<=len(a['steps'])==len(a['generated'])<=CAP
        full=q['full']['joint']['answers'][0]
        assert a['generated']==a['manual']==full['tokens']
        assert a['pred'].items()<=full.items()
        orig=dict(a['pred'],tokens=a['generated'])
        compare(stats,'stock_joint',full,orig,a['top1'],a['cos'],loc,grade)
        compare(stats,'stock_separate',q['full']['separate']['answers'][0],orig,c['solo_top'],c['solo_cos'],loc,grade)
    else:assert not q['calibration']
    for typ in modes:
        assert set(q['variants'][typ])==set(s['modes'])
        for rank in s['modes']:
            levels=q['variants'][typ][rank]
            for v,prev,rule in zip(levels,old,s['settings']['levels'],strict=True):
                validate_level(v,rule,s,length)
                if s['smoke']:
                    if typ=='separate' and rank=='saliency':
                        assert v['kv']==prev['kv'] and v['check']==prev['answers'][j]['check']
                        for now,was in zip(v['outputs'],prev['answers'][j]['outputs'],strict=True):
                            assert was.items()<=now.items()
                            stats['saliency_repeats']+=1
                    d=v['anchors']
                    for ix,b,t,sim in zip([0,3,6],d['direct']['answers'],d['top'],d['cos'],strict=True):
                        compare(stats,rank+'_'+typ,v['outputs'][ix],b,t,sim,loc+[rule['k'],ix],grade)


def flat(levels):
    return [levels[i]['outputs'][j] for i,j in positions().values()]


def compare_row(base,trial,target):
    def changes(a,b):
        x=metric(a['pred'],target)
        y=metric(b['pred'],target)
        u={'text':a['pred']!=b['pred'],'value':x[0]!=y[0],
           'grade':x[1]!=y[1],'exact':x[2]!=y[2],
           'length':a['generated']!=b['generated']}
        if 'tokens' in a:
            u['first_token']=a['tokens'][0]!=b['tokens'][0]
            u['sequence']=a['tokens']!=b['tokens']
        return u
    drift=[changes(a,b) for a,b in zip(base,trial,strict=True)]
    return {field:[int(c.get(field)) if field in c else None for c in drift]
            for field in ('text','value','grade','exact','length','first_token','sequence')}


def grade_pair(q,pair,j,prev,geo_row):
    y=(j//2)^(j%2)
    a,b='separate','joint'
    extra={k:q['full'][k]['answers']+q['one'][k]['answers'] for k in [a,b]}
    results={}
    for mode,levels in q['variants'][b].items():
        test=flat(levels)+extra[b]
        if mode=='spatial':
            assert geo_row is not None and not geo_row['official']
            for k in ('key','pack','prompt_sha','user_sha'):assert geo_row[k]==q[k]
            base=geo.answers(geo_row)
            assert base[-3:]==extra[a]
        else:
            base=flat([x['answers'][j] for x in prev])+extra[a]
        assert len(base)==len(test)==24
        def marks(ans):
            fields=['score','exact','other','literal_other','invalid','cap','first']
            rows=[]
            for z in ans:
                u,v=[metric(z['pred'],pair[i]) for i in (y,1-y)]
                rows.append([u[1],u[2],v[1],v[2],int(u[0] is None),int(z['capped']),int(z['margin']==0)])
            return dict(zip(fields,map(list,zip(*rows)),strict=True))
        results[mode]={a:marks(base),b:marks(test),'changes':compare_row(base,test,pair[y])}
    return results

def generate(work,key):
    if key not in SMOKE+KEYS:raise KeyError(key)
    dev=key in SMOKE
    for task in plan([key]):checked(task,work)
    s=read(work/key/'spec.json')
    assert s['smoke']==dev and s['model']==key[-1]+'b'
    src='rk'+key[2:]
    det=src[:-1]+'3'
    assert s['source']==src and s['retriever']==det and s['dataset']=='cord'
    assert s['parents']=={k:digest(work/k/'spec.json') for k in (src,det)}
    assert s['backend']=='math' and s['settings']==masks('cord',False) and s['cap']==CAP==24
    assert s['eos'] and list(positions())==geo.result.COLUMNS[:21]
    prev=read(work/src/'spec.json')
    assert s['versions']==prev['versions'] and prev['sources'].items()<=s['sources'].items()
    all_pairs,counts,index=inventory(work,'cord',s['split'])
    pairs=all_pairs[:1] if dev else all_pairs
    assert s['index']==index==prev['index'] and s['stats']==counts==prev['stats']
    assert len(pairs)==s['blocks']==(1 if dev else 186) and s['questions']==8*len(pairs)
    ids={t:k for k,t in enumerate(sorted(v[0] for v in pairs))}
    assert len(ids)==len(pairs)
    checks=[r+'_'+t for r in s['modes'] for t in ('joint','separate')]
    stats={k:Counter() for k in checks+['stock_joint','stock_separate']}
    stats.update(exceptions=[],saliency_repeats=0,misses=0,order_drift=0)
    rows=[]
    features=[]
    if not dev and key.endswith('3'):geo.generate(work,'zxtrain3')
    for i,(uid,pair) in enumerate(pairs):
        u,v,w=[read(item(work,k,i)) for k in (key,src,det)]
        assert u['key']==v['key']==w['key']==uid and math.isfinite(u['seconds']) and u['seconds']>0
        assert u['uids']==v['uids']==w['uids']==[o['uid'] for o in pair]
        assert u['parents']=={k:digest(item(work,k,i)) for k in (src,det)}
        assert v['detector']==(None if det==src else u['parents'][det])
        assert u['value']==v['value'] and len(u['galleries'])==2
        if dev:
            before=read(item(work,'pcdev'+key[-1],0)) if item(work,'pcdev'+key[-1],0).exists() else None
            if before:
                for name in ('key','uids','value','weights'):assert v[name]==before[name]
        spatial=read(item(work,'zxtrain3',i)) if (not dev and key.endswith('3')) else None
        if spatial:assert spatial['key']==uid
        for f,g in enumerate(u['galleries']):
            seq=1-2*f
            got=g['meta']
            assert got['separate']==u['value'][::seq] and len(got['joint'])==2
            for h in got['joint']+[got['ids'],got['pixels']]:geo.check_sha(h)
            assert -1.01<got['site_min']<=1.01 and -.01<got['cos']<=1.01 and 0<=got['n_under']<=768
            if f and got['joint'][::-1]!=u['galleries'][0]['meta']['joint']:stats['order_drift']+=1
            features.append(dict(group=ids[uid],display=f,**{k:got[k] for k in ('cos','site_min','n_under')}))
            plans=planner(v['weights'][::seq])[::3]
            old=v['galleries'][f]['levels'][::3]
            assert [x['ids'] for x in plans]==g['masks']==[o['ids'] for o in old]
            assert [o['k'] for o in old]==[96,384] and len(g['answers'])==4
            assert w['orders'][f]['flip']==v['orders'][f]['flip']==f
            for j,q in enumerate(g['answers']):
                ref=v['orders'][f]['prompts'][j]
                test_question(s,ref,old,q,j,[f,j],pair,stats)
                if dev and not j:assert q['calibration']['stock']['ids']==got['ids']
                text=request('cord',pair,*divmod(j,2))
                slot=request_choice(text,w['orders'][f]['signals'])
                target=f^(j//2)^(j%2)
                stats['misses']+=int(slot!=target)
                if dev:continue
                anchor=spatial['views'][f]['answers'][j] if spatial else None
                outcomes=grade_pair(q,pair,j,old,anchor)
                rows.append(dict(group=ids[uid],display=f,prompt=j,slot=slot,annotated=target,results=outcomes))
    if dev:
        assert stats['saliency_repeats']==168 and stats['order_drift']==0
        assert all(stats[k]['comparisons']==48 for k in checks)
        assert all(stats[k]['comparisons']==8 for k in ('stock_joint','stock_separate'))
        assert not any(stats['stock_joint'][k] for k in ('text','value','grade','exact','length','first'))
        return dict(name=key,sanity=True,models=s['modes'],**stats)
    return dict(name=key,groups=len(pairs),columns=geo.result.COLUMNS,modes=s['modes'],
                examples=sorted(rows,key=lambda r:r['group']),order_drift=stats['order_drift'],
                features=sorted(features,key=lambda r:r['group']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=SMOKE+KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        result=generate(args.work,key)
        if key in SMOKE:
            print(json.dumps(result,indent=2,allow_nan=False))
            continue
        from analysis import encoding
        path=args.work/'graded'/'encoding'/(key+'.json.gz')
        store_grade(result,path)
        assert result==encoding.read(path)
        if args.require_identical:assert result==encoding.read(encoding.DATA/path.name)
        print(key,result['groups'],result['order_drift'])


if __name__=='__main__':main()

