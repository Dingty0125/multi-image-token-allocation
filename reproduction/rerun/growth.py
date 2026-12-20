"""Restore the extra-source expansion, active visual sites, paired controls and all transition grades."""
import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
from .score import amount,score,plan,checked,inventory,read,digest,item,store_grade,request,request_choice
from .strength import verify_token
from analysis import growth as result
from fraction_design import schedule
from growth_design import designs,masks,access_plan,N,CAP


def columns():
    main={}
    old={}
    for level,z in enumerate(designs()):
        k=z['k']
        for logical,j in z['lookup'].items():
            step,d,arm=logical.split('.')
            column=result.key(step,int(d),arm)
            assert main.setdefault(column,(level,j))==(level,j)
            if k in (96,384):
                x=schedule(384,k)['lookup']['fixed' if k==96 else 'native'][int(d)][arm]
                assert old.setdefault(column,(3*int(k==384),x))==(3*int(k==384),x)
    assert len(set(main.values()))==len(main)==28 and set(main)==set(result.CORE)
    assert len(set(old.values()))==len(old)==14 and set(old)==set(result.ANCHORS)
    return ([main[k] for k in result.CORE],[old[k] for k in result.ANCHORS])


def verify_batch(record,s,cfg,pack,nvis):
    k=cfg['k']
    depth={'3b':36,'7b':28}[s['model']]
    vals=record['outputs']
    assert len(vals)==len(nvis)
    steps=max(v['generated'] for v in vals)
    expect=dict(steps=steps,layers=depth,cut=k+18,seq=pack['full_len']-N*2+k,
                verified=2*depth,active=nvis,hooks=depth*steps if s['smoke'] else 0)
    assert expect==record['check']
    for v in vals:verify_token(v,s['eos'])
    proof=record['anchors']
    if not s['smoke']:assert not proof
    else:
        for name in ('reverse','mirror','single'):
            x=proof[name] if name=='single' else proof[name]['answers']
            assert len(x)==len(vals)==len(proof[name+'_max_abs'])
            assert all(0<=d<math.inf for d in proof[name+'_max_abs'])
            for v in x:verify_token(v,s['eos'])
            if name!='single':
                steps=max(v['generated'] for v in x)
                assert proof[name]['check']=={**expect,'steps':steps,'hooks':depth*steps,
                         'active':nvis[::-1] if name=='reverse' else nvis}


def verify(s,new,old,labels,signal,f):
    weights=old['weights'][::1-2*f]
    cfg=s['settings']
    levels=new['levels']
    acl=new['access']
    assert acl==access_plan(weights) and [z['name'] for z in acl]==result.SUPPLEMENT
    prev=old['galleries'][f]['levels']
    size={'3b':36864,'7b':57344}[s['model']]
    for row,defn in zip(levels,cfg,strict=True):
        k=row['k']
        assert k==defn['k'] and row['ids']==masks(weights,k)
        assert row['kv']==len(row['ids'])*(k+18)*size
        if k in (96,384):assert row['ids']==prev[3*int(k==384)]['ids']
        assert len(row['answers'])==4
        for j,ans in enumerate(row['answers']):
            x=old['orders'][f]['prompts'][j]
            assert x['user']==signal['prompts'][j]['user']
            prompt=request('cord',labels,*divmod(j,2))
            assert ans['key']==j and ans['prompt_sha']==sha256(prompt.encode()).hexdigest()
            assert ans['user_sha']==sha256(str(x['user']).encode('ascii')).hexdigest()
            assert ans['pack']==prev[0]['answers'][j]['pack']==x['pack']
            counts=[[defn['first'][u],k-defn['first'][u]] for u,_,_ in defn['actions']]
            verify_batch(ans,s,defn,ans['pack'],counts)
            if k==384:
                restricted=ans['restricted']
                live=[[sum(z//N==side for z in a['ids']) for side in (0,1)] for a in acl]
                assert live==[[336,12],[336,48]]*2+[[12,336],[48,336]]*2
                verify_batch(restricted,s,defn,ans['pack'],live)
                if s['smoke']:
                    z=ans['anchors']
                    assert len(z['top'])==len(z['cos'])==len(z['direct'])==3
                    assert all(math.isfinite(x) and abs(x)<1.01 for x in z['cos'])
            else:assert 'restricted' not in ans


def fields(labels,target,vals,hist):
    def one(v):
        x,y=[score('cord',v['pred'],labels[k]) for k in (target,1-target)]
        return [x['correct'],x['strict'],y['correct'],y['strict']]
    def series(v):
        return one(v)+[int(v['capped']),int(v['margin']==0),int(0 in v['gaps'][1:]),int(amount(v['pred']) is None)]
    result0=dict(zip(result.MARKS,map(list,zip(*map(series,vals))),strict=True))
    def drift(pair,tokens):
        out={k:[int(one(a)[i]!=one(b)[i]) for a,b in pair] for i,k in enumerate(result.MARKS[:4])}
        out['text']=[int(a['pred']!=b['pred']) for a,b in pair]
        out['length']=[int(a['generated']!=b['generated']) for a,b in pair]
        if tokens:out['tokens']=[int(a['tokens']!=b['tokens']) for a,b in pair]
        return out
    earlier=[(vals[result.POS[k]],h) for k,h in zip(result.ANCHORS,hist,strict=True)]
    repeat=[(vals[result.POS[k]],vals[result.POS['HH'+k[4:]]]) for k in result.SUPPLEMENT if k.startswith('open.')]
    refs=[r['totals'][0] for r in labels]
    result0.update(same_total=amount(refs[0])==amount(refs[1]),
                   literal_same=refs[0].strip().casefold()==refs[1].strip().casefold(),
                   drift=drift(earlier,False),open_drift=drift(repeat,True),
                   old_flag=[int(x['capped'] or x['margin']==0) for x in hist])
    return result0


def generate(root,key,smoke=False):
    if key not in (('growsm3','growsm7') if smoke else result.KEYS):raise KeyError(key)
    for task in plan([key]):checked(task,root)
    s=read(root/key/'spec.json')
    assert s['settings']==designs() and s['dataset']=='cord' and s['backend']=='math' and s['cap']==CAP==24
    assert s['smoke']==smoke and s['model']==key[-1]+'b' and s['eos']
    parent='rk'+key[4:]
    detector=parent[:-1]+'3'
    assert s['source']==parent and s['retriever']==detector
    assert s['parents']=={p:digest(root/p/'spec.json') for p in (parent,detector)}
    for p in (parent,detector):
        prior=read(root/p/'spec.json')
        assert prior['sources'].items()<=s['sources'].items() and s['versions']==prior['versions']
    tasks,stats,index=inventory(root,'cord',s['split'])
    assert stats==s['stats'] and index==s['index']
    if smoke:tasks=tasks[:1]
    ids={uid:j for j,uid in enumerate(sorted(k for k,pair in tasks))}
    assert len(ids)==s['blocks']==(1 if smoke else 186)
    assert s['questions']==8*len(ids)
    loc,earlier=columns()
    rows=[]
    for i,(uid,labels) in enumerate(tasks):
        new,old,det=[read(item(root,k,i)) for k in (key,parent,detector)]
        assert all(z['key']==uid and z['uids']==[x['uid'] for x in labels] for z in (new,old,det))
        assert new['parents']=={k:digest(item(root,k,i)) for k in (parent,detector)}
        assert old['detector']==(None if parent==detector else new['parents'][detector])
        assert old['value']==new['value'] and len(new['galleries'])==2
        for f,display in enumerate(new['galleries']):
            signal=det['orders'][f]
            assert signal['flip']==old['orders'][f]['flip']==f
            verify(s,display,old,labels,signal,f)
            levels=display['levels']
            prev=old['galleries'][f]['levels']
            for j in range(4):
                slot=request_choice(request('cord',labels,*divmod(j,2)),signal['signals'])
                vals=[levels[l]['answers'][j]['outputs'][z] for l,z in loc]
                vals.extend(levels[4]['answers'][j]['restricted']['outputs'])
                hist=[prev[l]['answers'][j]['outputs'][z] for l,z in earlier]
                target=(j//2)^(j%2)
                rows.append(dict(group=ids[uid],display=f,prompt=j,slot=slot,annotated=f^target,
                                 **fields(labels,target,vals,hist)))
    out=dict(name=key,groups=len(tasks),dataset='cord',partition=s['split'],
             columns=result.COLUMNS,anchors=result.ANCHORS,examples=sorted(rows,key=lambda r:r['group']))
    return out if smoke else result.validate(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=result.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        out=generate(args.work,key)
        dest=args.work/'graded'/'growth'/(key+'.json.gz')
        store_grade(out,dest)
        assert out==result.read(dest)
        if args.require_identical:assert out==result.read(result.DATA/dest.name)
        print(key,out['groups'])

if __name__=='__main__':main()
