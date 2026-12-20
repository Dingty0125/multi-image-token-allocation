"""Reconstruct the instrumented groups from local token traces and validate their exact clock boundaries."""
import argparse,os,json
from pathlib import Path
from hashlib import sha256
from collections import Counter
from analysis import audit_timing as app
from analysis import pair_identity as ids
from . import pair_identity
from .score import read,item,digest,store_grade,request,request_choice,plan,checked,inventory
from .encoding import metric,validate_level,verify_token,geo,compare
from fraction_design import schedule,planner
from audit_order import ORDER

SMOKE=app.SMOKE
KEYS=app.KEYS
MEASURE={96:{'joint':[7,10,13],'audit':[8,11,9,12]},384:{'joint':[0,3,6],'audit':[1,4,2,5]}}


def validate_call(v,s,k,seq,ix):
    a=v['answers']
    assert len(a)==len(ix)>0
    for ans in a:verify_token(ans,s['eos'])
    f=schedule(384,k)
    active=[]
    for i in ix:
        n=f['sizes'][f['outputs'][i][0]]
        active.append([n,k-n])
    depth=36 if s['model']=='3b' else 28
    steps=max(t['generated'] for t in a)
    assert v['check']==dict(active=active,seq=seq,cut=k+18,verified=2*depth,layers=depth,
                            steps=steps,hooks=steps*depth if s['smoke'] else 0)


def controls(s,v,old,k,length,cell,loc,target,stats):
    wide=v['control']
    native=v['native']
    if not s['smoke']:
        assert not native and not wide
        return
    f=schedule(384,k)
    validate_level(wide,dict(k=k,schedule=f),s,length)
    assert wide['check']==old['check']
    for a,z in zip(wide['outputs'],old['outputs'],strict=True):
        assert z.items()<=a.items()
        stats['repeated']+=1
    seq=length-768+k
    assert native['measured']==(k==384)
    assert f['anchors']==[0,3,6]
    assert len(native['top'])==len(native['cos'])==3
    assert all(.99<t<1.01 for t in native['cos'])
    assert all(type(t) is bool for t in native['top'])
    y=native['result']
    validate_call(y,s,k,seq,f['anchors'])
    if k==384:
        assert y=={t:cell['joint'][t] for t in ('answers','check')}
    geo.direct(native['direct'],3,seq,s['eos'])
    seen=[]
    for name,meta,outputs in [('path',native,y['answers']),
                              ('wide',wide['anchors'],[wide['outputs'][i] for i in f['anchors']])]:
        seen.append(meta['direct'])
        for j,(a,b,t,c) in enumerate(zip(outputs,meta['direct']['answers'],meta['top'],meta['cos'],strict=True)):
            compare(stats,name+str(k),a,b,t,c,loc+[j],lambda p:metric(p,target))
    assert seen[0]==seen[1]


def marks(answers,target,full):
    fields=app.NEW if full else app.OLD
    out={f:[] for f in fields}
    for a in answers:
        val,correct,strict=metric(a['pred'],target)
        assert 1<=a['generated']<=24
        row=[correct,strict,int(val is None),int(a['capped']),int(a['margin']==0),a['generated']]
        if full:row.append(int(min(a['gaps'])==0))
        for k,v in zip(fields,row,strict=True):out[k].append(v)
    return out


def compact(j,f,slot,prior,new,target):
    assert len(new)==len(prior)==14
    m=marks(new,target,True)
    prev=marks(prior,target,False)
    text=[];value=[]
    for a,b in zip(prior,new,strict=True):
        text.append(int(a['pred']!=b['pred']))
        value.append(int(metric(a['pred'],target)[0]!=metric(b['pred'],target)[0]))
    return dict(prompt=j,display=f,slot=slot,annotated=f^(j//2)^(j%2),old=prev,new=m,text=text,value=value)


def inspect(s,b,prev,det,pair,stats):
    assert len(b['views'])==2
    keys=('key','pack','prompt_sha','user_sha')
    rows=[]
    times=[]
    for f,g in enumerate(b['views']):
        plans=planner(prev['weights'][::1-2*f])[::3]
        prior=prev['galleries'][f]['levels'][::3]
        assert det['orders'][f]['flip']==prev['orders'][f]['flip']==f
        assert len(g['levels'])==len(plans)==len(prior)==2
        calls=Counter()
        for k,u,x,a in zip(app.WIDTHS,g['levels'],plans,prior,strict=True):
            assert k==u['k']==x['k']==a['k']
            assert u['ids']==x['ids']==a['ids']
            unit=36864 if s['model']=='3b' else 57344
            assert u['kv']==a['kv']==3*(18+k)*unit
            assert len(u['answers'])==len(a['answers'])==4
        for j in range(4):
            prev_q=prev['orders'][f]['prompts'][j]
            question=request('cord',pair,*divmod(j,2))
            slot=request_choice(question,det['orders'][f]['signals'])
            target=pair[(j//2)^(j%2)]
            orig=[];fresh=[]
            for k,u,a in zip(app.WIDTHS,g['levels'],prior,strict=True):
                q=u['answers'][j]
                old=a['answers'][j]
                assert all(q[t]==old[t] for t in keys)
                assert q['key']==j and q['prompt_sha']==prev_q['prompt_sha']==sha256(question.encode()).hexdigest()
                assert q['user_sha']==sha256(str(prev_q['user']).encode('ascii')).hexdigest()
                assert q['pack']==prev_q['pack'] and q['pack'].get('ids',False)==s['smoke']
                length=q['pack']['full_len']
                assert length>786
                for t in ('text_sha','pos_sha'):geo.check_sha(q['pack'][t])
                cell=q['calls']
                assert set(cell)==set(app.LANES)
                f0=schedule(384,k)['lookup']['fixed']
                by_arm={}
                for lane,labels in app.LANES.items():
                    w=cell[lane]
                    ix=[f0[0 if a=='B' else int(a[1])][a[0]] for a in labels]
                    assert ix==w['indices']==MEASURE[k][lane]
                    validate_call(w,s,k,length-768+k,ix)
                    assert type(w['ns']) is int and w['ns']>0
                    calls[lane]+=w['ns']
                    for arm,idx,y in zip(labels,ix,w['answers'],strict=True):
                        by_arm[arm]=[old['outputs'][idx],y]
                assert len(by_arm)==7
                controls(s,q,old,k,length,cell,[f,j,k],target,stats)
                for arm in app.ARMS:
                    x,y=by_arm[arm]
                    orig.append(x);fresh.append(y)
                net=sum(sign*metric(by_arm[arm+str(slot)][1]['pred'],target)[1]
                        for arm,sign in [('M',1),('C',-1)])
                assert q['marked']==dict(slot=slot,net=net)
            rows.append(compact(j,f,slot,orig,fresh,target))
        assert all(g['times'][k]==v for k,v in calls.items())
        times.append(g['times'])
    return dict(step=b['step'],group=b['group'],times=b['times'],views=times,
                net=b['net'],decisions=b['decisions'],examples=rows)


def generate(work,key):
    if key not in SMOKE+KEYS:raise KeyError(key)
    dev=key in SMOKE
    n=1 if dev else 186
    parents=['rk'+key[2:],'rk'+key[2:-1]+'3']
    for t in plan([key]):checked(t,work)
    s=read(work/key/'spec.json')
    prev=read(work/parents[0]/'spec.json')
    assert s['model']==key[-1]+'b' and s['dataset']=='cord' and s['smoke']==dev
    assert [s['source'],s['retriever']]==parents and s['backend']=='math'
    assert s['blocks']==n and s['questions']==8*n and s['eos'] and s['cap']==24
    assert s['lanes']==app.LANES and s['weights']==384 and s['order']==([0] if dev else list(ORDER))
    assert s['versions']==prev['versions'] and prev['sources'].items()<=s['sources'].items()
    assert sorted(ORDER)==list(range(186)) and len(ORDER)==186
    assert s['sources']['paired_sign.py']==digest(Path(__file__).resolve().parents[1]/'controls'/'paired_sign.py')
    assert s['sources']['audit_order.py']=='436c134758fb415ff60a0123ed0aff88b26f3bc1baf9134157b1790d870c7610'
    all_pairs,desc,index=inventory(work,'cord',s['split'])
    pairs=all_pairs[:n]
    assert len(pairs)==n and (dev or len(all_pairs)==186)
    assert desc==s['stats']==prev['stats'] and index==s['index']==prev['index']
    ranked=sorted(x[0] for x in pairs)
    pos={name:i for i,(name,_) in enumerate(pairs)}
    assert len(pos)==n
    if not dev:
        fresh=inventory(work,'cord','dev')[0][0][1]
        assert {a['uid'] for a in fresh}.isdisjoint(a['uid'] for _,v in pairs for a in v)
    stats={name+str(k):Counter() for k in app.WIDTHS for name in ('path','wide')}
    stats.update(repeated=0,exceptions=[])
    blocks=[]
    for step,group in enumerate(s['order'],1):
        uid=ranked[group]
        i=pos[uid]
        name,pair=pairs[i]
        b,z,det=[read(item(work,v,i)) for v in [key,*parents]]
        assert b['key']==z['key']==det['key']==name==uid
        assert b['uids']==z['uids']==det['uids']==[x['uid'] for x in pair]
        assert b['step']==step and b['group']==group and b['value']==z['value']
        assert b['parents']=={k:digest(item(work,k,i)) for k in parents}
        assert z['detector']==(None if parents[0]==parents[1] else b['parents'][parents[1]])
        blocks.append(inspect(s,b,z,det,pair,stats))
    ref=None
    cert=()
    if not dev:
        orig,seals=pair_identity.generate(work,parents[0])
        cert=(seals['cohort'],seals['order'])
        assert ids.certificate(orig,cert[0])==seals
        ref=orig,cert
    result=dict(name=key,origin=s['source'],family=s['columns'],threshold=s['boundary'],
                lanes=s['lanes'],widths=s['widths'],certificate=list(cert),blocks=blocks,development=stats if dev else {})
    return result,app.summarize(result,reference=ref)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=SMOKE+KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    a=p.parse_args()
    os.umask(0o077)
    for key in a.keys:
        result,summary=generate(a.work,key)
        if key in KEYS:
            path=a.work/'graded'/app.DATA.name/(key+'.json.gz')
            store_grade(result,path)
            assert result==app.read(path)
        print(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()
