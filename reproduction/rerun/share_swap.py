"""Regrade the 3B prefill share transfers and their common-preprocessing comparisons."""
import argparse
from pathlib import Path
import numpy as np
from analysis import share_swap as a
from .score import checked, digest, inventory, item, parse, plan, quota, read, request, request_choice, score, store_grade


def movement(check,mode,slot,pack):
    assert check['depth']==check['calls']==36 and check['keys']==72
    assert check['seq']==pack['full_len']-768+288 and check['cut']==pack['start']+291
    residual,diagonal,future=check['residual']
    assert 0<=residual<5e-6 and 0<=diagonal<5e-5 and future==0
    raw=np.asarray(check['dose'],float)
    assert raw.shape==(9,2,6) and np.isfinite(raw).all() and abs(raw).max()<=1.000001
    assert not raw[::4,:,:4].any() and (raw[:,:,[0,4,5]]>=0).all()
    assert abs(raw[:,:,4:]-raw[::4].repeat(3,0)[:,:,4:]-raw[:,:,2:4]).max()<2e-6
    if mode=='relative':
        assert not raw[:,:,2].any()
    if mode=='total':
        assert not raw[:,:,3].any()
    out=raw[5 if slot==0 else 3].copy()
    if slot:
        out[:,1]=out[:,2]-out[:,1]
        out[:,3]*=-1
        out[:,5]=1-out[:,5]
    return out.tolist()


def entry(base,prior,trial,src,labels,group,f,j):
    p=base['prompts'][j]
    sentence=request(src,labels,*divmod(j,2))
    assert parse(sentence)==(src,p['name'],p['neg'])
    assert trial['user']==p['user']==prior['user'] and trial['pack']==prior['pack']
    for k in ('start','pos_sha','text_sha','end','full_len'):
        assert trial['pack'][k]==p['pack'][k]
    d=request_choice(sentence,base['signals'])
    target=(j//2)^(j%2)
    assert set(trial['answers'])==set(trial['checks'])==set(a.MODES)
    parts=[trial['answers'][k] for k in a.MODES]
    assert all(len(x)==9 and x[::4]==parts[0][::4] for x in parts)
    main=prior['answers']['text']
    assert len(main)==9 and prior['checks']['text']['keys']==72
    row=dict(group=group,display=f,iteration=j,annotated=target^f,slot=d)
    row.update(score=[],exact=[],cap=[],dose=[],first=[],changed=[])
    for mode,x in zip(a.MODES,parts,strict=True):
        check=trial['checks'][mode]
        assert max(v['generated'] for v in x)==check['steps']<=24
        row['dose'].append(movement(check,mode,d,trial['pack']))
        marks=[score(src,v['pred'],labels[target]) for v in x]
        row['score'].append([int(y['correct']) for y in marks])
        row['exact'].append([int(y['strict']) for y in marks])
        row['cap'].append([int(v['capped']) for v in x])
        chosen=x[5 if not d else 3]
        row['first'].append(int(chosen['first']!=x[4]['first']))
        row['changed'].append(int(chosen['pred']!=x[4]['pred']))
    for k,v in [('margin','margin_drift'),('pred','string_drift')]:
        row[v]=[int(main[t][k]!=parts[0][t][k]) for t in ([8,4,0] if d else [0,4,8])]
    return row


def generate(root,key):
    assert key in a.PANELS
    src='photo' if key=='theval3' else 'cord'
    parent='p'+key[1:]
    hint='r'+key[1:]
    direct='m'+key[1:]
    for task in plan([key,direct]):
        checked(task,root)
    pairs,_,index=inventory(root,src,'eval')
    assert read(root/parent/'spec.json')['index']==index
    spec=read(root/key/'spec.json')
    other=read(root/direct/'spec.json')
    for k in ('model','dataset','source','split','origin','hint','hint_sha','versions','blocks'):
        assert spec[k]==other[k]
    assert not spec['limit'] and not spec['offset'] and not spec['smoke']
    assert spec['dataset']==src and spec['hint']==hint and spec['source']==parent
    assert spec['policy']==dict(levels=[36,144,252],k=288,batch=9,limit=24,preview=48,
                                bias='prefill',arm=list(a.MODES))
    ids={u:i for i,u in enumerate(sorted(u for u,_ in pairs))}
    assert len(ids)==spec['blocks']==a.PANELS[key]
    seq=[]
    rows=[]
    for i,(uid,labels) in enumerate(pairs):
        seq.append(ids[uid])
        f0,f1,f2,f3=[item(root,t,i) for t in (parent,hint,direct,key)]
        base,relay,prior,trial=map(read,(f0,f1,f2,f3))
        assert uid==base['key']==relay['key']==trial['key']==prior['key']
        assert base['uids']==trial['uids']==relay['uids']==prior['uids']
        assert digest(f0)==relay['parent']==trial['parent']==prior['parent']
        assert digest(f1)==trial['relay']==prior['relay']
        assert base['value']==relay['visual']==trial['visual']==prior['visual']
        for f,(b,m,t) in enumerate(zip(base['orders'],prior['orders'],trial['orders'],strict=True)):
            assert f==b['flip']==m['flip']==t['flip'] and f<2
            expected=quota(base['weights'][::1-2*f])
            assert t['masks']==m['masks']==[expected[n] for n in (1,4,7) for _ in range(3)]
            assert len(b['prompts'])==4 and len(t['cases'])==len(m['cases'])==7
            for j in range(4):
                rows.append(entry(b,m['cases'][j],t['cases'][j],src,labels,ids[uid],f,j))
    rows.sort(key=lambda r:(r['group'],r['display'],r['iteration']))
    return a.validate(dict(name=key,groups=len(ids),run_order=seq,modes=list(a.MODES),examples=rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=a.PANELS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    data=generate(args.work,args.key)
    dest=args.work/'graded'/'share_swap'/(args.key+'.json.gz')
    store_grade(data,dest)
    assert a.read(dest)==data
    same=data==a.read(a.DATA/dest.name)
    print(args.key,len(data['examples']),'requests. Matches archived grades',same)
    if args.require_identical and not same:
        raise ValueError('Different grades, routing or diagnostic measurements')


if __name__=='__main__':
    main()
