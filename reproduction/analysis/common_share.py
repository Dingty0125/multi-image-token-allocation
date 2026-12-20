"""Conditional visual-share intervention with receiver-token feedback and 11 paired contrasts."""
from collections import Counter
from pathlib import Path
import argparse
import gzip
import json

import numpy as np
from .inference import signs
from .panels import intervals,resample

DATA=Path(__file__).resolve().parents[1]/'data'/'common'
SEED=261218
POLICIES=('ordinary','low','high')
ENDPOINTS=('L','H')
NAMES=tuple(p+'.'+e for p in POLICIES for e in ('L','H','change'))+('low-ordinary','high-ordinary')
COLUMNS=('score','exact','failed','cap','first_tie','any_tie')


def actions():
    native=[k+z for k in ENDPOINTS for z in ('B','M0','C0','O0','M1','C1','O1')]
    return native+[k+a+d+'_'+r for r in ENDPOINTS for k in ENDPOINTS for d in '01' for a in 'MC']+['IL','IH']


def conditions(row,p='ordinary'):
    suffix=dict(ordinary='',low='_L',high='_H')[p]
    return {k+a:k+a+str(row['slot'])+suffix for k in ENDPOINTS for a in 'MC'}


def validate(src):
    assert src['dataset']=='cord' and src['reader'] in ('3b','7b')
    assert src['columns']==list(COLUMNS)
    assert src['groups']==dict(dev=1,train=186,eval=36)[src['partition']]
    cases=src['examples']
    assert len(cases)==8*src['groups']
    keys=set(actions())
    for j,row in enumerate(cases):
        assert row['group']==j//8 and row['display']==j%8//4 and row['prompt']==j%4
        assert row['annotated']==(j%8//4)^(j%4//2)^(j%2)
        assert row['slot'] in (0,1)
        assert set(row['values'])==set(row['tokens'])==set(row['gate'])==keys
        for action in keys:
            y=row['values'][action]
            assert len(y)==len(COLUMNS) and set(y)<={0,1}
            assert y[4]<=y[5] and y[2]+y[0]<=1
            tok=row['tokens'][action]
            assert 1<=len(tok)<=24 and all(type(t)==int and 0<=t<32 for t in tok)
            if y[3]:assert len(tok)==24
            gate=row['gate'][action]
            assert len(gate)==len(tok)+1
            assert all(len(z)==4 and all(0<=v<=1.00002 for v in z) for z in gate)
            assert all(abs(abs(z[1]-z[0])-z[2])<=1e-6 or z[2]>=abs(z[1]-z[0]) for z in gate)
        for k in ENDPOINTS:
            for f in ('values','tokens'):
                assert row[f][k+'B']==row[f]['I'+k]
            left,right=(np.asarray(row['gate'][tag]) for tag in (k+'B','I'+k))
            assert left.shape==right.shape and np.allclose(left,right,rtol=0.,atol=5.e-6)
    if src['partition']=='train':
        assert sum(v['same_total'] for v in cases)==16
    return cases


def read(path):
    data=json.loads(gzip.decompress(path.read_bytes()))
    validate(data)
    return data


def coefficients(row):
    cells={}
    for p in POLICIES:
        m=conditions(row,p)
        for k in ENDPOINTS:
            cells[p+'.'+k]={m[k+'M']:1,m[k+'C']:-1}
        cells[p+'.change']={**cells[p+'.H'],**{k:-v for k,v in cells[p+'.L'].items()}}
    for p in ('low','high'):
        a,b=cells[p+'.change'],cells['ordinary.change']
        # Combine coefficients before assigning worst-case grades, using a single grade per action.
        cells[p+'-ordinary']={k:a.get(k,0)-b.get(k,0) for k in sorted(a.keys()|b.keys())}
    assert tuple(cells)==NAMES
    return cells


def row_scores(row,col=0,unknown=None):
    point=[]
    lower=[]
    upper=[]
    for terms in coefficients(row).values():
        est=lo=hi=0
        for name,c in terms.items():
            a=row['values'][name]
            value=a[col]
            est+=c*value
            if unknown is not None and any(a[j] for j in unknown):
                lo+=min(c,0)
                hi+=max(c,0)
            else:
                lo+=c*value
                hi+=c*value
        assert lo<=est<=hi
        point.append(est);lower.append(lo);upper.append(hi)
    return point,lower,upper


def joint(rows,col):
    assert len(rows)%8==0
    x=np.asarray([row_scores(v,col)[0] for v in rows],dtype=np.int32)
    n=len(x)//8
    groups=x.reshape(n,8,-1).mean(axis=1)
    point=groups.mean(axis=0)
    assert np.allclose(x.mean(axis=0),point,rtol=0,atol=1.e-12)
    if np.any(np.ptp(groups,axis=0)>0):
        dist=resample(groups,np.random.default_rng(SEED))
        result=intervals(point,dist,NAMES)
    else:
        result=dict(critical=None,draws=0,simultaneous=list(NAMES),
                    scores={k:dict(est=float(p),se=0.) for k,p in zip(NAMES,point,strict=True)})
    result['seed']=SEED
    result['paired']=signs(groups,NAMES,exact=True)
    outcome=result['scores']
    for j,key in enumerate(NAMES):
        outcome[key].update(net=int(x[:,j].sum()),positive_pairs=int(sum(groups[:,j]>0)),
                            negative_pairs=int(sum(groups[:,j]<0)))
    passed={};status={}
    for p in POLICIES:
        a,b,c=(outcome[p+'.'+key] for key in ('L','H','change'))
        passed[p]=bool(a.get('sim_hi',0)<0 and b.get('sim_lo',0)>0 and c.get('sim_lo',0)>0)
        defined=all('sim_lo' in v and 'sim_hi' in v for v in (a,b,c))
        status[p]='supported' if passed[p] else ('criterion not met' if defined else 'unresolved')
    result.update(reversal=passed,verdict=status,high_minus_low_policy=float(point[8]-point[5]))
    return result


def limits(rows,col):
    result={}
    for key,flags in [('truncated',(3,)),('or_first_tie',(3,4)),('or_any_tie',(3,5))]:
        summaries=np.array([row_scores(v,col,flags) for v in rows],dtype=np.int32)
        point,lo,hi=summaries.sum(0)
        assert np.all(lo<=point) and np.all(point<=hi)
        result[key]={k:[int(a),int(b)] for k,a,b in zip(NAMES,lo,hi,strict=True)}
    return dict(denominator=len(rows),bounds=result)


def first_change(a,b):
    for j,(x,y) in enumerate(zip(a,b)):
        if x!=y:return j
    return min(len(a),len(b)) if len(a)!=len(b) else None


def points(rows,col):
    ans={}
    for p in POLICIES:
        for k in ENDPOINTS:
            correct=Counter()
            for z in rows:
                ids=conditions(z,p)
                a,b=(z['values'][ids[k+t]][col] for t in 'MC')
                correct['M']+=a;correct['C']+=b
                correct[('neither','C_only','M_only','both')[2*a+b]]+=1
            assert correct['M']-correct['C']==correct['M_only']-correct['C_only']
            ans[p+'.'+k]={k:correct[k] for k in ('M','C','M_only','C_only','both','neither')}
    return dict(n=len(rows),cells=ans)

def divergence(rows):
    result={}
    for p in POLICIES:
        first=Counter();pairs={}
        for row in rows:
            ids=conditions(row,p)
            roles=list(ids)
            traces={k:row['tokens'][v] for k,v in ids.items()}
            baseline=traces[roles[0]]
            candidates=[first_change(baseline,traces[k]) for k in roles[1:]]
            positions=[j+1 for j in candidates if j is not None]
            first[min(positions) if positions else 0]+=1
            for i,x in enumerate(roles):
                for y in roles[i+1:]:
                    v=first_change(traces[x],traces[y])
                    pairs.setdefault(x+'-'+y,Counter())[0 if v is None else v+1]+=1
        assert sum(first.values())==len(rows) and len(pairs)==6
        result[p]=dict(four=dict(sorted(first.items())),pairs={k:dict(sorted(v.items())) for k,v in pairs.items()})
    return result


def diagnostics(rows):
    output={}
    for p in POLICIES:
        for k in ENDPOINTS:
            for a in 'MC':
                seq=k+a
                c=Counter()
                groups={t:[] for t in ('prefill','decision','matched','diverged')}
                differences=[]
                for z in rows:
                    q=conditions(z,p)[seq]
                    baseline=conditions(z)[seq]
                    y=z['values'][q]
                    clean=z['values'][baseline]
                    c['turn_right']+=int(y[0]>clean[0])
                    c['turn_wrong']+=int(y[0]<clean[0])
                    c['parse_failure']+=y[2];c['cap']+=y[3]
                    c['first_tie']+=y[4];c['any_tie']+=y[5]
                    tok=z['tokens'][q]
                    diff=first_change(tok,z['tokens'][baseline])
                    if diff is not None:differences.append(diff+1)
                    # Compare histories within the four M,C receivers of this policy.
                    # The same issued tokens through step t-1 imply a shared history at decision t.
                    roles=[z['tokens'][key] for key in conditions(z,p).values()]
                    traces=z['gate'][q]
                    groups['prefill'].append(traces[0])
                    groups['decision'].append(traces[1])
                    for j,g in enumerate(traces[2:],1):
                        same=all(len(ids)>j and ids[:j]==tok[:j] for ids in roles)
                        groups['matched' if same else 'diverged'].append(g)
                c['first_change']=sum(x==1 for x in differences)
                c['any_change']=len(differences)
                output[p+'.'+seq]=dict(counts=dict(c),vs_ordinary_first_difference=dict(sorted(Counter(differences).items())),
                    mass={key:dict(n=len(v),means=np.mean(v,axis=0).tolist() if v else None)
                          for key,v in groups.items()})
    return output


def all_counts(rows):
    y=[v for r in rows for v in r['values'].values()]
    ordinary={k:sum(z['values'][k][0] for z in rows) for k in ('LB','HB')}
    for k in ENDPOINTS:
        ordinary[k+'O']=sum(z['values'][k+'O'+str(z['slot'])][0] for z in rows)
    return dict(requests=len(rows),scored=len(y),route_hits=sum(r['slot']==r['annotated'] for r in rows),
                equal_amount=sum(r['same_total'] for r in rows),
                controls=ordinary,over_all_outputs={name:sum(v[i] for v in y) for i,name in enumerate(COLUMNS)})


def report(data):
    rows=validate(data)
    details={}
    for key,sequence in [('display',(0,1)),('prompt',range(4)),('same_total',(False,True))]:
        details[key]=[points([r for r in rows if r[key]==k],0) for k in sequence if any(r[key]==k for r in rows)]
    result=dict(counts=all_counts(rows),breakdown=details,diagnostics=diagnostics(rows),divergence=divergence(rows))
    for col,name in enumerate(('primary','literal')):
        result[name]=dict(joint=joint(rows,col),limits=limits(rows,col),answers=points(rows,col))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    for key in args.keys:
        data=read(DATA/(key+'.json.gz'))
        outcome=report(data)
        if args.full:
            print(json.dumps({key:outcome},allow_nan=False))
            continue
        print(key,outcome['counts'])
        for metric in ('primary','literal'):
            result=outcome[metric]['joint']
            print(metric,'reversal',result['verdict'])
            for name,stat in result['scores'].items():
                print(name,stat['net'],*[round(100*stat[k],2) if k in stat else None
                    for k in ('est','sim_lo','sim_hi')],result['paired'][name]['flip_holm'])

