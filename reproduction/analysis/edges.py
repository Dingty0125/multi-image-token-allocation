"""Exact answer-curve ambiguity under an outcome-independent family of priority changes."""
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
import argparse
import json
import gzip
import math
from statistics import fmean

DATA=Path(__file__).resolve().parents[1]/'data'/'edges'
ARMS=('B','M','O','C')
PAIRS=tuple(product(range(3),repeat=2))
NAMES=tuple('0TR'[i]+'0TR'[j] for i,j in PAIRS)


def sign(x):
    return 1 if x>1.e-12 else -1 if x< -1.e-12 else 0


def validate(y):
    # anonymous generated trace, primary, literal, cap, minimum logit gap
    assert len(y)==5 and type(y[0])==int and y[0]>=0
    assert 0<=y[1]<=1 and y[2] in (0,1) and y[3] in (0,1)
    assert math.isfinite(y[4]) and y[4]>=0


def firm(z,arm,i):
    if not z['single']:return False
    values=[z[u][arm][i] for u in ('batch','single','again','reverse') if u in z]
    if arm in ('B','O'):values.append(z['plain'][arm][i])
    return all(w[:4]==values[0][:4] and not w[3] and w[4]>0 for w in values)


def group(z,metric,mode):
    assert metric in (1,2) and mode in ('batch','positive','stable')
    c=defaultdict(list)
    for idx,(i,j) in enumerate(PAIRS):
        reads=[(key,i if key in ('B','M') else j) for key in ARMS]
        row=[z['batch'][a][k] for a,k in reads]
        if mode!='batch' and any(x[3] or not x[4] for x in row):continue
        if mode=='stable' and not all(firm(z,a,k) for a,k in reads):continue
        b,m,o,t=row
        s=sign(m[metric]-t[metric])
        c[b[0],o[0]].append((idx,s,m[metric],t[metric],b[metric],o[metric]))
    return list(c.values())


def cost(g):
    return len(g)-max(Counter(x[1] for x in g).values())


def information(tables):
    # The fixed 9 in the denominator also applies to partial confirmations.
    before=after=left=right=mixed=0
    squared=0.
    for h in tables:
        e=cost(h)
        before+=e
        if e:mixed+=len(h)
        options=[]
        for axis in (0,1):
            classes=defaultdict(list)
            for v in h:
                classes[PAIRS[v[0]][axis]].append(v)
            options.append(sum(map(cost,classes.values())))
        left+=options[0]
        right+=options[1]
        after+=min(options)
        diffs=[v[2]-v[3] for v in h]
        center=fmean(diffs)
        squared+=sum((v-center)**2 for v in diffs)
    assert 0<=after<=min(left,right)<=max(left,right)<=before<=6
    return dict(after_one=after/9,errors_one=after,reveal_M=left/9,reveal_C=right/9,
                ambiguous_mass=mixed/9,squared_error=squared/9)


def stats(z,metric=1,mode='batch'):
    tables=group(z,metric,mode)
    kinds=['base','single','any','opposite','base_opposite','gain','four','real','single_T',
           'single_R','change_M','change_C','four_gain','base_gain','base_fair']
    flags={k:0 for k in kinds}
    errors=0
    certified=0
    for group0 in tables:
        certified+=len(group0)
        hist=Counter(v[1] for v in group0)
        errors+=len(group0)-max(hist.values())
        if 0 in {v[0] for v in group0} and len(group0)>1:
            flags['base_fair']=1
        if len({(u[2],u[3]) for u in group0 if u[2] in (0,1) and u[3] in (0,1)})==4:
            flags['four']=1
            if group0[0][5]>group0[0][4]:flags['four_gain']=1
        for (i,u,p,q,b,o),(j,v,r,s,bb,oo) in combinations(group0,2):
            assert i<j and b==bb and o==oo
            if sign(p-q-r+s):flags['real']=1
            if u==v:continue
            flags['any']=1
            if u*v<0:flags['opposite']=1
            if sign(o-b)>0:flags['gain']=1
            if i==0:
                flags['base']=1
                if u*v<0:flags['base_opposite']=1
                if sign(o-b)>0:flags['base_gain']=1
                if 0 in PAIRS[j]:
                    flags['single']=1
                    flags['single_'+('T' if 1 in PAIRS[j] else 'R')]=1
                    flags['change_M' if PAIRS[j][0] else 'change_C']=1
    assert 0<=errors<=6 and errors>=flags['any']
    assert flags['single']<=flags['base']<=flags['any']<=int(bool(z.get('trigger',z['single'])))
    assert flags['opposite']<=flags['any']
    if metric==2:assert flags['base']==flags['single']
    flags.update(missed=errors/9,misses=errors,verified=certified/9)
    flags.update(information(tables))
    if metric==2:assert int(flags['errors_one']>0)==flags['opposite']
    return flags


def summarize(rows,metric=1,mode='batch'):
    vals=[stats(row,metric,mode) for row in rows]
    groups=defaultdict(list)
    for v,row in zip(vals,rows,strict=True):
        groups[row['group']].append(v)
    summary={}
    for key in vals[0]:
        nums=[v[key] for v in vals]
        summary[key]=dict(total=sum(nums),groups=sum(any(w[key] for w in t) for t in groups.values()),
                          estimate=fmean(fmean(w[key] for w in t) for t in groups.values()))
    return dict(n=len(rows),groups=len(groups),stats=summary)


def check(d):
    assert d['dataset'] in ('photo','cord','mp')
    assert d['index']==list(ARMS)
    assert d['policies']==list(NAMES)
    rows=d['rows']
    src=d['dataset']
    if not d['smoke']:
        assert len(rows)==dict(photo=1088,cord=288,mp=834)[src]
        assert len(set(x['group'] for x in rows))==dict(photo=136,cord=36,mp=173)[src]
        assert sum(x['selected_example'] for x in rows)==8*int(src=='photo')
    for z in rows:
        seen={}
        assert z['chosen'] in (0,1) and (d['smoke'] or z['annotated'] in (0,1))
        assert set(z['batch'])==set(ARMS)
        assert bool(z['single'])==bool(z['plain'])
        if z['single']:
            assert set(z['single'])==set(ARMS) and set(z['plain'])=={'B','O'}
        assert bool(z['single'])==bool(z['again'])==bool(z['reverse'])
        assert len(z['gaps'])==4 and all(math.isfinite(x) and x>=0 for x in z['gaps'])
        for which in ('batch','single','plain','again','reverse'):
            for v in z[which].values():
                assert len(v)==3
                for y in v:
                    validate(y)
                    assert seen.setdefault(y[0],y[1:4])==y[1:4]
        test=any(z['batch'][a][i][0]==z['batch'][a][j][0] and
                 z['batch'][b][i][0]!=z['batch'][b][j][0]
                 for a,b in [('B','M'),('O','C')] for i,j in combinations(range(3),2))
        assert z['trigger']==(test or d['smoke'])
        assert bool(z['single'])==(z['trigger'] and not d['pending'])


def neighbors(rows,metric,confirmed=False):
    answered={}
    for a,b in (('B','M'),('O','C')):
        for k,name in [(1,'T'),(2,'R')]:
            c=Counter()
            for z in rows:
                c['all']+=1
                x=z['batch']
                t=2*int(a=='O')+k-1
                neutral=x[a][0][0]==x[a][k][0]
                grade=bool(sign(x[b][0][metric]-x[b][k][metric]))
                c['saliency_ties']+=int(z['gaps'][t]==0)
                c['equal_neutral']+=int(neutral)
                c['changed_grade']+=int(grade)
                c['visible_same_grade']+=int(not neutral and not grade)
                c['hidden_changed_grade']+=int(neutral and grade)
                c['visible_changed_grade']+=int(not neutral and grade)
                if confirmed and neutral and grade and all(firm(z,u,v) for u in (a,b) for v in (0,k)):
                    c['verified_hidden']+=1
                    c['verified_positive_priority']+=int(z['gaps'][t]>0)
            answered[b+name]=dict(c)
    return answered


def stability(rows,metric):
    reasons=Counter()
    for z in rows:
        if not z['single']:continue
        reasons['checked']+=1
        problem=set()
        for arm in ARMS:
            for i in range(3):
                for mode in ('batch','again','reverse','single','plain'):
                    if mode=='plain' and arm not in ('B','O'):continue
                    new=z[mode][arm][i]
                    org=z['batch'][arm][i]
                    if new[0]!=org[0]:problem.add('drift_'+mode)
                    if new[metric]!=org[metric]:problem.add('grade_drift_'+mode)
                    if new[3]:problem.add('cap')
                    if new[4]==0:problem.add('tie')
        for p in problem:reasons[p]+=1
        before=stats(z,metric,'batch')
        after=stats(z,metric,'stable')
        assert after['misses']<=before['misses'] and after['errors_one']<=before['errors_one']
        if before['base']:
            if after['base']:reasons['verified_base']+=1
            else:
                reasons['unconfirmed_base']+=1
                for p in problem:reasons['unconfirmed_'+p]+=1
        if not problem:
            reasons['all_arms_clean']+=1
            reasons['all_arms_base']+=before['base']
            reasons['all_arms_misses']+=before['misses']
            reasons['all_arms_one']+=before['errors_one']
    return dict(reasons)


def breakouts(rows,metric):
    out={}
    for mode in ('all','first','second','hit','miss','strict_priority'):
        collect={'all':lambda z:True,'first':lambda z:z['display']==0,'second':lambda z:z['display']==1,
                 'hit':lambda z:z['annotated']==z['chosen'],'miss':lambda z:z['annotated']!=z['chosen'],
                 'strict_priority':lambda z:min(z['gaps'])>0}[mode]
        subset=[z for z in rows if collect(z)]
        if not subset:continue
        sample={'n':len(subset)}
        for name in ('batch','stable'):
            u=Counter()
            g=set()
            for z in subset:
                t=stats(z,metric,name)
                u.update({k:t[k] for k in ('base','single','any','opposite','misses','errors_one')})
                if t['base']:g.add(z['group'])
            sample[name]=dict(u,affected_base_groups=len(g))
        out[mode]=sample
    return out


def report(data):
    check(data)
    rows=data['rows']
    subsets={'all':rows}
    if any(t['selected_example'] for t in rows):
        subsets['leave_out']=[t for t in rows if not t['selected_example']]
    results={}
    for subset,seq in subsets.items():
        results[subset]={'rechecked':sum(bool(y['single']) for y in seq),
                         'missed_source':sum(y['chosen']!=y['annotated'] for y in seq)}
        for m,label in [(1,'primary'),(2,'literal')]:
            modes=['batch','positive'] if data['pending'] else ['batch','positive','stable']
            results[subset][label]={mode:summarize(seq,m,mode) for mode in modes}
            results[subset][label]['neighbors']=neighbors(seq,m,not data['pending'])
            if not data['pending']:
                results[subset][label].update(stability=stability(seq,m),breakouts=breakouts(seq,m))
    return results


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    p.add_argument('--folder',type=Path,default=DATA)
    args=p.parse_args()
    for key in args.keys:
        outcome=report(load(args.folder/(key+'.json.gz')))
        print(key,json.dumps(outcome,allow_nan=False))
