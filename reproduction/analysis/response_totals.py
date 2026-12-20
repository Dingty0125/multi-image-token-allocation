"""Which of two annotated receipt totals occurs in each measured pattern?"""
import json
from . import answer_classes as obs
from .recovery import rates,strength,layouts


def signed(row):
    assert len(row)==4 and all(i in (0,1,2,3) for i in row)
    if row[0]&1 or not row[3]&1:return None
    return (row[1]&1)-(row[2]&1)


def pattern(bits):
    assert len(bits)==16 and all(bits[j]==0 and bits[j+3]==1 for j in range(0,16,4))
    diff=[bits[q+1]-bits[q+2] for q in (0,4,8,12)]
    return 'forward' if diff==[-1,1]*2 else 'backward' if diff==[1,-1]*2 else 'other'


def restrictions(y):
    assert len(y)==16
    baseline=all(y[k]==2 for k in (0,4,8,12))
    all_votes=baseline and set(y)=={1,2}
    return baseline,all_votes


def gain(values):
    out={}
    for label in ('all','alternative','unmatched'):
        keep=[(j,v) for j,v in enumerate(values) if signed(v) is not None and
              (label=='all' or v[0]==(2 if label=='alternative' else 0))]
        n=len(keep)
        m=sum(v[1]&1 for j,v in keep)
        c=sum(v[2]&1 for j,v in keep)
        both=sum(v[1]&v[2]&1 for j,v in keep)
        out[label]=dict(n=n,pairs=len({j//8 for j,v in keep}),M_only=m-both,C_only=c-both,
                        both=both,neither=n-m-c+both,net=m-c)
    for k in ('n','M_only','C_only','both','neither','net'):
        assert out['all'][k]==out['alternative'][k]+out['unmatched'][k]
    return out


def summarize(group):
    data={}
    for name in ('double','forward','backward','other'):
        examples=[u for u in group if name=='double' or u[1]==name]
        data[name]=dict(n=len(examples),pairs=len({u[0]//8 for u in examples}),
                        same_amount=sum(int(u[2]) for u in examples),wrong_route=sum(int(u[3]) for u in examples))
    assert data['double']['n']==sum(data[t]['n'] for t in ('forward','backward','other'))
    return data


def study(m):
    grades=obs.open_file('totals',m)
    cls=obs.open_file('outputs',m)
    assert grades['order']==cls['order']==['f1','n1','n4']
    assert grades['reader']==cls['reader']==m and grades['arms']==cls['arms']=='BMCO'
    original=rates.read(rates.DATA/('rktrain'+m+'.json.gz'))
    repeat=strength.read(strength.DATA/('skytrain'+m+'.json.gz'))
    coord=layouts.aligned(original,repeat)
    parent=obs.report(m)
    recovered=obs.r.make(m)
    data=grades['membership']
    assert len(data)==1488
    views={'fixed':list(range(4))+list(range(8,12)),'native':list(range(4,12))}
    active={name:{kind:[] for kind in ('double_clear','baseline','all_answers','two','two_amounts',
                                          'two_string','two_string_amounts')} for name in views}
    for j,(a,b,y,(visible,tokens)) in enumerate(zip(original['examples'],repeat['examples'],
                                                 data,cls['labels'],strict=True)):
        assert len(y)==24 and all(type(q) is int and 0<=q<=3 for q in y)
        assert all(len({v for v,k in zip(y,visible) if k==x})==1 for x in set(visible))
        assert all(q in ((0,3) if a['same_total'] else (0,1,2)) for q in y)
        flags=[];exact=[]
        for run,(r,t) in enumerate([(a,'tie'),(b,'any_tie')]):
            names=[k+'.'+(u if u=='B' else u+'14.'+str(a['slot'])) for k in grades['order'] for u in 'BMCO']
            for key in names:
                c=coord[key][run]
                assert (y[len(flags)]&1)==r['score'][c]
                flags.append(r[t][c] or r['cap'][c])
                exact.append(int(r['exact'][c]))
        for name,ix in views.items():
            group=active[name]
            used=ix+[k+12 for k in ix]
            if any(flags[k] for k in used):continue
            num=[y[k] for k in used]
            z=[visible[k] for k in used]
            saved=obs.encode([tokens[k] for k in ix])
            for string in (False,True):
                bits=[exact[k] for k in used] if string else [v&1 for v in num]
                if any(bits[q] or not bits[q+3] for q in range(0,16,4)):continue
                event=(j,pattern(bits),a['same_total'],a['slot']!=a['annotated'])
                base,only=restrictions(num)
                if not string:
                    group['double_clear'].append(event)
                    if base:group['baseline'].append(event)
                    if only:group['all_answers'].append(event)
                if z[:8]!=z[8:] or obs.encode(z)!=bits or saved!=bits[8:]:continue
                key='two_string' if string else 'two'
                group[key].append(event)
                if only and num==[1 if v else 2 for v in bits]:
                    group[key+'_amounts'].append(event)
    out={'gains':{},'switches':{}}
    for tag,col in [('original',0),('repeat_any',12)]:
        g=out['gains'][tag]={}
        for k,i in [('fixed96',0),('native96',4),('wide384',8)]:
            x=g[k]=gain([y[col+i:col+i+4] for y in data])
            table=recovered['score']['native' if i==4 else 'fixed'][tag]['endpoints']
            ref=table['384' if i==8 else '96']['strata']['gain']
            v=x['all']
            assert (v['n'],v['net'],v['M_only'],v['C_only'])==(ref['n'],ref['net'],
                                    ref['pattern']['only_M'],ref['pattern']['only_C'])
    for view,collection in active.items():
        s=out['switches'][view]={k:summarize(w) for k,w in collection.items()}
        assert s['two']==parent['score.'+view]['replay']
        assert s['two_string']==parent['exact.'+view]['replay']
        ref=recovered['score'][view]['overlap']
        for t,h in [('double','both_gain'),('forward','g.forward'),('backward','g.backward')]:
            q=s['double_clear'][t]
            assert q['n']==ref[h+'.clear']['both'] and q['pairs']==ref[h+'.clear']['pairs']
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps({m:study(m) for m in '37'},indent=2))
