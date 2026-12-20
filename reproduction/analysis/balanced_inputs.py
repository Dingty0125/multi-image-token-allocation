"""Check anonymized, per-emission responses for balanced expansion and all repeated inputs."""
from collections import Counter, defaultdict
from math import isfinite
from . import same_page_inputs as pages, balanced_program as dp

DATA=pages.DATA
MODELS=pages.MODELS
SIZES={1:18,2:30,3:37,4:21,5:18,6:24,7:11,8:6,9:9,10:2,11:5,12:1,14:1,17:1}
ORIENT=('ratio0','ratio1','one0','one1')
HIST=('b384','b768',*ORIENT)
ORDER=(0,2,3,4,5,6)
CALL=('score','literal','length','cap','first','tie','reserved','blank')
ID=('group','gallery','input','iteration','small','large')
MEASURES=('score','exact','literal','literal_exact')
DRIFT=('rows','text','length','cap','first','margin',*MEASURES)
DIRECTIONS=tuple(k+'_'+tag for k in MEASURES for tag in ('up','down'))


def filename(m):
    assert m in MODELS
    return 'bpeval'+m+'.json.gz'


def width(j):
    return 'b'+str(dp.BASE+2*j)


def labels(n):
    return ORIENT+tuple(map(width,dp.menu(n)))


def comparator(m):
    assert m in MODELS
    res=['ordinary.'+t for t in HIST]+['bank.'+t for t in HIST if t!='b768']
    if m!='s':
        res+=['rate.'+t for t in ('b384','b576','b768','ratio0','ratio1')]
    if m=='3':
        res+=['single.'+t for t in ('B384','B576','B768','S576','L768')]
        res+=['mix.192.Paid','mix.768.SS']
    return res


def old_call(t,j):
    return (t['score'][j],dict(t['literal']).get(j,t['score'][j]),t['cap'][j],t['tie'][j])


def graded(y):
    a,b,l,c,f,t,r,z=y
    assert len(y)==len(CALL) and all(type(x) is int and x in (0,1) for x in (c,f,t,r,z))
    assert type(l) is int and 1<=l<=32 and (not c or l==32)
    assert f<=t and z+r<=1
    assert all(isfinite(x) and (x==0 or .5<=x<=1) for x in (a,b))
    assert not (r or z) or a==0
    assert a==b or (r and a==0 and b>=.5)
    return a,b,c,f


def diagnostic(y):
    a,b,l,c,f,t,r,z=y
    return dict(calls=1,generated=l,cap=c,length32=int(l==32),first=f,tie=t,reserved=r,blank=z,
                first_cap=c*f,tie_cap=c*t)


def summary(z):
    """Rates on unique physical emissions and grades on reference-specific rows."""
    physical=Counter()
    by_arm=defaultdict(Counter)
    seen=set()
    marks=Counter()
    for entry in z['rows']:
        u=entry['input']
        for name,y in entry['calls'].items():
            if u not in seen:
                d=diagnostic(y)
                physical.update(d)
                by_arm[name].update(d)
            marks.update(rows=1,half=int(y[0]==.5),reserved_change=int(y[0]!=y[1]))
        seen.add(u)
    assert len(seen)==831 and physical['calls']==7671
    return dict(physical=dict(physical),references=dict(marks),by_action={k:dict(v) for k,v in by_arm.items()},
                drift=z['drift'])


def validate(z,m,base,cost):
    assert m in MODELS and z['model']==m and z['version']==1
    assert set(z)=={'version','model','order','columns','rows','drift'}
    assert z['order']==pages.link.digest(base) and z['columns']==list(CALL)
    groups=defaultdict(set)
    for row in base['rows']:groups[row['gallery']].add(row['input'])
    counts=Counter(map(len,groups.values()))
    assert counts==SIZES and len(groups)==184
    assert set(z['drift'])==set(comparator(m))
    for k,v in z['drift'].items():
        types=set(DRIFT+DIRECTIONS)|({'tokens','first_token'} if k.startswith(('mix.','single.')) else set())
        assert set(v)==types and v['rows']==834
        assert all(type(x) is int and 0<=x<=834 for x in v.values())
        assert max(v['score'],v['exact'],v['literal'],v['literal_exact'])<=v['text']
        assert v['first']<=v['margin']
        for name in MEASURES:assert v[name+'_up']+v[name+'_down']==v[name]
        if 'tokens' in v:assert max(v['text'],v['cap'],v['length'],v['first_token'])<=v['tokens']
    old=defaultdict(Counter)
    fingerprints={}
    for r,e,c in zip(base['rows'],z['rows'],cost,strict=True):
        assert set(e)==set(ID)|{'calls','extra_text','reader_text'}
        assert all(e[v]==r[v] for v in ID)
        assert type(e['reader_text']) is int and e['reader_text']>0 and e['extra_text']==c
        n=len(groups[r['gallery']])
        assert set(e['calls'])==set(labels(n))
        metadata=(e['reader_text'],c,{k:y[2:] for k,y in e['calls'].items()})
        assert fingerprints.setdefault(r['input'],metadata)==metadata
        for y in e['calls'].values():graded(y)
        for k,j in zip(HIST,ORDER,strict=True):
            old_values=old_call(r['readers'][m],j)
            new_values=graded(e['calls'][k])
            x,y,cap,first=old_values
            a,b,t,f=new_values
            for measure,first0,second0 in zip(MEASURES,(x,x==1,y,y==1),(a,a==1,b,b==1),strict=True):
                old['ordinary.'+k][measure+'_up']+=int(second0>first0)
                old['ordinary.'+k][measure+'_down']+=int(second0<first0)
            old['ordinary.'+k].update(score=int(x!=a),exact=int((x==1)!=(a==1)),
                                      literal=int(y!=b),literal_exact=int((y==1)!=(b==1)),
                                      cap=int(t!=cap),first=int(f!=first))
    for k,counts in old.items():
        assert all(z['drift'][k][j]==v for j,v in counts.items())
    check=summary(z)
    assert len(fingerprints)==831 and check['references']['rows']==sum(len(r['calls']) for r in z['rows'])
    assert all(check['by_action'][k]['calls']==831 for k in HIST+('b480','b576'))
    return z


def cohort(root):
    base=pages.read(root)
    previews=pages.link.read(root/'preview/pweval3.json.gz')['examples']
    costs=[]
    for r,t in zip(base['rows'],previews,strict=True):
        assert all(r[k]==t[k] for k in ('group','large','small'))
        assert type(t['extra_text']) is int and t['extra_text']>0 and t['extra_text']%2==0
        costs.append(t['extra_text'])
    return base,costs


def read(root=DATA):
    if not __debug__:raise RuntimeError('assertions required')
    base,costs=cohort(root)
    table={m:validate(pages.link.read(root/filename(m)),m,base,costs) for m in MODELS}
    return base,table,costs
