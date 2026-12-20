"""Anonymous page-prefix measurements with the historical gallery order and session controls."""
from collections import Counter
from statistics import mean,median
from . import session_inputs as s,arrival_inputs as src,arrival_stats as primary,session_cost
from .orientation import near
DATA=src.DATA
PANELS=('window','double')
STEPS=session_cost.STEPS
ACTIONS=('first','second','wide')
ORDER='1af6463a1f19ae76b06fdc245ef9e89811a277828ec417623bdc63279633afad'


def folder(root):
    return root/'arrival'/'bkeval3.json.gz'


def sources(root):
    g,_,current,_=s.read(root)
    old,_=src.read('double',root)
    other={k:v['readers']['3'] for k,v in enumerate(z for a in old for z in a['questions'])}
    assert len(other)==831
    for a in old:
        for q in a['questions']:del q['readers']
    return dict(window=g,double=old),current,other


def payload(key):
    assert key in ('A','W')
    return dict(features=0,reader=(800 if key=='A' else 786)*36864,scorer=0,
                positions=48 if key=='A' else 24,logits=0)


def order(i):
    for rev in (0,1):
        for rep in (0,1):
            for slot in (0,1):
                yield rev,rep,('A','W')[(slot+rev+rep+i)%2]


def profile(table,dev=False):
    if not table:
        assert not dev
        return {'documents':0,'sessions':0}
    assert len(table)==(1 if dev else 21)
    doc=[]
    for i,rows in enumerate(table):
        by_key={'A':[],'W':[]}
        seen={}
        for row,(rev,rep,key) in zip(rows,order(i),strict=True):
            assert (row['rev'],row['rep'],row['key'])==(rev,rep,key)
            assert set(row)=={'rev','rep','key','ns','total','base','peak','live','end','reader','score','payload'}
            assert set(row['ns'])==set(STEPS) and all(type(x) is int and x>0 for x in row['ns'].values())
            assert row['total']==sum(row['ns'].values()) and row['peak']>=max(row['base'],row['live'],row['end'])>0
            assert row['payload']==payload(key)
            assert row['live']-row['base']>=sum(row['payload'].values())
            assert row['reader']>(32 if key=='A' else 18)
            assert row['score']>92 and row['score']%2==0 if key=='A' else row['score']==0
            sig=row['reader'],row['score']
            assert seen.setdefault(key,sig)==sig
            by_key[key].append([row['total']/1e6,(row['peak']-row['base'])/1e6,
                                (row['live']-row['base'])/1e6,row['reader']+row['score']+6])
        assert seen['A'][0]==seen['W'][0]+14
        doc.append({k:list(map(mean,zip(*v,strict=True))) for k,v in by_key.items()})
    def summary(x):
        return dict(mean=mean(x),median=median(x),low=min(x),high=max(x))
    fields={}
    for j,k in enumerate(('ms','peak_MB','live_MB','text')):
        x,y=([v[q][j] for v in doc] for q in ('A','W'))
        fields[k]={'A':summary(x),'W':summary(y),'A-W':summary([a-b for a,b in zip(x,y,strict=True)]),
                   'A_smaller':sum(a<b for a,b in zip(x,y,strict=True))}
    return dict(documents=len(doc),sessions=len(doc)*8,by_document=doc,metrics=fields)


def validate(obj,views,prior,original):
    assert obj['version']==1 and obj['key']=='bkeval3' and obj['order']==ORDER
    assert set(obj)=={'key','order','version','links','new','rows','profile'}
    assert set(obj['rows'])==set(PANELS)
    assert obj['new']==list(src.known.CALL)
    assert obj['links']==[src.digest(z) for z in (views,prior,list(original.values()))]
    result={}
    for panel in PANELS:
        window=panel=='window'
        design=primary.cohort(panel,views[panel])[1]
        totals=Counter()
        margins=[]
        for i,(g,rows) in enumerate(zip(views[panel],obj['rows'][panel],strict=True)):
            for j,(r,q) in enumerate(zip(rows,g['questions'],strict=True)):
                assert set(r)=={'calls','scores','full','text','wide_change'}
                route=src.chosen(r['scores'],2)
                full=src.chosen(r['full'],2)
                gap=abs(r['scores'][0]-r['scores'][1])
                margins.append(gap)
                totals.update(flip=int(route!=full),different=int(route!=q['large']),
                          tied=int(gap==0),full_tied=int(r['full'][0]==r['full'][1]),
                          long_tied=int(q['scores']['large'][0]==q['scores']['large'][1]),
                          accurate=sum(route==x for x in q['targets'])/len(q['targets']))
                assert set(r['calls'])==set(ACTIONS[:2 if window else 3])
                if window:
                    assert r['text']==prior[i][j]['reader_text']>18 and r['wide_change'] is None
                    if i%2:
                        y=obj['rows'][panel][i-1][j]
                        for k in ('scores','full'):assert r[k]==y[k][::-1]
                        for t in range(2):assert r['calls'][ACTIONS[t]]==y['calls'][ACTIONS[1-t]]
                else:
                    old=original[totals['inputs']]
                    assert r['text']==old['reader_text']>18
                    a,b,c=r['wide_change']
                    assert all(type(x) is int and x in (0,1) for x in (a,b,c))
                    assert a<=b and c<=b
                    for u,v in zip(old['calls']['b768'],r['calls']['wide'],strict=True):
                        assert int(u[:2]!=v[:2])<=c and int(u[2:4]!=v[2:4])<=b
                    totals.update(wide_first=a,wide_ids=b,wide_pred=c)
                for call in r['calls'].values():
                    assert len(call)==len(q['targets'])
                    primary.boxes(call)
                    totals.update(src.known.diagnostic(call[0]))
                    totals['credits']+=len(call)
                totals['inputs']+=1
        n=2 if window else 3
        assert totals['inputs']==design['inputs'] and totals['calls']==n*design['inputs']
        assert totals['credits']==n*design['references']
        result[panel]=dict(**totals,min_margin=min(margins),median_margin=median(margins),design=design)
    result['profile']=profile(obj['profile'])
    return result


def read(root=DATA):
    x=s.read_file(folder(root))
    views,prior,original=sources(root)
    return x,views,prior,validate(x,views,prior,original)
