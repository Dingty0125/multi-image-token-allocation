"""Compare the new individual reads to historical executions at matching masks."""
import math
from analysis import balanced_inputs as a
from .score import item,read,digest
from .reserved import scores
from .document_mix import position_hash,valid
from fraction_design import schedule,planner
from native_pairs_design import ANCHORS


def side_inputs(work,m,i,unit):
    names=(['kdeval'+m] if m!='s' else [])+(['paeval3','dmeval3'] if m=='3' else [])
    records={}
    for name in names:
        v=read(item(work,name,i))
        assert v['key']==unit['key'] and len(v['galleries'])==len(unit['galleries'])
        if name=='dmeval3':
            assert v['parents']=={k:digest(item(work,k,i)) for k in ('mppeval3','pweval3','paeval3')}
        else:
            assert v['parent']==digest(item(work,'pweval3' if name=='paeval3' else 'mppeval'+m,i))
        records[name]=v['galleries']
    return records


def historical(m,side,j,src,bank):
    """Yield the exact observed action for each comparable prior path."""
    extra={k:v[j] for k,v in side.items()}
    if m!='s':
        rate=extra['kdeval'+m]
        assert rate['visual']==src['metadata']['visual']
        levels=rate['levels']
        for level,expected in zip(levels,planner(src['metadata']['weights']),strict=True):
            assert all(level[k]==v for k,v in expected.items())
    for t,q in enumerate(src['questions']):
        results={}
        def add(name,arm,ids,v):
            assert ids==bank[arm] and name not in results
            results[name]=(arm,v)
        plan=src['plan']
        add('ordinary.b768','b768',plan['equal'],q['controls']['equal'])
        for name,i in zip((*a.ORIENT,'b384'),(2,0,3,4,1),strict=True):
            row=plan['rows'][i]
            add('ordinary.'+name,name,row,q['ordinary'][i])
            add('bank.'+name,name,row,q['main'][ANCHORS[i]])
        if m!='s':
            for level in levels[1:]:
                k=level['k']
                rule=schedule(768,k)
                ans=level['answers'][t]
                assert ans['key']==q['qid'] and ans['user_sha']==q['user_sha'] and q['pack']==ans['pack']
                for tag,row in [('b'+str(k),0)]+([('ratio0',1),('ratio1',2)] if k==384 else []):
                    idx=rule['anchors'][row]
                    assert rule['outputs'][idx][0]==row
                    add('rate.'+tag,tag,level['ids'][row],ans['outputs'][idx])
        if m=='3':
            live=extra['paeval3']['questions'][t]
            dm=extra['dmeval3']
            order=dm['questions'][t]
            for old in (live,order):
                assert q['qid']==old['qid'] and q['question_sha']==old['qsha'] and q['pack']==old['pack']
            assert order['short']==live['small'] and order['slot']==live['small']['rank'][0]
            assert live['large']==q['signals']['ll']
            for tag in ('B384','B576','B768','S576','L768'):
                row=live['answers'][tag]
                slot=None if tag[0]=='B' else live['small' if tag[0]=='S' else 'large']['rank'][0]
                assert slot==row['pick']
                arm=tag.lower() if slot is None else 'ratio'+str(slot)
                add('single.'+tag,arm,row['ids'],row)
            for tag,arm in [('192.Paid','b384'),('768.SS','b768')]:
                row=order['answers'][tag]
                ids=dm['masks'][order['slot']][tag]
                assert row['pos_sha']==position_hash(q['pack'],ids)
                add('mix.'+tag,arm,ids,row)
        assert set(results)==set(a.comparator(m))
        yield results


def delta(old,new,labels,eos):
    before,alt=scores(labels,old['pred'])
    now,other=scores(labels,new['pred'])
    assert math.isfinite(old['margin']) and old['margin']>=0
    d=dict(rows=1,text=int(new['pred']!=old['pred']),length=int(new['generated']!=old['generated']),
           cap=int(new['capped']!=old['capped']),first=int((old['margin']==0)!=(new['margin']==0)),
           margin=int(old['margin']!=new['margin']),score=int(before[0]!=now[0]),exact=int(before[1]!=now[1]),
           literal=int(alt[0]!=other[0]),literal_exact=int(alt[1]!=other[1]))
    assert tuple(d)==a.DRIFT
    for measure,x,y in zip(a.MEASURES,before+alt,now+other,strict=True):
        d[measure+'_up']=int(y>x)
        d[measure+'_down']=int(y<x)
    if 'tokens' in old:
        valid(old,eos)
        d.update(tokens=int(old['tokens']!=new['tokens']),first_token=int(old['tokens'][0]!=new['tokens'][0]))
    return d


def mark(row,labels,check):
    word=row['pred'].strip().lower()
    before,after=scores(labels,row['pred'])
    if check is not None:check(labels,row['pred'],before,after)
    result=[before[0],after[0],row['generated'],int(row['capped']),int(row['margin']==0),
            int(0 in row['gaps']),int(word=='none'),int(not word)]
    a.graded(result)
    for grade in (before,after):assert (grade[0]==1)==bool(grade[1])
    return result


def check_side(work,m):
    if m=='s':return
    spec=read(work/('kdeval'+m)/'spec.json')
    assert spec['levels']==[192,384,576,768]
    assert spec['settings']==[schedule(768,k) for k in spec['levels']]
    assert spec['source']=='mppeval'+m and spec['backend']=='math' and not spec['smoke']
