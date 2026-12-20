"""Assemble the paired, anonymous fresh and cached tables under the same question order."""
from collections import Counter
from statistics import mean,median
from . import arrival_inputs as src,location_inputs as old,session_policy as p
from .orientation import near

DATA=src.DATA
read_file=old.read_file


def folder(root):
    return root/'arrival'/'cseval3.json.gz'


def validate(obj,prior,selector):
    assert set(obj)=={'key','version','order','selector','reader','actions','new','rows'}
    assert obj['key']=='cseval3' and obj['version']==1
    assert obj['selector']==src.digest(selector) and obj['reader']==src.digest(prior)
    assert obj['order']==prior['order']==selector['order']
    assert obj['actions']==list(p.NEW) and obj['new']==list(src.known.CALL)
    views=src.selectors(selector,'window')
    totals=Counter()
    arms={k:Counter() for k in p.NEW}
    margins={k:[] for k in ('large','small','split')}
    for j,(rows,base,g) in enumerate(zip(obj['rows'],prior['rows'],views,strict=True)):
        assert len(rows)==len(base)==len(g['questions'])==4
        for i,(r,o,q) in enumerate(zip(rows,base,g['questions'],strict=True)):
            assert set(r)=={'calls','scores','changes','reader_text'}
            assert r['reader_text']==o['reader_text']>18
            assert set(r['calls'])==set(p.NEW) and set(r['changes'])==set(p.IN_CACHE)
            chosen=src.chosen(r['scores'],2)
            if j%2:assert r['scores']==obj['rows'][j-1][i]['scores'][::-1]
            totals.update(inputs=1,changed_choice=int(q['small']!=chosen),
                          tied_choice=int(r['scores'][0]==r['scores'][1]))
            for tag in margins:
                a,b=r['scores'] if tag=='split' else q['scores'][tag]
                margins[tag].append(abs(a-b))
            for arm,v in r['calls'].items():
                src.known.graded(v)
                totals.update(src.known.diagnostic(v))
                arms[arm].update(src.known.diagnostic(v))
                if arm in p.IN_CACHE:
                    t,=o['calls'][arm]
                    a,b,c=r['changes'][arm]
                    assert all(type(x) is int and x in (0,1) for x in (a,b,c))
                    assert a<=b and c<=b and int(t[:2]!=v[:2])<=c
                    assert int(t[2:4]!=v[2:4])<=b
                    for counter in (totals,arms[arm]):
                        counter.update(matched=1,changed_first=a,changed_ids=b,changed_string=c,
                                       changed_grade=int(t[0]!=v[0]))
    assert totals['inputs']==952 and totals['calls']==12376 and totals['matched']==4760
    assert all(q['calls']==952 for q in arms.values())
    by_arm={k:dict(v) for k,v in arms.items()}
    for k,v in totals.items():
        if k not in ('inputs','changed_choice','tied_choice'):assert sum(q[k] for q in arms.values())==v
    summaries={k:dict(ties=row.count(0.),minimum=min(row),median=median(row),mean=mean(row),maximum=max(row))
               for k,row in margins.items()}
    assert summaries['split']['ties']==totals['tied_choice']
    common=sum(x==y==0 for x,y in zip(margins['small'],margins['split'],strict=True))
    return dict(**totals,by_arm=by_arm,margins=summaries,both_tied=common)


def read(root=DATA):
    prior,choice=old.prior(root,'3')
    obj=read_file(folder(root))
    return src.selectors(choice,'window'),prior['rows'],obj['rows'],validate(obj,prior,choice)

