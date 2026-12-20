"""Count overlap of strict reversals on three masks and distinguish ordinary execution."""
import json
from . import orders, slot_effects


def summarize(obj, field='score'):
    if obj['reader']!='early' or obj['corpus']!='charts':
        raise ValueError('requires the early ChartQA probe')
    rows = obj['examples']
    changes = {1:{}, -1:{}}
    for k, (base, reflected, _) in slot_effects.SETS.items():
        turns = orders.transition(obj, base, reflected, field)
        events = {1:set(), -1:set()}
        for row in rows:
            key = (row['group'], row['iteration'])
            value = slot_effects.compute(obj,row,field)[k+'.switch']
            if value:
                events[value].add(key)
        assert (len(events[1]),len(events[-1]))==(turns[2][1],turns[1][2])
        for direction in changes:
            changes[direction][k] = events[direction]
    out={}
    for sign,name in ((1,'second_to_first'),(-1,'first_to_second')):
        sets=changes[sign]
        out[name]=dict(counts={k:len(v) for k,v in sets.items()},
                       union=len(set.union(*sets.values())),
                       intersection=len(set.intersection(*sets.values())))
    for mode, (x,y) in [('controlled',('O','B')),('ordinary',('plainD','plainE'))]:
        t=orders.transition(obj,x,y,field)
        before=sum(t[3])
        after=sum(r[3] for r in t)
        out[mode]=dict(before=before,after=after,added=after-t[3][3],lost=before-t[3][3])
    return out


def report():
    src=orders.read(orders.DATA/'obtest3.json.gz')
    return {field:summarize(src,field) for field in ('score','exact')}


if __name__=='__main__':
    print(json.dumps(report(),indent=2))
