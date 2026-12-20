"""The registered 35 simultaneous contrasts at session level, resampling 119 intact units."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import numpy as np
from . import session_inputs as src,session_policy as p
from . import arrival_stats as primary,arrival_intervals as ci
from .orientation import near

METRICS=primary.METRICS
SEED=261289


def view(g,prior,rows):
    assert len(g['questions'])==len(prior)==len(rows)==4
    large,small,words=(tuple(t[k] for t in g['questions']) for k in ('large','small','selector_text'))
    split=tuple(src.src.chosen(r['scores'],2) for r in rows)
    text=[r['reader_text'] for r in rows]
    table=[]
    for r,o in zip(rows,prior,strict=True):
        table.append([r['calls'][k] for k in p.NEW]+[o['calls'][k][0] for k in p.OLD])
    boxes=np.array([[primary.boxes([t]) for t in row] for row in table])
    length=np.array([[t[2] for t in row] for row in table])
    levels={};net=[];charges={};values=[]
    for menu in p.MENUS:
        weights,s=p.matrix(menu,large,split,small)
        charges[menu]=p.cost(weights,s,words,text,length)
        levels[menu]=u={k:np.einsum('ij,ijg->g',v,boxes[:,:,:,0]) for k,v in weights.items()}
        net.extend(p.differences(weights).values())
        values.extend(p.differences(u).values())
        if menu==p.MENUS[0]:
            common=weights['Wc']-weights['W0']
            both=u['Wc']-u['W0']
        else:
            near(common,weights['Wc']-weights['W0'])
            near(both,u['Wc']-u['W0'])
        for name in ('H','M'):
            u['fallback_'+name]=u['A'+name]-u['G']
            u['correction_'+name]=u['A'+name]-u['reuse'+name]
            u['replay_'+name]=u['A'+name]-u['oldA'+name]
            u[name+'0-W0']=u[name+'0']-u['W0']
        u['W0-B0']=u['W0']-u['B0']
        near(u['AH']-u['AM'],u['fallback_H']-u['fallback_M'])
    out=p.bounds(np.array(net+[common]),boxes)
    near(np.stack(values+[both]),out[:,:,0])
    return out,levels,charges


def bridge(values,*pairs):
    ans=dict(est=sum(sign*values[k]['est'] for sign,k in pairs))
    if all('sim_lo' in values[k] for sign,k in pairs):
        for side in ('lo','hi'):
            opposite='hi' if side=='lo' else 'lo'
            ans['sim_'+side]=sum(sign*values[k]['sim_'+(side if sign==1 else opposite)] for sign,k in pairs)
        assert ans['sim_lo']<=ans['est']+1.e-12 and ans['est']<=ans['sim_hi']+1.e-12
    return ans


def decisions(family,menu,levels):
    raw=family['scores']
    panel={k:raw[menu+'.'+k] for k in p.TERMS}
    panel['Wc-W0']=raw['Wc-W0']
    def pos(s):return s.get('sim_lo',0)>0
    def neg(s):return s.get('sim_hi',0)<0
    def sign(s):return 1 if pos(s) else -1 if neg(s) else 0
    a=pos(panel['Hc-Mc'])
    result={f'reversal_{b}':a and pos(panel['Hc-'+b]) and neg(panel['Mc-'+b]) for b in ('Wc','Sc')}
    result['reversal_best']=a and all(pos(panel['Hc-'+b]) for b in ('Wc','Sc')) and any(
        neg(panel['Mc-'+b]) for b in ('Wc','Sc'))
    for t in ('H','M'):
        c=t+'c-Wc'
        f=t+'0-B0'
        d=t+'c-'+t+'0'
        change='delta_'+t
        gap=bridge(panel,(1,c),(-1,d),(1,'Wc-W0'))
        gain=bridge(panel,(1,d),(-1,'Wc-W0'),(-1,change))
        near(gap['est'],levels[t+'0-W0'])
        near(gain['est'],levels['W0-B0'])
        delta=sign(panel[change])
        moved=bool(delta and sign(panel[c])==delta and sign(panel[f])==-delta)
        fixed=bool(delta and sign(gap)==delta and sign(gain)==-delta and sign(panel[f])==-delta)
        result[t]=dict(fresh_gap=gap,widening=gain,policy_cross=moved,also_fresh=bool(moved and fixed))
    return result


def report(displays,prior,rows,meta):
    assert len(displays)==len(rows)==len(prior)==238
    items=[view(*x) for x in zip(displays,prior,rows,strict=True)]
    cube=np.stack([x[0] for x in items]).reshape(119,2,35,4,5)
    rng=np.random.default_rng(SEED)
    draws=np.stack([np.bincount(x,minlength=119) for x in rng.integers(119,size=(10000,119))])
    panels={}
    for j,name in enumerate(METRICS):
        data=cube[:,:,:,j]
        family=ci.analyze(data.mean(1),np.ones(119),draws,list(p.NAMES),SEED)
        ci.display_check(family,data[:,:,:,0])
        menu_tables={}
        for m in p.MENUS:
            levels={key:float(np.mean([x[1][m][key][j] for x in items])) for key in items[0][1][m]}
            for k,v in p.differences(levels).items():near(v,family['scores'][m+'.'+k]['est'])
            near(levels['Wc']-levels['W0'],family['scores']['Wc-W0']['est'])
            menu_tables[m]=dict(levels=levels,decisions=decisions(family,m,levels))
        panels[name]=dict(inference=family,menus=menu_tables)
    fees={}
    for menu in p.MENUS:
        fees[menu]={}
        for arm,d in items[0][2][menu].items():
            means={k:float(np.mean([x[2][menu][arm][k] for x in items])) for k in d}
            fees[menu][arm]=means
            if arm in ('AH','AM'):
                near(means['visual'],768-192*means['agree'])
                near(means['saving'],192*means['agree'])
    return dict(primary=METRICS[0],units=119,displays=238,inputs=952,charges=fees,metadata=meta,panels=panels)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=src.DATA)
    a=parser.parse_args()
    print(json.dumps(report(*src.read(a.data)),allow_nan=False))

