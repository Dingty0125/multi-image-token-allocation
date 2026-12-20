"""Apply the portable gain audit to each previously measured panel without pooling executions."""
from . import grids,rates,receipt_rates
import argparse
import json
from recovery_audit import audit,close

REFERENCE=('mheval3','mheval7','mceval3','mceval7','mppeval3','mppeval7','mppevals')
RATES=('kheval3','kheval7','kceval3','kceval7','kdeval3','kdeval7')
EXPANDED=('rktrain3','rktrain7')


def yield_rows(src,field,mode):
    """Every alternative in a row is from the same recorded input."""
    ref=src['name'] in REFERENCE
    assert mode in (('reference',) if ref else ('fixed','native','overlap'))
    for i,row in enumerate(src['examples']):
        group=str(row['group']);uid=str(i)
        if ref:
            k=384 if src['name'].startswith('mpp') else 288
            grid=grids.table(row[field],row['slot'])
            yield (group,uid,k,*(grid[t] for t in 'BMCO'))
            continue
        native=src['dataset']=='mp'
        delta=192 if native else 96
        levels=[('n2' if native else 'n3')] if mode=='overlap' else [
                'f1' if mode=='fixed' else 'n1','n4']
        for index in levels:
            sub=row[field][7*rates.RATES.index(index):][:7]
            yield (group,uid,int(index[1])*delta,sub[0],*(sub[r+row['slot']] for r in (1,3,5)))


def compare(name,field,mode):
    if name in REFERENCE:
        src=grids.load(grids.DATA/(name+'.json.gz'))
        original=grids.estimates(src,field)
    elif name in RATES:
        src=rates.read(rates.DATA/(name+'.json.gz'))
        original=rates.report(src,field)
    else:
        assert name in EXPANDED
        src=receipt_rates.read(receipt_rates.DATA/(name+'.json.gz'))
        original=receipt_rates.points(src,field)
    z=audit(yield_rows(src,field,mode))
    assert z['groups']==src['groups'] and z['requests']==len(src['examples'])
    for n,panel in z['levels'].items():
        if name in REFERENCE:
            for arm,v in panel['grades'].items():close(v,original[arm])
            for i,k in enumerate(('neither','C_only','M_only','both')):
                close(panel['strata']['gain'][k],original['type.0'+format(i,'02b')+'1'])
        else:
            position=int(n)//(192 if src['dataset']=='mp' else 96)
            level=('f' if mode=='fixed' and position<4 else 'n')+str(position)
            for arm,v in panel['grades'].items():
                close(v,original[level+'.'+arm] if name in RATES else original[level][arm])
        for name0,path in panel['thresholds'].items():
            knots=path.pop('upper_endpoint_value_sign')
            assert knots[-1][0]==1 and len(knots)>0
            path['intervals']=len(knots)
    return z


def report(field):
    assert field in ('score','exact')
    reference={k:compare(k,field,'reference') for k in REFERENCE}
    multi={k:{s:compare(k,field,s) for s in ('fixed','native')} for k in RATES+EXPANDED}
    drift={}
    for key in RATES:
        alt=compare(key,field,'overlap')
        match={'h':'mheval','c':'mceval','d':'mppeval'}[key[1]]+key[-1]
        orig=reference[match]
        assert all(orig[t]==alt[t] for t in ('widths','requests','groups'))
        w=str(orig['widths'][0])
        old=orig['levels'][w]
        new=alt['levels'][w]
        d={k:new[k]-old[k] for k in ('overall','on_gains')}
        d.update({k:new['grades'][k]-old['grades'][k] for k in 'BMCO'})
        # Hold the reference execution fixed and apply the recorded rate selector.
        ref=grids.load(grids.DATA/(match+'.json.gz'))
        ratesrc=rates.read(rates.DATA/(key+'.json.gz'))
        count=0
        for v,r in zip(ref['examples'],ratesrc['examples'],strict=True):
            assert v['group']==r['group'] and v['annotated']==r['annotated']
            count+=int(v['slot']!=r['slot'])
            v['slot']=r['slot']
        rows=list(yield_rows(ref,field,'reference'))
        common=audit(rows)['levels'][w]
        d['selection_differences']=count
        d['selection_only']={k:common[k]-old[k] for k in ('overall','on_gains')}
        d['common_selection']={k:new[k]-common[k] for k in ('overall','on_gains')}
        d['grade_disagreements']={arm:0 for arm in 'BMCO'}
        for x,y in zip(rows,yield_rows(ratesrc,field,'overlap'),strict=True):
            assert x[:3]==y[:3]
            for i,arm in enumerate('BMCO',3):
                d['grade_disagreements'][arm]+=int(x[i]!=y[i])
        for label in ('overall','on_gains'):
            close(d['selection_only'][label]+d['common_selection'][label],d[label])
        drift[key]=d
    return dict(reference=reference,panels=multi,drift=drift)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exact',action='store_true')
    a=p.parse_args()
    print(json.dumps(report('exact' if a.exact else 'score'),indent=2))
