"""Deterministic sensitivity to additional accepted answers and to replacing or dropping units."""
import json
from argparse import ArgumentParser
from pathlib import Path
from . import reference_inputs as data,reference_bounds as p
from .orientation import near


def sensitivity(views,obj,meta,source):
    assert source['panel']=='window' and source['primary']==data.METRICS[0]
    assert meta==data.validate(obj,views)
    tables={metric:{k:[] for k in p.NAMES} for metric in data.METRICS}
    direct={metric:[{k:[] for k in p.NAMES} for _ in (0,1)] for metric in data.METRICS}
    for ix,r in enumerate(obj['items']):
        j=ix//4
        pair=views[2*j:2*j+2]
        ids,rows,sim=data.classes(r,pair,ix%4)
        net=p.weights(pair,ix%4,ids,len(rows))
        by_order=[p.weights(pair,ix%4,ids,len(rows),d) for d in (0,1)]
        for t,metric in enumerate(data.METRICS):
            g=[a[t] for a,b in rows]
            h=[b[t] for a,b in rows]
            for name,weights in net.items():
                v=p.range_for(weights,g,h,sim,bool(t%2))
                tables[metric][name].append(v)
                checks=[]
                for d,cols in enumerate(by_order):
                    x=sum(c*g[k] for k,c in cols[name].items())
                    direct[metric][d][name].append(x)
                    checks.append(x)
                assert sum(checks)==2*v[0]
    out={}
    for metric,table in tables.items():
        family=source['panels'][metric]['pairing']
        assert set(family['scores'])==set(p.NAMES)
        contrasts={}
        for name,parts in table.items():
            column,blocks=p.reduce(parts)
            near(column['est'],family['scores'][name]['est'])
            near(blocks,family['totals'][name])
            for d in (0,1):
                x=direct[metric][d][name]
                assert len(x)==476
                y=[sum(x[i:i+4])/(4*p.DIV) for i in range(0,476,4)]
                base=family['by_display'][str(d)][name]
                near(y,base['values'])
                near(sum(x)/(476*p.DIV),base['mean'])
            column['sampling']=family['scores'][name]['direction']
            if column['sampling']!='unresolved':
                assert column['sign']==(1 if column['sampling']=='positive' else -1)
            contrasts[name]=column
        triggers={}
        for cell in p.CELLS:
            for rival in p.RIVALS:
                a,b,c=(contrasts[cell+'.'+name] for name in ('H-M','H-'+rival,'M-'+rival))
                crossed=a['sampling']==b['sampling']=='positive' and c['sampling']=='negative'
                assert crossed==family['decisions'][cell]['reversal'][rival]
                if crossed:
                    result=p.weakest((a,b,c))
                    assert result==p.weakest((b,c))
                    triggers[cell+'.'+rival]=result
        out[metric]=dict(contrasts=contrasts,reversals=triggers)
    return dict(primary=data.METRICS[0],metadata=meta,units=119,requests=476,panels=out)


def report(root=data.page.DATA):
    from .arrival_stats import report as original
    views,table,meta=data.read(root)
    return sensitivity(views,table,meta,original('window',views))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    p0=ArgumentParser(description=__doc__)
    p0.add_argument('--data',type=Path,default=data.page.DATA)
    p0.add_argument('--out',type=Path)
    a=p0.parse_args()
    text=json.dumps(report(a.data),allow_nan=False)+'\n'
    if a.out:
        with a.out.open('x') as f:f.write(text)
    else:print(text,end='')

