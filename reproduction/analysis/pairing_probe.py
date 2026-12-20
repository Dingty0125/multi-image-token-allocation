"""Rebuild conditional variance from four-question changes and price audit plans."""
import argparse,json
from pathlib import Path
from math import fsum
from . import pairing_range as grouped,switch_sampling as sample,switch_budget as budget
from . import arrival_inputs as data, arrival_stats as stats
from .orientation import near

EXPECTED={'double':(99,642,25068),'triple':(47,276,5484),'window':(119,952,357)}


def volume(inputs,cell):
    """A size-specific mass includes every eligible gallery, even a fixed one."""
    total=fsum(m['mass'] for m,_ in inputs if m['n']>=2)
    all_rows={tuple(t['galleries']):t for t in cell['galleries']}
    rows={}
    for meta,_ in inputs:
        n=meta['n']
        if n==1:continue
        size=str(n)
        y=rows.setdefault(size,dict(galleries=0,mass=0.,zero=0,zero_mass=0.,weighted_variance=0.))
        y['galleries']+=1
        w=meta['mass']/total
        if n>=4:rec=all_rows.pop(tuple(meta['galleries']))
        else:rec=dict(variance=0.,zero=True)
        y['mass']+=w
        y['zero']+=int(rec['zero'])
        y['zero_mass']+=w*rec['zero']
        y['weighted_variance']+=w*rec['variance']
    assert not all_rows
    near(fsum(t['mass'] for t in rows.values()),1.)
    near(fsum(t['weighted_variance'] for t in rows.values()),cell['variance'])
    return rows


def expenditure(cases):
    designs={}
    for mode,law in cases.items():
        designs[mode]={k:z for k,(p,z) in law.items()}
    return designs


def matched(prices,cell):
    rows={}
    for mode,table in prices['plans'].items():
        result=rows[mode]={}
        values=cell['prepaid' if mode=='given_C' else 'moments']
        for k,accounts in table.items():
            result[k]={}
            s=values[k]['variance']
            for cost in ('one_cell','all_cells'):
                table2=result[k][cost]={}
                for share,ledger in accounts[cost]['matched'].items():
                    if ledger.get('exhaustive',False):
                        table2[share]=dict(exhaustive=0.)
                    else:
                        table2[share]={t:None if plan is None else s*plan['mse_factor'] for t,plan in ledger.items()}
    return rows


def report(panel,galleries):
    if not __debug__:raise RuntimeError('enable assertions')
    if panel not in EXPECTED:raise ValueError('unknown panel')
    _,design=stats.cohort(panel,galleries)
    inputs=grouped.cases(panel,galleries)
    pages=grouped.PAGES[panel]
    summary,arrays,prepared=sample.prepare(inputs,pages)
    assert (summary['groups'],summary['inputs'],summary['probes'])==EXPECTED[panel]
    assert summary['eligible']==data.EXPECTED[panel][5]
    assert summary['full_eligible']==pages*summary['eligible']
    cold=sample.proposals(arrays)
    warm=sample.proposals(arrays,prepaid=True)
    assert set(warm)==set(cold)
    prices=budget.accounts(prepared,arrays,cold,warm,pages)
    prices['eligible']=budget.inclusive(inputs,prices['fixed'],pages)
    near(summary['eligible'],prices['eligible']['C']['reads'])
    near(summary['full_eligible'],prices['eligible']['full']['reads'])
    near(summary['exact'],prices['fixed']['exact']['reads'])
    near(summary['exact_extra'],prices['fixed']['exact_extra']['reads'])
    near(summary['selector_text'],prices['fixed']['exact']['selector_text'])
    near(summary['selector_rows'],prices['fixed']['exact']['selector_rows'])
    near(summary['selector_visual'],prices['fixed']['exact']['selector_visual'])
    result={}
    for idx,metric in enumerate(stats.METRICS):
        rows=result[metric]={}
        for cell in grouped.CELLS:
            v=rows[cell]=sample.evaluate(prepared,arrays,cold,cell,idx,warm)
            v['sizes']=volume(inputs,v)
            v['zero_mass']=fsum(t['zero_mass'] for t in v['sizes'].values())
            v['matched']=matched(prices,v)
            for k in ('uniform','active','bound'):
                if k in v['moments']:assert v['moments'][k]==v['prepaid'][k]
            if panel=='window':near(v['variance'],sum(v['components'].values()))
    return dict(panel=panel,primary=stats.METRICS[0],design=design,work=summary,
                proposals=expenditure(dict(cold=cold,prepaid=warm)),prices=prices,panels=result)


def rebuild(panel,root=data.DATA):
    views,_=data.read(panel,root)
    return report(panel,views)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',choices=EXPECTED)
    parser.add_argument('--data',type=Path,default=data.DATA)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    out=json.dumps(rebuild(args.panel,args.data),allow_nan=False)
    if args.out:
        with args.out.open('x') as f:f.write(out+'\n')
    else:print(out)
