"""Replay the main comparisons from the anonymous grade arrays and the separate selection scores."""
from argparse import ArgumentParser
import json
import math
import sys
import numpy as np
from . import choices, matched_effects, ordinary, overlap, panels, priced_menus
from . import rates, receipt_rates, switches


def match(x,y):
    if not math.isclose(float(x),float(y),rel_tol=0,abs_tol=1.e-10):
        raise AssertionError((x,y))


def family(report,size):
    assert len(report['scores'])==size==len(report['simultaneous'])
    assert set(report['scores'])==set(report['simultaneous'])
    assert report['draws']==10_000
    for v in report['scores'].values():
        assert math.isfinite(v['est']) and math.isfinite(v['se']) and v['se']>=0
        if 'sim_lo' in v:
            assert v['sim_lo']<=v['est']<=v['sim_hi']
        else:
            assert v['se']<=1.e-12
    return report


def replay_receipts(field):
    data = {}
    for m in '37':
        k = 'rktrain'+m
        src = receipt_rates.read(receipt_rates.DATA/(k+'.json.gz'))
        estimates = receipt_rates.points(src,field)
        contrasts = family(receipt_rates.family(src,field),5)
        values = contrasts['scores']
        trace = switches.read(k)
        counts = {t:switches.summarize(src,trace,field,t) for t in ('fixed','native')}
        robust = family(overlap.summarize(src,overlap.read(),field),15)
        for base,name in [('f1','fixed'),('n1','native')]:
            for tag in (base,'n4'):
                match(estimates[tag]['M-C'],values[tag+'.M-C']['est'])
            change = values['n4-'+base+'.M-C']
            match(estimates['n4']['M-C']-estimates[base]['M-C'],change['est'])
            match(counts[name]['all']['delta'],change['net_count'])
        data[k] = dict(means=estimates,contrasts=contrasts,switches=counts,filters=robust)
    return data


def replay_original(field):
    result = family(matched_effects.joint(field),486)
    points = {}
    for dataset,mark in matched_effects.DOMAINS.items():
        for m in '37':
            key = 'k'+mark+'eval'+m
            src = rates.read(rates.DATA/(key+'.json.gz'))
            p = rates.report(src,field)
            values = {}
            for lev in rates.RATES:
                row = {c:p[lev+'.'+c] for c in ('B','M','C','O','O-B','M-C')}
                for c in ('M-C','O-B'):
                    match(row[c],result['scores'][dataset+'.'+m+'.'+lev+'.'+c]['est'])
                values[lev] = row
            points[key] = values
    paid = family(priced_menus.panel(False,field),112)
    for key,v in paid['scores'].items():
        run,width,kind = key.split('.')
        step = 192 if run.startswith('kd') else 96
        start = int(width)//step
        levels = points[run]
        low = levels['n'+str(start)]
        high = levels['n'+str(start+(2 if step==192 else 1))]
        if kind=='gain':
            match(v['est'],low['O-B'])
        elif kind in ('M','C','O'):
            match(v['est'],low[kind]-high['B'])
        assert v['lower']<=v['est']+1.e-10 and v['est']<=v['upper']+1.e-10
    return dict(means=points,matched=result,priced=paid)


def replay_reference(field):
    obj = {k:ordinary.load(k) for k in sum(ordinary.PANELS,())}
    actual = family(ordinary.compare(obj,int(field=='exact')),184)
    crossed = family(panels.joint(field),68)
    for key,s in actual['summary'].items():
        for k in ('M-C','O-B'):
            a,b=k.split('-')
            match(s['means'][a]-s['means'][b],crossed['scores'][key+'.'+k]['est'])
    return dict(ordinary=actual,controlled=crossed)


def compute(field='score',only='all'):
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    if only not in ('all','original','receipts','reference') or field not in ('score','exact'):
        raise ValueError((field,only))
    directions = choices.decide()
    assignment = choices.audit(directions)
    assert sum(v['requests'] for v in assignment.values())==5074
    result = dict(metric=field,preview=assignment)
    if only in ('all','receipts'):
        result['receipts'] = replay_receipts(field)
    if only in ('all','original'):
        result['original'] = replay_original(field)
    if only in ('all','reference'):
        result['reference'] = replay_reference(field)
    return result


def json_default(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def show(obj):
    def fmt(v):
        txt = f"{100*v['est']:+.2f}"
        if 'sim_lo' in v:
            txt += f" [{100*v['sim_lo']:+.2f}, {100*v['sim_hi']:+.2f}]"
        return txt
    print('Score rule',obj['metric'],'/ point differences on a 0 to 100 scale')
    print('Selection from separate previews, before reader grades are opened')
    for run,x in obj['preview'].items():
        print(f"{run:12s} {x['hits']:4d} / {x['requests']:4d} assigned to annotated image")
    if 'receipts' in obj:
        print('\nAdditional receipt pairs. Five contrasts per reader')
        for run,x in obj['receipts'].items():
            print(run)
            for k,v in x['contrasts']['scores'].items():
                print(f'  {k:<14s} {fmt(v)}')
            for total,d in x['switches'].items():
                raw=d['all']
                print(' ',total,'C-only to M-only',raw['toward_M'],'opposite',raw['toward_C'])
    if 'original' in obj:
        x=obj['original']
        print('\nOriginal panels. G = O minus B and D = M minus C at 25% retention, T = K')
        for d in matched_effects.DOMAINS:
            for m in '37':
                g=x['matched']['scores']
                prefix=d+'.'+m+'.n2.'
                print(f'{d:8s} {m}B  G {fmt(g[prefix+"O-B"]):>25s}   D {fmt(g[prefix+"M-C"])}')
        print('\nNative documents. O gain, gain after charging the preview, best O direction after charging')
        for k in (192,384):
            for m in '37':
                p='kdeval'+m+'.'+str(k)+'.'
                print(m+'B',k,*[fmt(x['priced']['scores'][p+a]) for a in ('gain','O','dir')])
    if 'reference' in obj:
        print('\nSeparate ordinary executions. Full, balanced with preview budget returned, O, hard selection')
        for run,x in obj['reference']['ordinary']['summary'].items():
            print(f'{run:12s}',*[f"{100*x['means'][k]:6.2f}" for k in ('full','equal','plainO','hard')])
    print('\nIntervals are simultaneous within the listed family. Do not pool tasks or families.')


def main(argv=None):
    p=ArgumentParser(description=__doc__)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--only',choices=['all','original','receipts','reference'],default='all')
    p.add_argument('--json',action='store_true')
    opt=p.parse_args(argv)
    data=compute('exact' if opt.exact else 'score',opt.only)
    if opt.json:
        json.dump(data,sys.stdout,default=json_default,allow_nan=False,sort_keys=True,indent=2)
        print()
    else:
        show(data)


if __name__=='__main__':
    main()
