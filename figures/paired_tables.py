"""Generate the complete retrospective rematching and retrieval displays."""
from fractions import Fraction as Q

from main_tables import LOCATORS,emit,fmt
from series import load,write


def rematched(raw):
    rows=[]
    for label,key in (('Photo','kheval'),('Test','kceval'),('Train','rktrain'),('Repeat','skytrain')):
        if rows:
            rows.append(r'\midrule')
        for model in '37':
            if model=='7':
                rows.append(r'\addlinespace[1pt]')
            for grade,rule in (('score','D'),('exact','L')):
                for total,path in (('fixed','F'),('native','N')):
                    s=raw[grade][key+model+'.'+total]
                    f,r=s['forward'],s['reverse']
                    low,high=s['net_limits']['common']
                    assert low<=s['net']==f['matched']-r['matched']<=high
                    assert f['fixed_matches']+f['variable_matches']==f['matched']
                    first=path=='F' and rule=='D'
                    line=[label if first and model=='3' else '', model+'B' if first else '',
                          rule,path,s['common'],str(f['matched'])+'/'+str(r['matched']),
                          f['fixed_matches'],f'$[{low},{high}]$']
                    for a in (s['full_rematching']['forward'],f):
                        for group in ('pooled','within'):
                            line.append(f'${float(Q(a[group])):.2f}$')
                    for case in ('forward','also_C','any_M'):
                        v=s[case]['rate_gap']
                        line.append('---' if v is None else fmt(float(Q(v)),1,True))
                    rows.append(line)
    assert sum(isinstance(x,list) for x in rows)==32
    emit('rematching','lccc'+'r'*11,[
        r'&&&&\multicolumn{4}{c}{Common gains}&\multicolumn{2}{c}{All requests}&'
        r'\multicolumn{2}{c}{Common only}&\multicolumn{3}{c}{High M gap (points)} \\',
        r'\cmidrule(lr){5-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(l){13-15}',
        r'Panel & Size & Gr. & Tot. & $n$ & F/R & Fix & Net range & Pool & Pair & Pool & Pair & Alone & Both & Any \\'],
        rows,['rematching/{score,exact}/*'],3.1,'footnotesize',1.035)


def bounds(pair):
    low,high=pair
    assert high>=low
    return f'$[{100*low:.2f},{100*high:.2f}]$'


def contrasts(data):
    rows=[]
    ss=[]
    filters={'drop_repeated':'No repeat','omit_none':'No None type','scalar':'Scalar only',
             'valid':'Valid index','drop_invalid':'Valid file','omit_mismatch':'No mismatch',
             'drop_issue':'No issue','drop_anomaly':'No anomaly','omit_all':'Combined'}
    labels={'ANLS':'ANLS','exact':'Exact','literal':'Lit.','exact_literal':'Lit. ex.'}
    for name,code in (('long','MP'),('external','Ext.')):
        if rows:
            rows.append(r'\midrule')
            ss.append(r'\midrule')
        panel=data['panels'][name]
        for where,names in [('metrics',labels),('subsets',filters)]:
            if where=='subsets':
                rows.append(r'\addlinespace[1pt]')
            for key in names:
                if key not in panel[where]:
                    assert where=='subsets'
                    continue
                z=panel[where][key]
                line=[code if key=='ANLS' else '',names[key],z['inputs']]
                line += [fmt(z[k]) for k in ('B','M','C','O','gain','only_M','only_C','both','neither')]
                line += [fmt(z[k],2,True) for k in ('overall','on_gain','outside')]
                rows.append(line)
        for key,desc in (('overall','All'),('on_gain','Gains')):
            a=data['primary']['interval'][name][key]
            b=data['wider']['interval'][name][key]
            assert abs(a['value']-b['value'])<1e-12
            ss.append([code if key=='overall' else '',desc,fmt(a['value'],2,True),
                       bounds([a['low'],a['high']]), bounds([b['low'],b['high']]),
                       *[bounds(panel['limits'][i][key]) for i in ('first_or_cap','tie_or_cap')]])
    assert sum(isinstance(x,list) for x in rows)==17
    emit('retrieved-scores','ll'+'r'*13,[
        r'&&&\multicolumn{4}{c}{Mean credit}&\multicolumn{5}{c}{On gains}&\multicolumn{3}{c}{M minus C} \\',
        r'\cmidrule(lr){4-7}\cmidrule(lr){8-12}\cmidrule(l){13-15}',
        r'Panel & Rule & Inputs & B & M & C & O & $G$ & M only & C only & Both & None & All & Gains & Other \\'],
        rows,['retrieved-controls/panels/*/{metrics,subsets}'],2.65,'footnotesize',1.05)
    emit('retrieved-limits','llrrrrr',[
        r'&&&\multicolumn{2}{c}{Nominal 95\% limits}&\multicolumn{2}{c}{Free grades} \\',
        r'\cmidrule(lr){4-5}\cmidrule(l){6-7}',
        r'Panel & Measure & Est. & Original & Wider & First & Any \\'],
        ss,['retrieved-controls/{primary,wider}/interval','retrieved-controls/panels/*/limits'],5,'small',1.065)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    rematched(load('rematching'))
    contrasts(load('retrieved-controls'))
    write('paired-tables',LOCATORS)
    print(list(LOCATORS))
