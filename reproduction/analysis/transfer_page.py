"""Bound the answer scores on a fixed table using only page localization as the constraint."""
from fractions import Fraction as F
import argparse,json
from . import transfer_joint as j
from . import transfer_bounds as a
from . import transfer_frontier as chain

d=j.d
lp=j.lp
SINGLE=('C-Z','O-Z','J')


def contrast(v,metric):
    if metric=='C-Z':return v[0]-v[2]
    if metric=='O-Z':return v[1]-v[2]
    return d.transform(v,metric)


def menus(rows,answer,metric):
    return [[(q[0],contrast(g,metric)) for q,g in zip(r,x,strict=True)]
            for r,x in zip(rows,answer,strict=True)]


def points(rows,key,floor,records):
    item=chain.envelope(rows,{'page':floor},True)
    def mark(entry):
        if entry is None:return
        witness=entry.pop('witness')
        digest=a.digest(witness)
        assert digest==entry['sha256'] and records.setdefault(digest,witness)==witness
    for name in ('lower','upper'):
        group=item[name]
        mark(group['last'])
        for entry in group['limits']['page'].values():mark(entry)
    item['sign']=a.category(item,'page','floor')
    item['at']=a.category(item,'page','exact')
    return item


def page_only(cols,observed,actual,objective,provided):
    assert objective in ('J','H-M')
    rows=[]
    for i,anchor in enumerate(observed):
        one=[]
        for k,v in enumerate(cols[j.LABEL][i]):
            surplus=v[0]-cols[j.LABEL][i][anchor][0]
            diag=tuple(contrast(cols[c][i][k],objective) for c in j.NAMES)
            one.append(((surplus,),diag))
        rows.append(one)
    solution=lp.solve(rows,observed) if provided is None else provided
    anchor,extra,y,weights=lp.verify(rows,solution)
    point=j.vector(cols,anchor,extra)
    audit=solution['audit']
    lo=F(audit['lower']);hi=F(audit['upper'])
    p=point[j.LABEL][0]
    assert p>=actual[j.LABEL][0]
    assert hi==max(contrast(point[name],objective) for name in j.NAMES)
    return dict(lower=a.number(lo),upper=a.number(hi),gap=a.number(hi-lo),
                exact=lo==hi,decision=j.decision(lo,hi),rounded=audit['roundings'],
                prices=solution['y'],weights=solution['a'],extra=len(extra),
                point=j.readable(point,actual)),solution


def force_sign(entry,key='J'):
    j0=entry[key]['sign']
    if key=='J' and entry['C-Z']['sign']!='positive':return 'gain unresolved'
    if j0=='positive':return 'positive'
    if j0=='negative':return 'negative'
    return 'unresolved'


def path(panel,root=d.arrivals.DATA):
    assert panel in d.INPUTS
    return root/'transfer'/('page-constraints-'+panel+'.json.gz')


def report(panel,root=d.arrivals.DATA,*,search=False):
    cols,observed=j.inputs(panel,root)
    actual=j.vector(cols,observed)
    floor=actual[j.LABEL][0]
    paired=panel=='window'
    # Regenerate every upstream price certificate before checking which floors are redundant.
    _,prior=j.run(panel,root,search=False)
    filed=None if search else d.arrivals.known.pages.link.read(path(panel,root))
    records={};joint={};cells={};joint_records={}
    zeros=[]
    def check_price(scheme,key,target,lo,hi):
        name='/'.join([key,scheme,target])
        other=prior[name];check=other['audit']
        # A zero price on each answer floor leaves a certificate on Page alone.
        assert lo<=F(check['upper'])
        if not any(map(F,other['y'][:-1])):
            assert F(check['lower'])<=hi and lo<=F(check['upper'])
            if lo==hi and check['exact']:assert lo==F(check['lower'])
            zeros.append(name)
    for name in j.NAMES:
        item={}
        for key in SINGLE+(('H-M',) if paired else ()):
            rows=menus(cols[j.LABEL],cols[name],key)
            bounds=points(rows,key,floor,records)
            value=contrast(actual[name],key)
            bounds['observed']=a.number(value)
            for kind in ('exact','floor'):
                lo,hi=[F(bounds[q]['limits']['page'][kind]['value_exact']) for q in ('lower','upper')]
                assert lo<=value<=hi
            if key in ('J','H-M'):
                for condition in ('Individual+Page','Answers+Page'):
                    check_price(condition,key,name,lo,lo)
            item[key]=bounds
        item['majority']=force_sign(item)
        cells[name]=item
    all_above=all(v['C-Z']['sign']=='positive' for v in cells.values())
    for key in (('J','H-M') if paired else ('J',)):
        data,w=page_only(cols,observed,actual,key,None if search else filed['joint'][key])
        lo=F(data['lower']['exact']);hi=F(data['upper']['exact'])
        check_price('Answers+Page',key,'Max',lo,hi)
        data['supports_majority']=bool(key=='J' and lo>0 and all_above)
        assert max(F(v[key]['lower']['limits']['page']['floor']['value_exact']) for v in cells.values())<=hi
        joint[key]=data;joint_records[key]=w
    book=dict(single=records,joint=joint_records)
    if not search:assert book==filed
    return (dict(cells=cells,joint=joint,all_above=all_above,requests=len(observed),panel=panel,
                 zero_prices=zeros,actual=j.readable(actual,actual),floor=a.number(floor)),book)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',choices=d.INPUTS)
    parser.add_argument('--search',action='store_true')
    parser.add_argument('--record')
    args=parser.parse_args()
    result,book=report(args.panel,search=args.search)
    if args.record:
        result=book['joint'][args.record] if args.record in book['joint'] else book['single'][args.record]
    print(json.dumps(result,indent=2,allow_nan=False))
