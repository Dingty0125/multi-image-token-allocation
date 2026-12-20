"""Close the three sub-1e-18 intervals using existing page-only assignments."""
import json
from argparse import ArgumentParser
from pathlib import Path
from fractions import Fraction as F
from . import transfer_page as p,transfer_joint as j,transfer_data as d,transfer_lp as lp

CASES=(('window','s.ratio',('Answers+Page',)),
       ('triple','7.one',('Individual+Page','Answers+Page')))


def check(panel,name,schemes,root):
    cols,chosen=j.inputs(panel,root)
    actual=j.vector(cols,chosen)
    single,_=p.report(panel,root)
    path=root/'transfer'/('page-constraints-'+panel+'.json.gz')
    bound=single['cells'][name]['J']['lower']['limits']['page']['floor']
    pick=d.arrivals.known.pages.link.read(path)['single'][bound['sha256']]
    base=pick['slots']
    alt=[(int(i),int(t),F(v)) for i,t,v in [pick['extra']]] if pick['extra'] else []
    vals=j.vector(cols,base,alt)
    price=F(pick['slope'])
    assert price>=0 and vals['Page'][0]==actual['Page'][0]==F(pick['x'])
    assert all(vals[k][0]>=actual[k][0] for k in j.FIELDS)
    attained=d.transform(vals[name],'J')
    assert attained==F(pick['y'])==F(bound['value_exact'])
    signed_book=d.arrivals.known.pages.link.read(j.file(panel,root))
    result={}
    for scheme in schemes:
        spec='J',scheme,name
        key='/'.join(spec)
        rows,floors,goals=j.problem(spec,cols,chosen)
        audit=signed_book[key]['audit']
        anchor,extras,y,a=lp.verify(rows,signed_book[key])
        assert F(audit['lower'])==attained<F(audit['upper'])
        assert F(audit['upper'])-attained<F(1,10**18)
        repaired=lp.certify(rows,base,alt,y,a)
        page_only=lp.certify(rows,base,alt,tuple(F(price if k=='Page' else 0) for k in floors),(F(1),))
        assert repaired==page_only and repaired['exact'] and F(repaired['lower'])==attained
        result[key]=dict(exact=str(attained),gap_before=str(F(audit['upper'])-attained),
                         slope=str(price),mixed=len(alt),sha256=bound['sha256'])
    return dict(checked=result,point=j.readable(vals,actual))


def report(root=d.arrivals.DATA):
    return {a:check(a,b,c,root) for a,b,c in CASES}


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=d.arrivals.DATA)
    print(json.dumps(report(parser.parse_args().data),sort_keys=True,allow_nan=False))
