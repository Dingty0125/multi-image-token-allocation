"""Separate the source split, visual share and their joint transplant during prefill."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from . import grids,choices
from .inference import analyze_matrix, signs

DATA=grids.DATA.parent/'share_swap'
PANELS={'theval3':136,'tceval3':36}
MODES=('relative','total','joint','prior')
PRIMARY=('O-B','R-B','T-B','J-B','R-T','interaction','O-Rprime','O-Tprime',
         'O-Jprime','J-Jprime','Jminus-Jplus','J-I')
MATCHED=('H-M','R-H','J-H','T-H','change_vs_control','offset.I','offset.B','offset.O')
MEASURES=('tv','share','dv','dr','v','r')


def validate(src):
    name=src['name']
    n=PANELS[name]
    assert src['groups']==n and len(src['examples'])==8*n
    assert sorted(src['run_order'])==list(range(n))
    assert src['modes']==list(MODES)
    for z,row in enumerate(src['examples']):
        g,a=divmod(z,8)
        display,iteration=divmod(a,4)
        assert (g,display,iteration)==tuple(row[k] for k in ('group','display','iteration'))
        assert row['annotated']==display^(iteration//2)^(iteration%2)
        assert row['slot'] in (0,1)
        for metric in ('score','exact','cap'):
            x=np.asarray(row[metric])
            assert x.shape==(4,9) and np.isin(x,[0,1]).all()
            assert (x[:,::4]==x[0,::4]).all()
        for k in ('first','changed'):
            assert len(row[k])==4 and all(j in (0,1) for j in row[k])
        for k in ('string_drift','margin_drift'):
            assert len(row[k])==3 and all(j in (0,1) for j in row[k])
        moved=np.asarray(row['dose'])
        assert moved.shape==(4,2,6) and np.isfinite(moved).all()
        assert np.max(abs(moved))<=1.000001 and (moved[:,:,[0,4,5]]>=-1.e-6).all()
        assert (moved[0,:,2]==0).all() and (moved[1,:,3]==0).all()
        # Every transfer compares against the same unaltered 144 / 144 trajectory.
        assert abs(moved[0,:,5]-moved[2,:,5]).max()<2e-6
        assert abs(moved[1,:,4]-moved[2,:,4]).max()<2e-6
        tv,da,dv=(moved[:,:,i] for i in range(3))
        assert (tv+2e-6>=(abs(da)+abs(dv-da)+abs(dv))/2).all()
        base=moved[:,:,4:]-moved[:,:,2:4]
        assert abs(base-base[0]).max()<2e-6
    return src


def read(path):
    src=json.loads(gzip.decompress(path.read_bytes()))
    assert path.name==src['name']+'.json.gz'
    return validate(src)


def orient(x,slot):
    # The physical and donor counts are indexed by displayed image 0.
    # A preview choice of image 1 mirrors both axes of the square.
    assert slot in (0,1) and len(x)==9
    return x[::1-2*slot]


def cells(row,ordinary,metric):
    for k in ('group','display','iteration','annotated','slot'):
        assert row[k]==ordinary[k]
    R,T,J,H=[orient(x,row['slot']) for x in row[metric]]
    direct=orient(ordinary[metric],row['slot'])
    a=dict(I=R[0],B=R[4],O=R[8],Jminus=J[2],Jplus=J[6],M=direct[5])
    for label,v in zip('RTJH',(R,T,J,H),strict=True):
        a[label]=v[5]
        a[label+'prime']=v[7]
    for key,j in zip('IBO',(0,4,8),strict=True):
        a['offset.'+key]=a[key]-direct[j]
        a['grade_drift.'+key]=int(a[key]!=direct[j])
    for name in PRIMARY+MATCHED+('H-B',):
        if '-' in name:
            x,y=name.split('-')
            a[name]=a[x]-a[y]
    a['interaction']=a['J']-a['R']-a['T']+a['B']
    a['change_vs_control']=a['H-M']-a['offset.B']
    return a


def pair_stats(src,ordinary,metric):
    assert metric in ('score','exact')
    assert ordinary['name']=='m'+src['name'][1:]
    records=[cells(r,q,metric) for r,q in zip(src['examples'],ordinary['examples'],strict=True)]
    data={k:np.array([r[k] for r in records],float).reshape(-1,8).mean(axis=1) for k in records[0]}
    results=dict(points={k:float(x.mean()) for k,x in data.items()})
    for field,contrasts in [('primary',PRIMARY),('matched',MATCHED)]:
        mat=np.column_stack([data[k] for k in contrasts])
        panel=analyze_matrix(contrasts,mat,exact=True,permutations=(field=='primary'))
        if field=='matched':
            # The earlier sensitivity used the same random signs for all columns in execution order.
            panel['paired_sign']=signs(mat[src['run_order']],contrasts)
        results[field]=panel
    return results


def describe(src):
    rows=src['examples']
    dose=np.asarray([r['dose'] for r in rows]).mean(axis=0)
    movement={}
    for i,m in enumerate(MODES):
        movement[m]={k:dict(zip(MEASURES,dose[i,j].tolist(),strict=True))
                     for j,k in enumerate(('all','final'))}
        for k in ('first','changed'):
            movement[m][k]=sum(r[k][i] for r in rows)
    drift={k:np.sum([r[k] for r in rows],axis=0).tolist() for k in ('margin_drift','string_drift')}
    return dict(movement=movement,drift=drift,wrong=sum(r['slot']!=r['annotated'] for r in rows),
                groups=src['groups'],requests=len(rows),caps=int(np.sum([r['cap'] for r in rows])))


def run(key,metric):
    picked,_=choices.decide()['p'+key[1:]]
    src=read(DATA/(key+'.json.gz'))
    choices.compare(picked,src['examples'])
    ordinary=grids.load(grids.DATA/('m'+key[1:]+'.json.gz'))
    return dict(name=key,metric=metric,**describe(src),**pair_stats(src,ordinary,metric))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    rows=[run(key,'exact' if args.exact else 'score') for key in PANELS]
    if args.json:
        print(json.dumps(rows,indent=2,allow_nan=False))
        return
    for row in rows:
        print(row['name'],row['metric'],row['requests'],'requests,',row['wrong'],'routing errors')
        for name in ('primary','matched'):
            print(name,'in percentage points')
            for k,v in row[name]['scores'].items():
                span=f"[{100*v['sim_lo']:+.2f}, {100*v['sim_hi']:+.2f}]" if 'sim_lo' in v else 'constant'
                print(f"{k:20s} {100*v['est']:+6.2f} {span}")
        for k,d in row['movement'].items():
            print(k,'mean total variation',round(d['all']['tv'],5),'final question row',round(d['final']['tv'],5))


if __name__=='__main__':
    main()
