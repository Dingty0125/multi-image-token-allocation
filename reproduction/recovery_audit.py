"""Inspect aligned visual allocation grades in one CSV, with no external dependencies."""
import argparse
import csv
from collections import Counter,defaultdict
from fractions import Fraction as F
import json
import math
from pathlib import Path
import sys

HEADER=('group','request','width','B','M','C','O')
ARMS='BMCO'
ISOLATED=('neither','C_only','M_only','both')
LINES=('both_wrong','gain','loss','both_right')
TABLE=tuple(format(i,'04b') for i in range(16))


def read_csv(file):
    parser=csv.DictReader(file,strict=True)
    if not parser.fieldnames or sorted(parser.fieldnames)!=sorted(HEADER):
        raise ValueError('expected exactly '+','.join(HEADER))
    for row in parser:
        if None in row or None in row.values():
            raise ValueError(f'malformed CSV row {parser.line_num}')
        yield tuple(row[k] for k in HEADER)


def match(rows):
    by_width=defaultdict(dict)
    for line,row in enumerate(rows,1):
        if not isinstance(row,(tuple,list)) or len(row)!=7:
            raise ValueError(f'expected seven fields in row {line}')
        group,uid,raw,*values=row
        if not all(isinstance(x,str) and x.strip() and x==x.strip() for x in (group,uid)):
            raise ValueError(f'IDs must be nonempty trimmed strings in row {line}')
        if not str(raw).isascii() or not str(raw).isdigit() or int(raw)<=0:
            raise ValueError('width must be a positive integer')
        width=int(raw)
        if width not in by_width and len(by_width)>=2:raise ValueError('at most two widths')
        if uid in by_width[width]:raise ValueError(f'duplicate request at width {width}')
        try:vals=tuple(float(x) for x in values)
        except (ValueError,TypeError,OverflowError) as err:
            raise ValueError(f'invalid grade in row {line}') from err
        if any(isinstance(v,bool) for v in values) or any(not 0<=v<=1 for v in vals):
            raise ValueError(f'grades must be finite and in [0,1] in row {line}')
        by_width[width][uid]=(group,vals)
    if len(by_width) not in (1,2):raise ValueError('supply one or two widths')
    keys=sorted(by_width)
    groups={k:group for k,(group,_) in by_width[keys[0]].items()}
    for panel in by_width.values():
        if {k:g for k,(g,_) in panel.items()}!=groups:
            raise ValueError('unmatched request set or changed group')
    sizes=Counter(groups.values())
    points=[(F(1,len(sizes)*sizes[groups[uid]]),tuple(by_width[k][uid][1] for k in keys))
            for uid in sorted(groups)]
    return keys,len(sizes),points


def segments(corners):
    """Lengths of the common-threshold intervals, evaluated at the closed right boundary."""
    last=0.
    for t in sorted({1.,*(x for row in corners for x in row)}):
        if t>last:
            yield t-last,tuple(tuple(int(x>=t) for x in row) for row in corners)
            last=t


def directions(events):
    """Exact signs at every observed threshold using rational group weights."""
    out=[]
    net=F(0)
    for t in sorted((v for v in events if v>0),reverse=True):
        net+=events[t]
        out.append([t,float(net),(net>0)-(net<0)])
    return dict(min=min(x[1] for x in out),max=max(x[1] for x in out),
                signs=sorted({x[2] for x in out}),threshold_one=out[0][1],
                upper_endpoint_value_sign=out[::-1])


def add(events,a,b,w):
    # Integral of a difference of nested threshold indicators, one shared cutoff.
    events[a]+=w
    events[b]-=w


def summarize(grid,curves):
    # Grid strings have bits B, M, C, O, in reading order.
    table={k:math.fsum(grid[k]) for k in TABLE}
    close(sum(table.values()),1.)
    scores={name:sum(v for k,v in table.items() if k[j]=='1') for j,name in enumerate(ARMS)}
    rows={}
    for ax,bits in zip(LINES,('00','01','10','11')):
        cells=[table[bits[0]+v+bits[1]] for v in ('00','01','10','11')]
        rows[ax]=dict(zip(ISOLATED,cells),mass=sum(cells),M_minus_C=cells[2]-cells[1])
    overall=scores['M']-scores['C']
    gain=rows['gain']['M_minus_C']
    close(overall,sum(x['M_minus_C'] for x in rows.values()))
    close(scores['O']-scores['B'],rows['gain']['mass']-rows['loss']['mass'])
    paths={name:directions(knots) for name,knots in curves.items()}
    for name,target in [('all',overall),('gain',gain)]:
        last=0.;vals=[]
        for t,x,_ in paths[name]['upper_endpoint_value_sign']:
            vals.append((t-last)*x)
            last=t
        close(math.fsum(vals),target)
    return dict(grades=scores,overall=overall,on_gains=gain,elsewhere=overall-gain,
                strata=rows,thresholds=paths)


def close(x,y):
    if not math.isclose(x,y,rel_tol=1.e-12,abs_tol=1.e-12):raise ArithmeticError((x,y))


def audit(rows):
    keys,n,points=match(rows)
    grids=[defaultdict(list) for k in keys]
    layers=[{k:defaultdict(F,{1.:F(0)}) for k in ('all','gain')} for width in keys]
    transition=defaultdict(list)
    entering=[];leaving=[];new=[];old=[]
    binary=True
    for weight,grades in points:
        for (b,m,c,o),pair in zip(grades,layers):
            binary=binary and all(v in (0.,1.) for v in (b,m,c,o))
            add(pair['all'],m,c,weight)
            add(pair['gain'],max(b,min(o,m)),max(b,min(o,c)),weight)
        for mass,states in segments(grades):
            v=mass*float(weight)
            tags=[];wins=[]
            for grid,(b,m,c,o) in zip(grids,states):
                grid[f'{b}{m}{c}{o}'].append(v)
                tags.append(2*m+c)
                wins.append(o>b)
            if len(keys)!=2:continue
            i,j=tags
            if all(wins):transition[i,j].append(v)
            elif wins[0]:
                old.append(v)
                leaving.append(-v*(states[0][1]-states[0][2]))
            elif wins[1]:
                new.append(v)
                entering.append(v*(states[1][1]-states[1][2]))
    panels=[summarize(x,y) for x,y in zip(grids,layers)]
    output=dict(groups=n,requests=len(points),weighting='equal groups, equal requests within each',
                binary=binary,widths=keys,levels=dict(zip(map(str,keys),panels)))
    if len(keys)==1:return output
    net=(0,-1,1,0)
    mat=[[math.fsum(transition[i,j]) for j in range(4)] for i in range(4)]
    common=math.fsum(sum(r) for r in mat)
    shared=math.fsum((net[j]-net[i])*mat[i][j] for i in range(4) for j in range(4))
    low,high=panels
    close(low['strata']['gain']['mass'],common+math.fsum(old))
    close(high['strata']['gain']['mass'],common+math.fsum(new))
    shift=high['on_gains']-low['on_gains']
    close(shift,shared+math.fsum(entering)+math.fsum(leaving))
    output['change']=dict(matrix_order=list(ISOLATED),matrix=mat,common=common,
        only_low=math.fsum(old),only_high=math.fsum(new),forward=mat[1][2],backward=mat[2][1],
        same_gains=shared,entering=math.fsum(entering),leaving=math.fsum(leaving),net=shift)
    return output


def summary(out):
    """Print fractions on the full input panel. Widths are always in ascending order."""
    print(f"{out['requests']} requests in {out['groups']} groups. "
          "Each group receives equal weight. All values are fractions of the panel.")
    print("  width        B        M        C        O      M-C     gain   on gain    outside")
    for w,v in out['levels'].items():
        vals=[v['grades'][h] for h in ARMS]+[v['overall'],v['strata']['gain']['mass'],
                                              v['on_gains'],v['elsewhere']]
        print(f"{w:>7}"+''.join(f'{x:9.4f}' for x in vals))
    if 'change' in out:
        c=out['change']
        print(f"Change on gains {c['net']:+.4f} = shared {c['same_gains']:+.4f}"
              f" + leaving ({c['leaving']:+.4f}) + entering ({c['entering']:+.4f})")
        print(f"On shared gains, C only to M only {c['forward']:.4f}, "
              f"M only to C only {c['backward']:.4f}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path,help='group,request,width,B,M,C,O')
    p.add_argument('--summary',action='store_true',help='show a compact table instead of JSON')
    args=p.parse_args()
    try:
        with args.csv.open(encoding='utf-8-sig',newline='') as f:out=audit(read_csv(f))
    except (OSError,ValueError,csv.Error) as err:p.error(str(err))
    if args.summary:return summary(out)
    json.dump(out,sys.stdout,indent=2,allow_nan=False)
    print()


if __name__=='__main__':main()
