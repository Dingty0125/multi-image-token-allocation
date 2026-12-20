"""Count recoveries after applying offsets to different query roles. Standard library only."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import sys
from recovery_audit import HEADER
import gzip
import json
import zlib
import photo_choices

DATA=Path(__file__).resolve().parent/"data"
MODES="PVDQ"


def selected(cells,side):
    """Return B,O followed by M,C for P,V,D,Q in that order."""
    assert type(side) is int and side in (0,1)
    assert len(cells)==22 and cells[16:19]==cells[19:]
    assert all(type(v) is int and v in (0,1) for v in cells)
    # The three diagonal rows favor the right image, neither, or the left.
    right,b,left=cells[16:19]
    o=right if side else left
    out=[b,o]
    for start in range(0,16,4):
        m0,c0,m1,c1=cells[start:start+4]
        out.extend((m1,c1) if side else (m0,c0))
    return out


def count(rows):
    # One request can contribute only one gain to the denominator shared by the modes.
    gains=[a[2:] for a in rows if a[:2]==[0,1]]
    summary={}
    for start,mode in enumerate(MODES):
        m=sum(a[2*start] for a in gains)
        c=sum(a[2*start+1] for a in gains)
        summary[mode]=[m,c,m-c,100*(m-c)/len(rows)]
    joint=Counter()
    for a in gains:
        # 0 neither, 1 C only, 2 M only, 3 both
        key="".join(str(2*a[i]+a[i+1]) for i in (0,2,4,6))
        joint[key]+=1
    return dict(gain=len(gains),modes=summary,joint=dict(sorted(joint.items())))


def panels(root):
    # Construct both panels' choices in isolation, before opening either score file.
    choices=photo_choices.validate(root/"photo_match",decisions=True)
    for name,source,n,m in (("qrseen7","prior",136,8),("qrnew7","single",157,4)):
        path=root/"prefix_roles"/(name+".json.gz")
        packet=json.loads(gzip.decompress(path.read_bytes()))
        assert packet["name"]==name and packet["blocks"]==n and packet["exchange"]=="all"
        rows=packet["examples"]
        assert len(rows)==n*m
        a=[];b=[]
        for i,(r,side) in enumerate(zip(rows,choices[source],strict=True)):
            block,offset=divmod(i,m)
            display,iteration=divmod(offset,m//2)
            assert (r["group"],r["display"],r["iteration"])==(block,display,iteration)
            assert r["slot"]==side
            a.append(selected(r["primary"]["score"],side))
            b.append(selected(r["exchange"]["score"],side))
        yield name,n,a,b


def export(root,panel,mode,exchange=False):
    if panel not in ("familiar","single") or mode not in tuple(MODES):
        raise ValueError("choose familiar or single and one of P V D Q")
    desired="qrseen7" if panel=="familiar" else "qrnew7"
    j=2+2*MODES.index(mode)
    for name,n,a,b in tuple(panels(root)):
        if name!=desired:continue
        group_size=len(a)//n
        for i,row in enumerate(b if exchange else a):
            yield (str(i//group_size),name+"-"+str(i),288,row[0],row[j],row[j+1],row[1])
        return
    raise ValueError("panel missing")


def compute(root=DATA):
    output={}
    for name,n,a,b in panels(root):
        output[name]=dict(requests=len(a),pairs=n,changed=sum(x!=y for x,y in zip(a,b,strict=True)),
                          primary=count(a),exchange=count(b))
    return output


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--json",action="store_true")
    group.add_argument("--export",nargs=2,metavar=("PANEL","MASK"))
    parser.add_argument("--exchange",action="store_true")
    args=parser.parse_args()
    if args.export:
        try:
            rows=list(export(args.data,*args.export,args.exchange))
        except zlib.error:
            parser.error("invalid compressed data in archive")
        except (AssertionError,ValueError,OSError,EOFError,KeyError,TypeError,IndexError) as error:
            parser.error(str(error) or "invalid export data")
        writer=csv.writer(sys.stdout,lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
        sys.exit(0)
    if args.exchange:parser.error("--exchange requires --export")
    results=compute(args.data)
    if args.json:print(json.dumps(results,sort_keys=True))
    else:
        for name,label in (("qrseen7","Familiar"),("qrnew7","Single")):
            y=results[name]
            print(f"\n{label}  {y['pairs']} pairs  {y['requests']} requests")
            for tag in (("primary","exchange") if y["changed"] else ("primary",)):
                n=y[tag]["gain"]
                print(f"{tag}  {n} gain"+("" if n==1 else "s"))
                print("Mask       M       C     M-C    H (points)")
                for k,(m,c,d,h) in y[tag]["modes"].items():
                    print(f"{k:<4}{m:8d}{c:8d}{d:+8d}{h:+12.2f}")
            print(f"{y['changed']} requests with at least one changed selected grade on exchange")
        print("\nFor the 16 simultaneous intervals and the flag check, follow PREFIX_ROLES.md.")
