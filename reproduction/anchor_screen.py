"""Select extra grades needed for signed recoveries, with equal group weights.

Give P and Q single-width CSVs in that order. All commands are offline.
The fixed mode requests two different anchor readings. Use fixed-101 or
fixed-010 to evaluate one profile at a time. Reverse modes use
only the ordinary joint allocation in the opposite direction. See ANCHOR_SCREEN.md.
"""
import argparse
from decimal import Decimal, InvalidOperation
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
import json

from role_compare import grid, grade, from_paths, convert

# The contrast labels record the source masks of M and C respectively.
FIXED={"fixed":("QP","PQ"),"fixed-101":("QP",),"fixed-010":("PQ",)}
MODES={**FIXED, "reverse":("PP","QQ","QP","PQ"),
       "reverse-same":("PP","QQ"), "reverse-crossed":("QP","PQ")}
READ={"QP":"101","PQ":"010"}
VERSION="anchor-screen-1"


@dataclass(frozen=True)
class Item:
    group:str
    request:str
    weight:F
    width:int
    b:F
    o:F
    mp:F
    cp:F
    mq:F
    cq:F

    def controls(self,label):
        return (self.mp if label[0]=="P" else self.mq,
                self.cp if label[1]=="P" else self.cq)

    def full_range(self,mode,label):
        # Union of eligible intervals over every possible missing grade.
        if mode in FIXED:
            return (self.b,F(1)) if label=="QP" else (F(0),self.o)
        return self.b,self.o


DECIMAL=re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def checked_grade(x,record):
    """Keep decimal syntax strict and request IDs independent of number conversion."""
    if type(x) not in (str,float,int,Decimal) or not DECIMAL.fullmatch(str(x)):
        raise ValueError(f"expected a decimal score in row {record}")
    return grade(x,record)


def checked_grid(rows):
    rows=list(rows)
    result=grid(rows)
    for i,row in enumerate(rows,1):
        for v in row[3:]:checked_grade(v,i)
    return result


def decode_packet(source):
    try:
        return json.load(source,object_pairs_hook=unique,parse_float=Decimal)
    except InvalidOperation as e:
        raise ValueError("invalid JSON number") from e


def linked(first,second):
    """Collect the six measured grades, with exact weights in points."""
    k,x=checked_grid(first)
    h,y=checked_grid(second)
    if k!=h:raise ValueError("width changed")
    if x.keys()!=y.keys():raise ValueError("request identifiers changed")
    sizes=Counter(g for g,_ in x.values())
    entries=[]
    for uid,(g,(b,mp,cp,o)) in x.items():
        other,(b2,mq,cq,o2)=y[uid]
        if g!=other:raise ValueError("group changed")
        if b!=b2 or o!=o2:raise ValueError("baseline or joint grade changed")
        entries.append(Item(g,uid,F(100,len(sizes)*sizes[g]),k,b,o,mp,cp,mq,cq))
    if not entries:raise ValueError("empty panel")
    return tuple(entries)


def demand(rows,mode):
    """Return each relevant (record, read) pair only once."""
    if mode not in MODES:raise ValueError("unknown mode")
    jobs=[]
    for row in rows:
        for label in MODES[mode]:
            left,right=row.full_range(mode,label)
            u,v=sorted(row.controls(label))
            if min(right,v)>max(left,u):
                jobs.append((row.request,READ[label] if mode in FIXED else "opposite"))
                if mode not in FIXED:break
    return tuple(jobs)


def value(left,right,m,c):
    """Signed threshold length on (left,right]."""
    return max(0,min(right,m)-left)-max(0,min(right,c)-left)


def evaluate(rows,mode,lookup):
    """Ask only for active grades. Return signed contributions in points."""
    if mode not in MODES:raise ValueError("unknown mode")
    totals={label:F(0) for label in MODES[mode]}
    seen=0
    for row in rows:
        answers={}
        for key,read in demand((row,),mode):
            v=lookup(key,read)
            score=v if isinstance(v,F) else checked_grade(v,seen+1)
            if not 0<=score<=1:raise ValueError("grade outside [0,1]")
            answers[read]=score
            seen+=1
        for label in totals:
            left,right=row.b,row.o
            if mode not in FIXED:
                left=max(left,answers.get("opposite",0))
            elif label=="QP":
                right=answers.get("101",0)
            else:
                left=answers.get("010",1)
            totals[label]+=row.weight*value(left,right,*row.controls(label))
    return dict(mode=mode,rows=len(rows),queried=seen,points=totals)


def fingerprint(rows,mode):
    # Bind the manifest to a mode and a set of aligned scores, independent of row order.
    h=sha256((VERSION+" "+mode+"\n").encode())
    for r in sorted(rows,key=lambda t:t.request):
        row=[r.request,r.group,r.width,*map(str,(r.b,r.o,r.mp,r.cp,r.mq,r.cq))]
        h.update((json.dumps(row,ensure_ascii=True,separators=(",",":"))+"\n").encode())
    return h.hexdigest()


def template(rows,mode):
    jobs=demand(rows,mode)
    return dict(format=VERSION,mode=mode,input_sha256=fingerprint(rows,mode),
                width=rows[0].width,records=len(rows),queries=[
                    dict(request=k,read=read,grade=None) for k,read in jobs])


def filled(rows,mode,packet):
    reference=template(rows,mode)
    if not isinstance(packet,dict) or packet.keys()!=reference.keys():
        raise ValueError("unexpected manifest fields")
    for key,v in reference.items():
        if key!="queries" and (type(packet[key])!=type(v) or packet[key]!=v):
            raise ValueError("manifest mismatch for "+key)
    need={(q["request"],q["read"]) for q in reference["queries"]}
    data={}
    if not isinstance(packet["queries"],list):raise ValueError("expected a list of queries")
    for q in packet["queries"]:
        if not isinstance(q,dict) or set(q)!={"request","read","grade"}:
            raise ValueError("unexpected query fields")
        pair=q["request"],q["read"]
        if not all(isinstance(x,str) for x in pair) or pair not in need:
            raise ValueError("unexpected or duplicate request and read")
        need.remove(pair)
        s=q["grade"]
        data[pair]=checked_grade(s,len(data)+1)
    if need:raise ValueError("a required grade is missing")
    return evaluate(rows,mode,lambda k,u:data[(k,u)])


def unique(items):
    result=dict(items)
    if len(result)!=len(items):raise ValueError("duplicate key in JSON")
    return result


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs=2,metavar="CSV",help="P and Q")
    parser.add_argument("--mode",choices=tuple(MODES),required=True)
    parser.add_argument("--filled",metavar="JSON",help="return exact screened sums from a filled manifest")
    parser.add_argument("--exact",action="store_true",help="emit fractions as strings")
    args=parser.parse_args()
    try:
        readings=linked(*from_paths(args.files))
        if args.filled is None:
            report=template(readings,args.mode)
        else:
            with open(args.filled,encoding="utf-8-sig") as f:
                data=decode_packet(f)
            report=filled(readings,args.mode,data)
        print(json.dumps(report,default=lambda x:convert(x,args.exact),indent=2,allow_nan=False))
    except (OSError,ValueError,OverflowError) as error:
        parser.error(str(error))
