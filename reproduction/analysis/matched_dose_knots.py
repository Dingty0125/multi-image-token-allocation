"""Check bracket, dilution and endpoint counts independently of the estimator."""
from collections import Counter
from pathlib import Path
from fractions import Fraction
import argparse, gzip, json


def audit(records, summary):
    assert len(records)==4220
    result={}
    partitions={"familiar":(0,136),"single":(136,293),"two":(293,519),"U":(519,693),"evaluation":(136,693)}
    for label,(low,high) in partitions.items():
        groups={"all_shifts":[], "E_shifts":[]}
        for x in records:
            if not low<=x["group"]<high:
                continue
            scores=x["preview"]
            which=scores.index((max if x["iteration"]%2==0 else min)(scores))
            assert which==x["slot"]
            d,u,_,b,_,c=x["dose"][which]
            target=min(d,c)
            groups["all_shifts"].append((d,u,b,c,target))
            if x["primary"]["score"][0 if which else 8] < x["primary"]["score"][10 if which else 16]:
                groups["E_shifts"].append(groups["all_shifts"][-1])
        result[label]={}
        for name,rows in groups.items():
            r=summary["panels"][label][name]
            result[label][name]=len(rows)
            if not rows:
                assert r is None
                continue
            bins=Counter()
            exact=det=partial=clipped=diluted=0
            peak=[0,0,0]
            totals=[0,0]
            for d,a,b,c,k in rows:
                if k==0:
                    window="zero"
                    left=right=w=0
                elif k<=a:
                    window="O:U"
                    left,right=0,a
                elif k<=b:
                    window="U:U4"
                    left,right=a,b
                else:
                    window="U4:U36"
                    left,right=b,c
                bins[window]+=1
                full=16777216
                if k:
                    w=full-round(Fraction((right-k)*full,right-left))
                keep=full-round(Fraction((d-k)*full,d)) if k else 0
                m=keep*d
                u=w*right+(full-w)*left
                totals[0]+=m
                totals[1]+=u
                for i,error in enumerate((m-full*k,u-full*k,u-m)):
                    peak[i]=max(peak[i],abs(error))
                assert max(peak)<=100000*full
                exact+=int(k>0 and k in (a,b,c))
                det+=int(w in (0,full))
                clipped+=int(d>k)
                partial+=int(0<keep<full)
                diluted+=int(keep<full)
            assert dict(bins)==r["brackets"] and bins["zero"]==r["zero"]
            assert (exact,det)==(r["exact_boost_knot"],r["deterministic_boost"])
            assert (clipped,partial,diluted)==(r["clipped_D"],r["partial_D"],r["diluted_D"])
            assert peak==r["max_abs_errors"] and totals==r["weighted_sums"]
            assert r["weight_den"]==len(rows)*16777216
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("result",type=Path)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    records=json.loads(gzip.decompress(args.source.read_bytes()))["examples"]
    print(json.dumps(audit(records,json.loads(args.result.read_bytes())),sort_keys=True,indent=2))


if __name__=="__main__":
    main()
