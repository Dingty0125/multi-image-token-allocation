"""Recover the two eight-setting examples from packaged scores with no third-party imports."""
from collections import Counter
from pathlib import Path
import argparse
import json

import factor_choices
import factor_example
import hint_choices
from prompt_change import MASKS, compare
from switch_effects import full


def summary(rows, per_pair):
    grades=[]
    sizes=Counter()
    for g,_,k,weight,y in rows:
        assert k==288 and len(y)==8 and all(x in (0,1) for x in y)
        sizes[g]+=1
        grades.append(tuple(map(int,y)))
    assert sizes and set(sizes.values())=={per_pair}
    gains=[v for v in grades if v[7] and not v[0]]
    wins=[sum(v[j] for v in grades) for j in range(8)]
    saved=[sum(v[j] for v in gains) for j in range(8)]
    lost=sum(v[0] and not v[7] for v in grades)
    assert wins[7]-wins[0]==len(gains)-lost
    nets={mask:saved[m]-saved[c] for mask,(m,c) in MASKS.items()}
    assert nets["PP"]+nets["QQ"]==nets["PQ"]+nets["QP"]
    return dict(pairs=len(sizes),requests=len(grades),all=wins,saved=saved,
                gain=len(gains),loss=lost,**nets,D=nets["QQ"]-nets["PP"])


def anchor_change(rows):
    # Keep B and the two single-change controls, replace 111 with 101.
    def contrast(key):
        return sum(y[1]-y[4] for y in rows if not y[0] and y[key])
    old=[y for y in rows if not y[0] and y[7]]
    missing=[y for y in old if not y[5]]
    new=[y for y in rows if not y[0] and not y[7] and y[5]]
    assert contrast(5)-contrast(7)==sum(y[1]-y[4] for y in new)-sum(y[1]-y[4] for y in missing)
    return dict(net=sum(y[5]-y[7] for y in rows),dropped=len(missing),
                prefix_alone_fails=sum(1-y[2] for y in missing),entered=len(new),
                QP_old=contrast(7),QP_new=contrast(5))


def integers(z):
    if isinstance(z,dict):return {k:integers(x) for k,x in z.items()}
    if int(z)!=z:raise ValueError("expected integral sum")
    return int(z)


def compute(root):
    checks=[f.check(root) for f in (factor_choices,hint_choices)]
    layouts=[]
    prior=None
    for exchanged in (False,True):
        text=list(factor_example.readings(root,exchanged))
        base=list(full(factor_example.columns(text,"full")))
        words={w:list(full(hint_choices.readings(root,w,exchanged))) for w in "UNAX"}
        panel={"Two cues":base,**words}
        # Rows are already checked against group, order, cue and polarity.
        layout="exchange" if exchanged else "primary"
        align={w:[(g,q.replace("-"+layout+"-","-"),width,y) for g,q,width,_,y in r]
               for w,r in panel.items()}
        if prior is not None and prior!=align:
            raise ValueError("selected grades differ by layout")
        prior=align
        rows={"Two cues":summary(base,8),**{w:summary(r,4) for w,r in words.items()}}
        assert rows["Two cues"]["requests"]==checks[0]["checked"]==1808
        assert all(rows[w]["requests"]==checks[1]["checked"]==696 for w in words)
        anchors=anchor_change([y for _,y,_ in text])
        assert anchors["QP_old"]==rows["Two cues"]["QP"]
        mass=integers(compare(words["N"],words["A"])["mass"])
        for word,stage in (("N","before"),("A","after")):
            v=rows[word]
            for key,x in mass[stage].items():
                actual={"B":v["all"][0],"O":v["all"][7],**v}[key]
                assert actual==x
        layouts.append(dict(rows=rows,anchors=anchors,word=mass))
    if layouts[0]!=layouts[1]:
        raise ValueError("layout totals differ. Inspect the two batches separately.")
    return dict(choices=checks,**layouts[0])


def display(r):
    print("Qwen2.5-VL-7B, 288 sites. Counts. Selected grades agree across layouts.")
    for name,x in zip(("Two cues","One cue"),r["choices"],strict=True):
        print(f"{name:<10} {x['checked']} requests, {x['misses']} preview errors, {x['ties']} ties")
    print("\nSettings in order of counts, prefix weights and suffix weights")
    print("Panel     Set     "+"".join(f"{k:>7}" for k in factor_example.CELLS))
    for name,v in r["rows"].items():
        for field in ("all","saved"):
            print(f"{name:<10}{field:<8}"+"".join(f"{n:>7}" for n in v[field]))
    print("\nU original, N unknown, A predicted, X opposite. Direction fixed.")
    print("Saved counts only corrections from 000 to 111 in each row.")
    print("M minus C on those corrections. D = QQ minus PP.")
    print(f"{'Panel':<10}{'Gain':>6}"+"".join(f"{k:>7}" for k in ("Loss",*MASKS,"D")))
    for name,v in r["rows"].items():
        print(f"{name:<10}{v['gain']:>6}{v['loss']:>7}"+
              "".join(f"{v[k]:>+7}" for k in (*MASKS,"D")))
    a=r["anchors"]
    print(f"\nTwo cues, 111 to 101. Net {a['net']:+d}, {a['dropped']} corrections lost, {a['entered']} added.")
    print(f"QP on old gains {a['QP_old']:+d}, on new gains {a['QP_new']:+d}.")
    c=r["word"]["change"]
    print(f"One cue, N to A. B {c['B']:+d}, O minus B {c['advantage']:+d}, D {c['D']:+d}.")
    for key in ("kept","arrivals","departures"):
        part=r["word"]["parts"][key]
        print(f"{key:<12}{part['size']:>4} corrections, contribution to change in D {part['change']:+d}")
    print("Point estimates only. See the paper for simultaneous intervals and sensitivity.")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json",action="store_true")
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent/"data")
    args=p.parse_args()
    report=compute(args.root)
    if args.json:print(json.dumps(report,sort_keys=True,allow_nan=False))
    else:display(report)
