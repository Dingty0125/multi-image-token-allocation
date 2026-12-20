"""Trace the abstract, opening example and conclusions to the local data and PDF exhibits."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import gzip
import json
import math
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
CHECK=ROOT/"checks"
DATA=ROOT/"reproduction"/"data"
INPUT=ROOT/"figures"/"inputs"


def check(ok,name):
    if not ok:
        raise ValueError(str(name))


def read(name):
    return json.loads((INPUT/(name+".json")).read_bytes())


def receipt(size):
    src=json.loads(gzip.decompress((DATA/"receipts"/("rktrain"+size+".json.gz")).read_bytes()))
    check(src["name"]=="rktrain"+size and src["groups"]==186 and len(src["examples"])==1488,size)
    check(src["columns"]==["B","M0","M1","C0","C1","O0","O1"],"columns")
    check(src["rates"]==["n1","n2","n3","n4","f1","f2","f3"],"width order")
    for i,r in enumerate(src["examples"]):
        check(r["group"]==i//8 and r["display"]==i%8//4 and r["prompt"]==i%4 and
              r["slot"] in (0,1) and len(r["score"])==49,(size,i))
    return src["examples"]


def arms(row,rate):
    p=row["slot"]
    return tuple(row["score"][rate*7+i] for i in (0,1+p,3+p,5+p))


def label(row):
    b,m,c,o=row
    return 2*m+c if o>b else None


def auxiliary(path):
    text=path.read_text()
    labels={}
    for name,value,page in re.findall(r"\\newlabel\{((?:tab|fig|sec|eq):[a-zA-Z0-9._-]+)\}\{\{([^{}]+)\}\{([0-9]+)\}",text):
        check(name not in labels,name)
        labels[name]=[value,int(page)]
    return labels


def witnesses(rows):
    def pairs(rows):
        return [Counter((row[i],row[j]) for row in rows) for i,j in combinations(range(4),2)]
    def groups(rows):
        for i in range(0,1488,8):
            g=rows[i:i+8]
            yield tuple(map(sum,zip(*g))),sorted((b,o) for b,m,c,o in g)
    raw=read("certificate")
    net=[]
    for row in raw["rows"]:
        # The appendix stores group multisets in B,O,M,C bit order.
        records=[]
        for block in row["codes"]:
            check(len(block)==8,"certificate")
            for c in block:
                b,o,m,d=map(int,f"{int(c,16):04b}")
                records.append((b,m,d,o))
        check(len(records)==1488 and pairs(rows)==pairs(records),"two-way tables")
        check(list(groups(rows))==list(groups(records)),"group totals and B/O slots")
        counts=Counter(label(x) for x in records)
        check(row["cells"]==[counts[i] for i in range(4)],"witness cells")
        net.append(counts[2]-counts[1])
        check(net[-1]==row["net"],"witness sign")
    return net


def opposite(x,y,add):
    def accepts(z, condition, field, forced, tie):
        return all(z[field][i]==v and (not forced or not (z["cap"][i] or z[tie][i]))
                   for i,v in condition.items())

    def original(z,low,flipped):
        p=z["slot"]
        cond={}
        for i,j in ((7*low,0),(21,1)):
            cond.update({i:0,i+1+p:j,i+3+p:1-j,i+5+p:1})
            if flipped:
                cond.update({i+k-p:0 for k in (2,4,6)})
        check(len(cond)==(14 if flipped else 8),"first call count")
        return cond

    def repeat(cols,z,low,menu):
        p=z["slot"]
        cond={}
        for name,win,lose in ((low,"C","M"),("n4","M","C")):
            def idx(a,d=p,m=14):
                return cols.index(f"{name}.{a}{m}.{d}")
            cond.update({cols.index(name+".B"):0,idx("O"):1,idx(win):1,idx(lose):0})
            if menu in ("nine","full"):
                cond.update({idx(lose,d,m):0 for d in (0,1) for m in (10,12,14,15)})
            if menu in ("seven","full"):
                cond.update({idx(a,1-p,m):0 for a in "MCO"
                             for m in ((14,) if menu=="seven" else (10,12,14,15))})
        check(len(cond)=={"nine":22,"seven":14,"full":38}[menu],"repeat call count")
        return cond

    gains=read("reversed-gains")
    a=gains["score"]["levels"]["rktrain7.n4"]["all"]["counts"]
    kept=Counter(label(arms(z,3)) for z in x if not any(z["score"][21+k-z["slot"]] for k in (2,4,6)))
    check((sum(kept[i] for i in range(4)),kept[2],kept[1])==
          (a["gain"],a["M_only"],a["C_only"])==(156,36,55),"opposite high")
    original_ids={}
    for field in ("score","exact"):
        hit=original_ids[field]={i for i,z in enumerate(y) if accepts(z,original(z,4,True),field,False,"tie")}
        path=gains[field]["paths"]["rktrain3.fixed"]["all"]
        check(len(hit)==path["counts"]["forward"]==54 and
              len({y[i]["group"] for i in hit})==path["support"]["forward"],field)
    check(len(original_ids["score"]&original_ids["exact"])==44 and
          len({y[i]["group"] for i in original_ids["score"]})==37,"grading overlap")
    add("Receipt switches","Failure of all opposite 7 to 1 actions at both widths",
        "54 of the 55 forward switches remain on 37 pairs. String grading also gives 54, sharing 44. On 7B at 384 sites, 156 gains remain with 36 M only and 55 C only.",
        "sec:opposed tab:reversed-receipts","reversed-gains.json, rktrain3.fixed and rktrain7.n4, all. In each original row require zeros at 2, 4 and 6 minus slot within the relevant width.")

    menu=read("reversed-menus")
    old=read("matched-controls")
    nine=[]
    for size,rows in (("3",y),("7",x)):
        r=json.loads(gzip.decompress((DATA/"strength"/("skytrain"+size+".json.gz")).read_bytes()))
        second=r["examples"]
        check(len(second)==len(rows) and all(all(z[k]==v[k] for k in ("group","display","prompt","slot"))
              for z,v in zip(rows,second)),"repeat alignment")
        for total,low,rate in (("fixed","f1",4),("native","n1",0)):
            for name,flag in (("nine",True),("seven",False),("seven",True),("full",False),("full",True)):
                ids={}
                for field in ("score","exact"):
                    ids[field]={i for i,z in enumerate(rows)
                        if accepts(z,original(z,rate,name!="nine"),field,flag,"tie")
                        and accepts(second[i],repeat(r["columns"],z,low,name),field,flag,"any_tie")}
                    if name=="nine":
                        val=old["rows"][size][field]["9"]["forced"]["switches"][total]
                        check(val["matched_forward"]["n"]==len(ids[field]),"matched nine")
                both=sorted(ids["score"]&ids["exact"])
                if name=="nine":
                    nine.extend((size,total,i) for i in both)
                    continue
                z=menu[size][total]["forward"]["both"]["matched."+name]["forced" if flag else "observed"]
                check((len(both),len({rows[i]["group"] for i in both}))==(z["n"],z["pairs"]),"matched")
                if size=="3" and total=="fixed":
                    check(len(both)=={("seven",False):41,("seven",True):24,
                                      ("full",False):5,("full",True):1}[name,flag],"both rules")
                    if name=="full" and flag:
                        check(both==[1257],"full identity")
    check(nine==[("3","fixed",1257),("7","native",1061)],"nine before response screens")
    add("Supplement","Linked forward switches under both grades and both executions",
        "Two forced cases pass the nine-choice grade test before response screens. For 3B fixed, Seven gives 41 and Full gives 5, with 24 and 1 forced. The last uses 14 + 38 calls.",
        "tab:opponents tab:reversed-menus tab:menu-answers","matched-controls.json and reversed-menus.json. Match rows to data/strength/skytrain{3,7}.json.gz. Check first-step ties in I, any-step ties in II and caps in both. Row 1061 passes the 7B native nine-choice grade test only before the two-response criterion.")


def grid(add):
    src=json.loads(gzip.decompress((DATA/"receipts/dense-case.json.gz").read_bytes()))
    check((src["ordinal"],src["slot"],src["group"])==(1257,1,157),"selected example")
    check(src["columns"]=="r s amount string category text tokens length cap first tie".split(),"axes")
    for grade in (2,3):
        flagged=[]
        for layout in ("singleton","nine"):
            z=src["runs"][layout]
            lo={(a,b):row for row in z["96"] for a,b in [row[:2]]}
            hi={(a,b):row for row in z["384"] for a,b in [row[:2]]}
            check(len(lo)==len(z["96"])==481 and len(hi)==len(z["384"])==769,"distinct readings")
            for k,data,want in ((96,lo,(0,0,1,1)),(384,hi,(0,1,0,1))):
                columns=((k//2,192),(k//2,336),(7*k//8,192),(7*k//8,336))
                check(tuple(data[v][grade] for v in columns)==want,"fixed seven-to-one switch")
            hits=[r for r in range(1,384) if hi[r,192][grade]]
            check(hits==list(range(371,384)) and min(hits)>360,"new high solutions")
            check(all(not hi[r,192][8] and not hi[r,192][10] for r in hits),"clear site solutions")
            check(not any(lo[48,s][grade] for s in range(385)),"weight solution")
            flagged.append({s for s in range(385) if lo[48,s][8] or lo[48,s][10]})
        check(flagged==[{378,379,380,384},{382,383,384}],"flagged assignments")
        check(flagged[0]&flagged[1]=={384},"common possible suppression only")
    add("Opening example and choice of competitor","What changes when the nine settings are expanded?",
        "Both layouts recover the answer at 371 through 383 of 384 sites with equal sums. No positive integer split of the sums at 96 sites can succeed in both layouts under the stated flag rule.",
        "sec:integer tab:integer","data/receipts/dense-case.json.gz, runs.singleton and runs.nine. Check (r,192) at K=384 and (48,s) at K=96. The only common potentially successful assignment at K=96 on this weight axis is s=384, which suppresses the other side. One question selected after grading.")


def evidence(labels):
    records=[]
    def add(section,claim,value,locations,pointers):
        refs=[]
        for label in locations.split():
            number,page=labels[label]
            kind={"sec":"Section","tab":"Table","fig":"Figure","eq":"Equation"}[label.split(":")[0]]
            refs.append(f"{kind} {number} (p. {page})")
        records.append([section,claim,value,", ".join(refs),pointers])

    x=receipt("7")
    full=[arms(z,3) for z in x]
    check(tuple(map(sum,zip(*full)))==(879,958,815,994),"joint totals")
    counts=Counter(label(v) for v in full)
    check([counts[i] for i in range(4)]==[46,67,47,23],"joint gains")
    check(sum(b+o-m-c for b,m,c,o in full if o>b)==23 and
          sum(m-c for b,m,c,o in full if o>b)==-20,"interaction versus difference")
    add("Controls","On binary gains, which sign distinguishes C alone from M alone?",
        "The restricted factorial interaction sums to 46 − 23 = +23. The restricted signed difference sums to 47 − 67 = −20.",
        "tab:completion sec:controls","data/receipts/rktrain7.json.gz, n4. On B=0 and O=1 sum 1−M−C and M−C separately.")
    native_evidence(add)
    order_evidence(add)
    role_witness(add)
    display_evidence(add)
    vote_evidence(add)
    competing_evidence(add)
    page_evidence(add)
    period_evidence(add)
    photo_followup(add)
    complementary_evidence(add)
    movement_evidence(add)
    paired_sensitivity(add)
    role_comparison(add)
    prefix_pairing_evidence(add)
    anchor_screen_evidence(add)
    factor_evidence(add)
    hint_evidence(add)
    agreement_evidence(add)
    target_evidence(add)
    resampling_evidence(add)
    erasure_evidence(add)
    transfer_evidence(add)
    pool_evidence(add)
    complete_evidence(add)
    neutral_evidence(add)
    measured_evidence(add)
    net=witnesses(full)
    m=read("success-margins")["7.score.original.n4"]
    check(net==[-55,-20,24] and m["combined"]["witness"]==m["combined"]["outer"]==net[::2],"witness range")
    check(m["overall"]==143 and m["observed"]["net"]==-20,"comparator")
    limits=read("recovery-groups")["score"]["terms"]["7.original.n4.gains"]
    check(limits["net"]==-20 and [round(limits[k]*100,2) for k in ("low","high")]==[-3.54,.85],"uncertainty")
    add("Abstract and introduction","Which image gets more weight or more sites?",
        "Two images. Four reads include two isolated interventions.",
        "fig:control sec:controls",
        "RATES.md and RECEIPTS.md. Use B,M,C,O in each selected four-arm row. M changes totals on the same sites. C changes sites at equal image totals.")
    add("Receipt comparison","Observed 7B overall lead at 384 sites",
        "186 pairs × 8 requests = 1,488. M 958 minus C 815 gives +143.",
        "sec:receipt-main sec:signs","data/receipts/rktrain7.json.gz, score, n4. With offset 21 select B and columns 1, 3 and 5 plus slot. Compare success-margins.json, 7.score.original.n4.overall.")
    add("Receipt comparison","Which read also succeeds on the observed gains?",
        "183 gains. M 70 minus C 90 gives −20. Both 23, neither 46.",
        "sec:receipt-main tab:completion","Same rows. Select B=0,O=1. Subtract C only from M only. Check success-margins.json, 7.score.original.n4.observed.")
    add("Receipt comparison","Nominal simultaneous limits on the full-panel recovery contrast",
        "−1.34 points, limits [−3.54, 0.85] include zero.",
        "sec:recovery tab:receipt-levels","recovery-groups.json, score.terms.7.original.n4.gains, mean, low, high in fractions. The receipt family has 72 terms.")
    add("Pairwise summaries","What the six pairwise tables miss",
        "All six, the four totals per group and the B,O records allow −55 through +24 at the extremes.",
        "tab:completion tab:witness tab:margins","success-margins.json, 7.score.original.n4.combined. Decode all three certificate.json rows and verify six marginals plus every group and B,O slot. These are binary completions.")
    kept=[v for z,v in zip(x,full) if z["slot"]==z["annotated"]]
    check((len(kept),sum(m-c for b,m,c,o in kept),sum(o>b for b,m,c,o in kept),
           sum((m-c)*(o>b) for b,m,c,o in kept))==(1472,140,183,-20),"omit preview errors")
    add("Selected 7B example","What if the 16 preview errors are omitted?",
        "1,472 requests remain with a lead of 140 overall. All 183 gains remain and the signed count is −20.",
        "sec:recovery","Only for this sensitivity check, drop rows where slot differs from annotated after generation. Neither prediction nor answer is recomputed.")
    y=receipt("3")
    opposite(x,y,add)
    repeat=read("recovered-answers")
    groups=read("recovery-groups")["score"]
    for r,rows,k,f in [("3",y,149,55),("7",x,64,10)]:
        a,b=zip(*[(label(arms(z,4)),label(arms(z,3))) for z in rows])
        seen=Counter((i,j) for i,j in zip(a,b) if i is not None and j is not None)
        check((sum(seen.values()),seen[1,2],seen[2,1])==(k,f,0),r)
        events=repeat[r]["score"]["fixed"]["original"]["events"]
        check((events["both_gain"]["observed"],events["g.forward"]["observed"],
               events["g.backward"]["observed"])==(k,f,0),"switch records")
        matrix=groups["partitions"][r+".original"]["fixed"]["matrix"]
        check([[seen[i,j] for j in range(4)] for i in range(4)]==matrix,"transitions")
    check(y[1257]["prompt"]==1 and y[1257]["slot"]==y[1257]["annotated"]==1 and
          arms(y[1257],4)==(0,0,1,1) and arms(y[1257],3)==(0,1,0,1),"opening")
    z=read("matched-controls")["example"]
    check(z["views"]["3"]["fixed"]["forward"]["rows"]==[1257],"opening link")
    check(z["sets"]["96M"]["other_id"]==z["sets"]["384C"]["other_id"]==9,"alternative identity")
    grid(add)
    add("Introduction","The selected question changes its successful intervention",
        "Low (B,M,C,O) = (0,0,1,1). High = (0,1,0,1). Same predicted receipt.",
        "tab:menu-answers sec:matched","data/receipts/rktrain3.json.gz, row 1257, zero based. Display 0, prompt 1, slot 1, f1 and n4. matched-controls.json, example.views.3.fixed.forward and example.sets. The response classes are local to each request.")
    add("Receipt switches","Common gains from 96 to 384 sites, fixed nominal total",
        "3B switches 55 of 149 from C alone to M alone, 7B switches 10 of 64. Neither has a reverse switch in the original parsed records.",
        "tab:switch tab:transitions","recovered-answers.json, 3 and 7, score.fixed.original.events. Compare both_gain, g.forward and g.backward to recovery-groups.json, score.partitions, fixed matrices.")
    ext=read("width-links")["score"]["rktrain3.fixed"]["signed"]
    check(ext["ranges"]["pooled"]==[-13,166] and ext["ranges"]["group"]==[7,100],"lost links")
    add("Introduction and conclusion","Matching across widths affects the answer",
        "Unlinked forward minus reverse spans [−13,166] pooled and [7,100] by pair.",
        "tab:links","width-links.json, score.rktrain3.fixed.signed.ranges. Forward and reverse can differ even for the same endpoint histograms.")

    d=read("recovery-across")["score"]["change"]["terms"]
    curves=read("gain-ratios")["score"]["paths"]
    check(len(d)==len(curves)==16,"coverage")
    for name,curve in curves.items():
        lo="f1" if name.endswith("fixed") else "n1"
        a,b=[curve["levels"][q] for q in (lo,"n4")]
        high_minus_low=b["on_gains"]-a["on_gains"]
        m=d[name+".change"]
        check(math.isclose(m["estimate"],high_minus_low,abs_tol=1e-12) and m["low"]>0,name)
    add("Width comparison","Width trend with original saliency",
        "Positive default changes for 16 of 16 comparisons, with both levels on the same full denominator.",
        "fig:width tab:change","gain-ratios.json, score.paths, subtract f1 or n1 from n4 on_gains. Use recovery-across.json, score.change.terms for simultaneous limits.")
    v=read("recovery-across")["score"]["components"]["terms"]
    shared=v["kdeval3.fixed.shared"]["estimate"]
    churn=v["kdeval3.fixed.composition"]["estimate"]
    total=d["kdeval3.fixed.change"]["estimate"]
    check(math.isclose(shared+churn,total) and
          [round(a*100,2) for a in (shared,churn,total)]==[.42,7.81,8.23],"document shift")
    add("Width comparison","Same thresholds and changes in membership on two-page MP-DocVQA",
        "3B, fixed total. Of the 8.23-point shift toward weights, 0.42 is on common gain thresholds and 7.81 on thresholds gained at only one width.",
        "sec:width tab:change","recovery-across.json, score.components.terms, kdeval3.fixed.shared and kdeval3.fixed.composition, and score.change.terms, kdeval3.fixed.change. Multiply the estimates by 100.")
    splits=read("credit-turnover")
    for name,item in splits.items():
        p,mode,field=name.split(".")
        data=read("recovery-across")[field]
        terms=data["components"]["terms"]
        key=p+"."+mode
        change=data["change"]["terms"][key+".change"]["estimate"]
        values=item["estimate"]
        counts=item["counts"]
        check(sum(counts.values())==item["rows"]==834 and item["groups"]==173,name)
        for key2,ref in [("S","shared"),("E","composition")]:
            check(math.isclose(values[key2],terms[key+"."+ref]["estimate"],abs_tol=1e-11),name)
        once=values["low_only"]+values["high_only"]
        extra=values["overlap"]+values["disjoint"]
        check(math.isclose(values["E"],once+extra,abs_tol=1e-11) and
              math.isclose(values["twice"],values["S"]+extra,abs_tol=1e-11) and
              math.isclose(values["once"],once,abs_tol=1e-11) and
              math.isclose(change,once+values["twice"],abs_tol=1e-11) and once>change/2>0,name)
    example=splits["kdeval3.fixed.score"]
    check(len(splits)==8 and [example["counts"][t] for t in ("low_only","high_only","disjoint","overlap")]==
          [221,94,9,19] and [round(100*example["estimate"][t],2) for t in
          ("once","twice","low_only","high_only","disjoint","overlap")]==[7.30,.93,12.17,-4.88,.31,.20],
          "document split by record")
    add("Width comparison","Which questions improved at only one endpoint?",
        "3B fixed ANLS. Gains at only one endpoint supply 7.30 of 8.23 points. 221 departures add 12.17 and 94 entrants subtract 4.88. Of 28 improving twice, 9 have disjoint gain intervals.",
        "tab:credit-turnover sec:credit","credit-turnover.json, kdeval3.fixed.score, counts and estimate. Compute before rounding. On both readers, both schedules and both scores the contribution from records improving once exceeds half the signed shift.")
    rec=read("rank-recovery")["score"]
    t=read("gain-turnover")["3.RR.fixed.score"]
    diff=rec["terms"]["3.RR-SS.fixed"]
    s=rec["points"]["3"]["SS"]["changes"]["fixed"]
    z=rec["points"]["3"]["RR"]["changes"]["fixed"]
    check((s["net"],z["net"],diff["numerator"])==(445,-290,-735),"matched changes")
    check(t["high"]["h"]==-370 and t["low"]["g"]==98 and t["forced"]==-272,"bound")
    check((t["common"],t["shared"],t["membership"],t["uncertain"]["forced"])==(37,34,-324,-12),"linked sign")
    inter=rec["intersections"]["3"]["RR-SS.fixed"]
    check(inter==dict(common=3,shared=-2,rest=-733,net=-735),"joint intersection")
    add("Ranking comparison","Change of ranking in the joint layout",
        "3B fixed, 1,488 parsed amounts. SS +445 and RR −290 signed units. RR includes +34 on the same gains and −324 on changing membership. Three requests improved at both widths under both rules and account for −2 of −735.",
        "fig:membership tab:rr-link tab:rr-change","rank-recovery.json, score.points.3, SS and RR, changes.fixed. Contrast in score.terms.3.RR-SS.fixed, overlap in score.intersections.3.RR-SS.fixed. This is a different execution from the original +448.")
    add("Membership comparison","Part of the membership term survives loss of request links",
        "At least 272 signed units toward C and 12 after freeing flags. The 37 common gains move toward M.",
        "tab:forced sec:membership","gain-turnover.json, 3.RR.fixed.score. Use high.h and low.g. Compare forced, uncertain.forced, shared and membership.")
    if "tab:release-sign" in labels:
        release(records,add)
    if "fig:prefix" in labels:
        from fractions import Fraction
        toy=read("example-prefix")
        first,second=toy["sites"]["U"],toy["sites"]["V"]
        for sample in (first,second):
            check(sum(bool(v) for v in sample["input"])==12,"example input count")
            check(sample["visible"].count("x")==3,"example hidden count")
            check(len([v for v in sample["visible"] if v not in ("","x")])==9,"example visible count")
        check(first["input"].count("1")==3 and second["input"].count("1")==0,"example extras")
        marker=Fraction(sum(int(v or "0") for v in first["input"]),12)
        check(Fraction(first["visible"][-1])==marker==Fraction(1,4),"last marker")
        check(Fraction(second["visible"][-1])==0,"second marker")
        expected=marker/(8+4+1)
        check(expected>Fraction(toy["threshold"])>0,"threshold separates")
        check(sorted(toy["question"])==["UU","UV","VU","VV","fresh","mask U","mask V"],"seven readings")
        for variant,end in toy["question"].items():
            check(Fraction(end)==(expected if variant.endswith("U") else 0),"exact reading "+variant)
        add("Prefix example","Identical visible sites need not yield identical answers in two scalar layers.",
            "The last marker gives 1/4 or 0. The question reaches 1/52 or 0, according to marker origin.",
            "fig:prefix sec:history","example-prefix.json, sites and question. Run reproduction/controls/history_example.py. This is an arithmetic example.")
    if "tab:history-effects" in labels:
        feature_evidence(labels,add)
    if "tab:reader-main" in labels:
        reader_evidence(add)
    if "tab:rematching" in labels:
        paired_evidence(add)
    return records


def native_evidence(add):
    """Reconstruct the cells from all four 288-site grids, in the physical slot order."""
    history=read("onset-history")
    check(history["K"]==history["T"]==288 and history["bootstrap"]["contrasts"]==24,"onset scope")
    check(history["rows"]=="full_prefix" and history["columns"]=="question_onward","onset order")
    extra=json.loads(gzip.decompress((DATA/"onset_history.json.gz").read_bytes()))
    names=("mheval3","mheval7","mceval3","mceval7")
    check(set(extra)==set(history["panels"])==set(names),"onset panels")
    diagonals=0
    for name,groups,misses in zip(names,(136,136,36,36),(86,58,8,4),strict=True):
        src=json.loads(gzip.decompress((DATA/"grids"/(name+".json.gz")).read_bytes()))
        row=history["panels"][name]
        check(src["name"]==name and src["groups"]==row["groups"]==groups,"own preview")
        check(len(src["examples"])==row["requests"]==8*groups and
              sum(x["slot"]!=x["annotated"] for x in src["examples"])==row["misses"]==misses,"panel size")
        both=[]
        for i,(a,b) in enumerate(zip(src["examples"],extra[name]["examples"],strict=True)):
            for item in (a,b):
                check((item["group"],item["display"],item["iteration"])==(i//8,i//4%2,i%4),"onset IDs")
            for d in (0,4,8):
                check(a["whole_prefix"][d]==a["score"][d] and b["whole_exact"][d]==a["exact"][d] and
                      b["whole_cap"][d]==a["cap"][d] and b["whole_tie"][d]==b["tie"][d],"diagonal grades and flags")
                diagonals+=1
            # Each grid is ordered by the first image's site count, then weight.
            slot=a["slot"]
            check(slot in (0,1),"fixed side")
            take=(4,5,7,8) if slot==0 else (4,3,1,0)
            vals=[tuple(bits[d] for d in take) for bits in
                  (a["whole_prefix"],a["score"],b["whole_exact"],a["exact"])]
            flagged=any(bits[d] for d in take for bits in (b["whole_cap"],a["cap"],b["whole_tie"],b["tie"]))
            both.append((vals,flagged))
        check(sum(f for v,f in both)==row["flagged_requests"],"paired flags")
        for j,rule in ((0,"default"),(2,"literal")):
            t=row[rule]
            mat=Counter()
            clear=Counter()
            allnet=[0,0]
            net=[0,0]
            for v,f in both:
                u,w=v[j:j+2]
                check(u[::3]==w[::3],"fixed endpoints")
                for idx,z in enumerate((u,w)):
                    allnet[idx]+=z[1]-z[2]
                    if z[0]<z[3]:net[idx]+=z[1]-z[2]
                if u[0]<u[3]:
                    m=(label(u),label(w))
                    mat[m]+=1
                    if not f:clear[m]+=1
            check([[mat[r,c] for c in range(4)] for r in range(4)]==t["matrix"],"paired onset table")
            check(sum(mat.values())==t["gains"] and sum(n for (r,c),n in mat.items() if r!=c)==t["changed"],"movement")
            check([mat[1,2],mat[2,1],clear[1,2],clear[2,1]]==
                  [t[k] for k in ("C_to_M","M_to_C","clear_C_to_M","clear_M_to_C")],"direct switches")
            for target,arr in (("overall",allnet),("strata",net)):
                x=t[target] if target=="overall" else t[target]["01"]
                check([x["full"],x["question"],x["change"]]==arr+[arr[1]-arr[0]],"onset stratum")
            for nm,value in zip(("H_full","H_question","delta_H"),net+[net[1]-net[0]],strict=True):
                check(t[nm]["numerator"]==value and abs(100*value/(8*groups)-t[nm]["point"])<1e-11,"onset scale")
    check(diagonals==8256,"onset diagonal count")
    s=history["panels"]["mheval7"]["default"]
    shown=read("display-one")
    wanted=[["All",1488,958,815,143],["Gains",183,70,90,-20]]
    check(shown["shown"]==wanted,"paired receipt examples")
    a=s["matrix"]
    totals=[]
    for counts in (list(map(sum,a)),list(map(sum,zip(*a)))):
        totals.append([sum(counts),counts[2]+counts[3],counts[1]+counts[3],counts[2]-counts[1]])
    check(totals==[[134,45,107,-62],[134,100,55,45]],"photo control successes")
    add("Earlier photo readings","On the identical 134 photo gains, how many answers does each control recover?",
        "At the visual prefix M recovers 45 and C recovers 107. At the question M recovers 100 and C recovers 55.",
        "sec:onset-native tab:onset-matrix","Sum rows or columns of onset-history.json, panels.mheval7.default.matrix. M takes M only and both. C takes C only and both. See also onset_example.py.")
    check([s[k] for k in ("gains","changed","C_to_M","M_to_C","clear_C_to_M","clear_M_to_C")]==
          [134,90,24,1,20,0],"7B photo switches")
    check(s["strata"]["01"]==dict(n=134,full=-62,question=45,change=107) and
          s["overall"]["change"]==243 and 2*(s["C_to_M"]-s["M_to_C"])==46,"7B photo change")
    check([[round(s[k][field],2) for field in ("low","high")] for k in ("H_full","H_question","delta_H")]==
          [[-8.84,-2.56],[1.19,7.08],[6.12,13.55]],"24-term family")
    check([s["bounds"][k] for k in ("H_full","H_question","delta_H","delta_H_independent")]==
          [[-75,-47],[31,53],[81,125],[78,128]],"7B sensitivity")
    add("Earlier photo readings","Start at the first visible visual key (P) or the first question token (Q)?",
        "7B on 1,088 photo requests. The same 134 gains. M minus C moves from −62 to +45 on gains, +9.83 points [6.12, 13.55] over all requests.",
        "tab:onset-native sec:onset-native","data/grids/mheval7.json.gz, whole_prefix and score. Choose B,M,C,O by the preview. See onset-history.json, panels.mheval7.default. Retrospective, 24 nominally simultaneous terms.")
    add("Onset","How much of the change comes from exclusive switches?",
        "90 gains move. 24 C to M and 1 M to C give 46 of +107. Other moves contribute 61. Rows outside the gains add 136 to the overall change.",
        "tab:onset-matrix","Same grid and slot. Restrict both sets of grades to B=0 and O=1. Cross M,C cells on the same request, then subtract the two signed counts.")
    mat=s["matrix"]
    col=[sum(q) for q in zip(*mat)]
    row=[sum(q) for q in mat]
    net=mat[1][2]-mat[2][1]
    low=row[1]+col[2]-sum(row)
    high=min(row[1],col[2])
    sharper=max(low,s["strata"]["01"]["change"]-s["changed"])
    check([low,sharper,net,high]==[4,17,23,65],"pooled switch bounds")
    add("Onset","One additional total on the 134 photo gains",
        "Pooled margins give limits of 4 and 65 for net forward switches. Keeping the 90 moves raises the minimum to 17. The observed net is 23.",
        "sec:onset-native tab:onset-matrix","onset-history.json, panels.mheval7.default.matrix. Use 73+65−134, 107−90 and min(73,65). Check the three extremal tables in onset_example.py, photo_bounds.")
    add("Onset","What changes if we keep the two gain histograms per pair?",
        "77 pairs. All integers from 21 to 25 remain possible even retaining 90 pooled moves. With movements per pair, only 23 and 24 remain.",
        "sec:onset-native tab:onset-matrix","data/grids/mheval7.json.gz and analysis.onset_release. Enumerate labelings of the Q outcomes on each pair's P slots and add attainable totals. See tests/test_onset_release.py.")
    add("Onset","Allow either grade on first-step ties and length caps",
        "20 clear forward and no clear reverse. Possible changes range from +81 to +125, or +78 to +128 with separate copies of B and O.",
        "tab:onset-native-flags","data/onset_history.json.gz with the grids. Recompute eligibility. See ONSET.md and rerun.onset_history for enumeration and resampling.")


def display_evidence(add):
    out=read("onset-displays")
    grid=json.loads(gzip.decompress((DATA/"grids"/"mheval7.json.gz").read_bytes()))
    raw={}
    by_side=[[0,0,0],[0,0,0]]
    for row in grid["examples"]:
        side=row["slot"]
        cols=[4+t*(1-2*side) for t in (0,1,3,4)]
        p,q=[tuple(row[key][i] for i in cols) for key in ("whole_prefix","score")]
        if p[0]>=p[3]:continue
        check(p[::3]==q[::3],"display order and onset")
        key=(row["group"],row["iteration"],row["display"])
        check(key not in raw,"unique question view")
        raw[key]=(p[1:3],q[1:3])
        by_side[side][0]+=1
        by_side[side][1]+=p[1]-p[2]
        by_side[side][2]+=q[1]-q[2]
    check(by_side==[[76,-43,26],[58,-19,19]],"favored side")
    twice=Counter()
    crossed=Counter()
    groups=set()
    forward=((0,1),(1,0))
    for (g,j,d),x in raw.items():
        if d or (g,j,1) not in raw:continue
        y=raw[g,j,1]
        groups.add(g)
        twice["both"]+=1
        joint=tuple(tuple(u*v for u,v in zip(a,b,strict=True)) for a,b in zip(x,y,strict=True))
        for idx,r in enumerate(joint):
            for item,b in enumerate(r):
                twice["PQ"[idx]+"MC"[item]]+=b
        twice["forward_displays"]+=int(x==forward)+int(y==forward)
        twice["twice"]+=int(x==y==forward)
        twice["and_switch"]+=int(joint==forward)
        switches=int(x==forward)+int(y==forward)
        crossed[joint==forward,switches]+=1
        if joint==forward and switches==0:
            check({x,y}=={((0,1),(1,1)),((1,1),(1,0))},"crossed successes")
    check(crossed==Counter({(True,0):1,(True,1):4,(False,0):16,(False,1):3}),"both-orders partition")
    z=out["mheval7"]["default"]
    check(len(raw)==134 and len(groups)==z["pairs"]==19 and
          len(raw)-2*twice["both"]==z["one"]==86,"paired prompts")
    check([twice[t] for t in ("both","PM","PC","QM","QC","forward_displays","twice","and_switch")]==
          [24,3,19,14,7,7,0,5],"paired controls")
    for k,v in twice.items():
        check(v==(z if k in z else z["counts"])[k],"paired display tally")
    check([z["limits"][k] for k in ("prefix","question","difference","and_switch")]==
          [[-17,-13],[6,9],[19,26],[4,6]],"paired display bounds")
    check(all(r["limits"][k]==[0,0] for t in out.values() for r in t.values()
              for k in ("twice","reverse_twice")),"switch in both orders")
    add("Onset","Restrict 7B photos to questions with a gain in both orders. Require each control to pass both.",
        "24 questions from 19 pairs. P gives M 3, C 19. Q gives M 14, C 7. Five switch under the conjunction, including one with no direct switch in either order. None makes the direct switch separately in each order.",
        "tab:onset-displays sec:onset-native","onset-displays.json. Match by group and iteration across displays in mheval7. M only under the conjunction permits a C success in one display. The signed counts range from −17 to −13 under P and +6 to +9 under Q when flags are free.")


def vote_evidence(add):
    """Rebuild the ten thresholds and the sharp intervals from anonymous counts."""
    counts=json.loads(gzip.decompress((DATA/"onset_votes.json.gz").read_bytes()))
    flags=json.loads(gzip.decompress((DATA/"onset_history.json.gz").read_bytes()))
    summary=read("onset-votes")
    names=["gain","P","Q","change"]
    check(set(counts)==set(summary)=={"mheval3","mheval7"},"vote panels")
    for key,panels in summary.items():
        rows=counts[key]["examples"]
        grid=json.loads(gzip.decompress((DATA/"grids"/(key+".json.gz")).read_bytes()))
        check(flags[key]["grid_sha256"]==counts[key]["grid_sha256"],"linked votes")
        local={t:{} for t in ("panel","pair","target","request")}
        for mask,kind,n in ((None,"all",1088),(1,"disjoint",592),(0,"overlap",496)):
            current=panels[kind]
            check(current["n"]==n,"vote size")
            # For a fixed binary cutoff the signal equals a product of the gain and
            # a signed label. The endpoints are independent of the control grades.
            levels=[]
            intervals=[]
            for k in range(1,11):
                totals=Counter()
                bounds={x:[0,0] for x in names}
                for y,f,v in zip(grid["examples"],flags[key]["examples"],rows,strict=True):
                    if mask is not None and v["disjoint"]!=mask:continue
                    check(all(v[z]==f[z]==y[z] for z in ("group","display","iteration")),"vote ID")
                    idx=[4+(1-2*y["slot"])*j for j in (0,1,3,4)]
                    terms=[]
                    for field,tie,z,cap in (("P","whole_tie",f,"whole_cap"),("Q","tie",y,"cap")):
                        col=[]
                        for j in idx:
                            t=int(v[field][j]>=k)
                            col.append((t,0,1) if f[tie][j] or z[cap][j] else (t,t,t))
                        terms.append(col)
                    b,m,c,o=terms[0]
                    b2,u,w,o2=terms[1]
                    check(b==b2 and o==o2,"vote anchors")
                    g=(1-b[0])*o[0]
                    l,h=(1-b[2])*o[1],(1-b[1])*o[2]
                    totals["n"]+=1
                    for name,t,i,j in (("gain",1,1,1),("P",m[0]-c[0],m[1]-c[2],m[2]-c[1]),
                                        ("Q",u[0]-w[0],u[1]-w[2],u[2]-w[1]),
                                        ("change",u[0]-w[0]-m[0]+c[0],u[1]-w[2]-m[2]+c[1],u[2]-w[1]-m[1]+c[2])):
                        totals[name]+=g*t
                        bounds[name][0]+=min(l*i,h*i)
                        bounds[name][1]+=max(l*j,h*j)
                        if mask is None:
                            pair=y["group"]
                            target=(pair,y["annotated"]^y["display"])
                            req=(pair,y["display"],y["iteration"])
                            for table,idx in zip(local.values(),(0,pair,target,req),strict=True):
                                if (idx,name) not in table:table[idx,name]=[[0]*10 for _ in range(3)]
                                row=table[idx,name]
                                row[0][k-1]+=g*t
                                row[1][k-1]+=min(l*i,h*i)
                                row[2][k-1]+=max(l*j,h*j)
                check(totals.pop("n")==n and dict(totals)==current["threshold"][k-1],"threshold")
                check(bounds==current["threshold_flags"][k-1],"vote threshold flags")
                levels.append(totals)
                intervals.append(bounds)
            for field in names:
                vals=[t[field] for t in levels]
                check(sum(vals)==current["fraction"][field] and
                      3*sum(vals[:3])+vals[3]==current["consensus"][field],"vote point rules")
                check([min(vals),max(vals)]==current["envelope"][field],"vote range")
                check([min(a[field][0] for a in intervals),max(a[field][1] for a in intervals)]==
                      current["free"][field],"free envelope")
        plans=read("onset-rules")[key]
        for (block,result),num in zip(local.items(),(1,136,272,1088),strict=True):
            check(len(result)==num*4,"rule groups")
            for name in names:
                rows=[r for (idx,t),r in result.items() if t==name]
                for rule,i,j in (("recorded",0,0),("free",1,2)):
                    limits=[sum(min(r[i]) for r in rows),sum(max(r[j]) for r in rows)]
                    check(limits==plans[rule][block][name],"local vote bound")
        for label in ("all","disjoint"):
            limits=panels[label]["free"]
            check(limits["P"][1]<0<limits["Q"][0],"vote ranking")
        check(panels["overlap"]["free"]["change"][0]>0,"overlapping answers")
    limits=[z["all"]["free"] for z in (summary["mheval3"],summary["mheval7"])]
    check([(v["P"][1],v["Q"][0]) for v in limits]==[(-3,38),(-27,17)],"worst vote rule")
    check(summary["mheval3"]["overlap"]["free"]["P"][1]==1 and
          summary["mheval7"]["overlap"]["free"]["Q"][0]==-1,"overlap exception")
    add("Answer sensitivity","Every common nondecreasing rule on the number of matching votes, fixing zero and ten at 0 and 1",
        "Both aggregate rankings reverse on the full panel and on the 74 disjoint pairs. Allowing flags on the full records gives P at most −27, Q at least +17 on 7B. The 3B bounds are −3 and +38.",
        "tab:onset-votes tab:onset-vote-limits sec:onset-votes","onset-votes.json and data/onset_votes.json.gz. Recompute the ten integer thresholds on each request. Take the extrema over thresholds. Units are credit before averaging. Fixed records only.")
    add("Onset","Which changes persist on the 62 pairs with overlapping answer sets?",
        "With the same vote and flag freedom both changes are positive. The 3B P value can reach +1 and 7B Q can reach −1.",
        "tab:onset-vote-limits","onset-votes.json, overlap.free. Keep both orders of every pair. Only ties at the first step or length caps are freed.")
    rules=read("onset-rules")
    loose=rules["mheval7"]["free"]["request"]
    check(loose["P"][1]==-19 and loose["Q"][0]==2 and loose["change"][0]==36,"7B local rule")
    check(rules["mheval3"]["recorded"]["pair"]["P"][1]==15 and
          rules["mheval3"]["free"]["request"]["change"][0]==27,"3B local rule")
    add("Onset","Allow each request its own vote rule, fixed across arms and starts",
        "With flagged answers free on 7B, P is at most −19, Q at least +2, the increase at least 36. On 3B, separate pair rules can give +15 on P with no flag changes. Even per request with free flags the change stays at least 27.",
        "tab:onset-rules","onset-rules.json. For each group and statistic, find both extrema over the ten vote cutoffs after completing tied or capped grades. Add across groups, in credit units.")


def competing_evidence(add):
    """Recompute the opposite-allocation comparison from nine recorded cells per start."""
    result=read("onset-competitors")
    check(result["bootstrap"]["seed"]==261399 and result["bootstrap"]["contrasts"]==24,"competitor family")
    for name,row in result["panels"].items():
        src=json.loads(gzip.decompress((DATA/"grids"/(name+".json.gz")).read_bytes()))
        raw=src["examples"]
        check(row["n"]==len(raw),"full numerator population")
        matrix=[[0,0],[0,0]]
        tasks={k:[] for k in ("any","also","other","single","cross")}
        for x in raw:
            p,q=[z[::-1] if x["slot"] else z for z in (x["whole_prefix"],x["score"])]
            check(len(p)==len(q)==9 and p[::4]==q[::4],"anchors in both directions")
            if p[4]:continue
            matrix[int(p[8])][int(p[0])]+=1
            if not p[8]:continue
            item=(x["group"],x["slot"]!=x["annotated"],p[5]-p[7],q[5]-q[7])
            tasks["any"].append(item)
            if p[0]:
                tasks["also"].append(item)
                continue
            tasks["other"].append(item)
            if any(z[j] for z in (p,q) for j in (1,3)):continue
            tasks["single"].append(item)
            if not any(z[j] for z in (p,q) for j in (2,6)):tasks["cross"].append(item)
        obj=row["default"]
        check(obj["errors"]==matrix,"directional correction of balanced errors")
        for code,items in tasks.items():
            cut=obj["cuts"][code]
            check(len({i[0] for i in items})==cut["pairs"] and
                  sum(z[1] for z in items)==cut["misses"],"pairs and errors per restriction")
            paths=Counter(z[2:] for z in items)
            a,b=[sum(z[j] for z in items) for j in (2,3)]
            check(cut["observed"]==dict(gain=len(items),P=a,Q=b,change=b-a,C_to_M=paths[-1,1],
                  M_to_C=paths[1,-1]),"competing readings")
            if code=="other":
                for k,n in zip(("P","Q","change"),(a,b,b-a)):
                    u=obj["interval"][k]
                    check(u["numerator"]==n and abs(u["point"]-100*n/row["n"])<1.e-10,"full denominator")
    focus=result["panels"]["mheval7"]
    s=focus["default"]
    check(s["errors"]==[[241,34],[124,10]] and s["cuts"]["other"]["observed"]==
          dict(gain=124,P=-54,Q=46,change=100,C_to_M=22,M_to_C=1),"7B designated answers")
    check([round(s["interval"]["change"][k],2) for k in ("point","low","high")]==
          [9.19,5.51,12.87],"7B 24-term limits")
    free=focus["votes"]["other"]["free"]["request"]
    check(free["P"][1]==-18 and free["Q"][0]==6,"separate rules")
    add("Onset","What if the larger share goes to the other image?",
        "On 7B photos, ten of 134 corrections also occur in reverse. On the remaining 124, −54 becomes +46, a 9.19-point change [5.51, 12.87]. The 22 versus 1 direct switches contribute 42 of the 100 units.",
        "sec:onset-competitors tab:onset-competitors tab:onset-competitor-counts",
        "onset-competitors.json, panels.mheval7.default.cuts.other. Use designated answers, retain the full denominator. The retrospective 24 terms cover this first restriction only.")
    add("Onset","How far can the two signed counts move under separate monotone vote rules?",
        "Excluding reversed O on the same 7B photo panel, P stays at or below −18 and Q at or above +6, even with tied or capped grades free.",
        "tab:onset-competitor-votes","onset-competitors.json, panels.mheval7.votes.other.free.request. Recompute eligibility at each cutoff with a shared rule across readings on each request.")


def page_rows(name,mode,study,inputs):
    n=len(inputs)
    answer=study[mode]
    mat=[[0.]*4 for _ in range(4)]
    raw=[[0.]*4 for _ in range(4)]
    sizes=Counter(z["group"] for z in inputs)
    check(len(sizes)==173 and n==834,"ordered document rows")
    terms=[0.,0.,0.]
    miss=0
    for row in inputs:
        side=1-2*row["slot"]
        miss+=row["slot"]!=row["annotated"]
        calls=row[mode]
        check(calls[::4][:3]==[calls[9+t] for t in (0,4,8)],"three matched document diagonals")
        b,opposite,o=calls[4],calls[4-4*side],calls[4+4*side]
        arms=[calls[4+shift+scale*side] for shift in (0,9) for scale in (1,3)]
        w=100./(173*sizes[row["group"]])
        if b>=o:continue
        cuts=sorted({b,o,*(v for v in arms if b<v<o)})
        for lo,hi in zip(cuts,cuts[1:]):
            m,c,u,v=[int(level>=hi) for level in arms]
            i,j=2*m+c,2*u+v
            mat[i][j]+=w*(hi-lo)
            raw[i][j]+=hi-lo
            if hi>opposite:terms[2]+=w*max(0,hi-max(lo,opposite))*(u-v-m+c)
        terms[0]+=w*(min(o,max(arms[0],b))-min(o,max(arms[1],b)))
        terms[1]+=w*(min(o,max(arms[2],b))-min(o,max(arms[3],b)))
    check(miss==126,"retain page errors")
    def close(x,y):return math.isclose(x,y,rel_tol=1.e-11,abs_tol=1.e-10)
    for k,t in (("points",mat),("raw",raw)):
        r=answer[k]
        check(all(close(x,y) for a,u in zip(t,r["matrix"],strict=True)
                  for x,y in zip(a,u,strict=True)),("document matrix",name,mode))
        check(close(r["gain"],sum(map(sum,t))) and close(t[1][2],r["forward"]) and
              close(t[2][1],r["reverse"]),"document movement")
    for k,v in zip(("P","Q","delta"),[terms[0],terms[1],terms[1]-terms[0]]):
        check(close(answer["interval"][k]["value"],v) and close(answer["points"][k],v),"document H")
        check(close(answer["outside"]["other"][k]+v,answer["outside"]["full"][k]),"outside intervals")
    check(close(answer["stricter"]["points"]["delta"],terms[2]),"opposite allocation")
    check(answer["repeated"]["unique"]["records"]==828 and
          answer["repeated"]["merged"]["records"]==831,"duplicate inputs")
    for field in ("first_or_cap","tie_or_cap"):
        for k,v in answer["flags"][field]["bounds"].items():
            check(v[0]-1.e-10<=answer["points"][k]<=v[1]+1.e-10,"observed inside flag bounds")


def page_evidence(add):
    data=read("page-onset")
    b=data["bootstrap"]
    check((b["contrasts"],b["seed"],b["draws"],b["order"],b["components"])==
          (12,261400,100000,95000,173),"page onset bootstrap")
    scores=json.loads(gzip.decompress((DATA/"preview.json.gz").read_bytes()))
    slots=[int(y>x) for x,y in scores]
    previous=None
    for k in ("poeval7","poevals"):
        rows=json.loads(gzip.decompress((DATA/"page_onset"/(k+".json.gz")).read_bytes()))["examples"]
        check(slots==[q["slot"] for q in rows],"derive document preview before scoring")
        index=[tuple(r[t] for t in ("group","display","iteration","input_group","annotated")) for r in rows]
        check(previous is None or index==previous,"same paired documents")
        previous=index
        for grade in ("score","exact"):
            page_rows(k,grade,data["panels"][k],rows)
            z=data["panels"][k][grade]
            check(sum(int(x[grade][4 + 4*(1-2*x["slot"])]>x[grade][4]) for x in rows)==
                  z["positive"]["records"],"positive document records")
            terms=("P","Q","delta")
            for t in terms:
                v=z["interval"][t]
                if v["low"] is None:
                    check(v["se"] is None and v["high"] is None and z["decision"][t] is None,"constant")
                else:
                    width=b["critical"]*v["se"]
                    check(v["se"]>0 and math.isclose(v["low"],v["value"]-width,abs_tol=1.e-10) and
                          math.isclose(v["high"],v["value"]+width,abs_tol=1.e-10),"page interval")
                    check(z["decision"][t]==int(v["low"]>0)-int(v["high"]<0),"page direction")
            reader="Qwen 7B" if k=="poeval7" else "SmolVLM2"
            scoring="ANLS" if grade=="score" else "exact"
            def display(t):
                v=z["interval"][t]
                value=f"{v['value']:+.2f}"
                if v["low"] is None:return value+" (no limits)"
                return value+f" [{v['low']:.2f}, {v['high']:.2f}]"
            p=z["points"]
            where="page-onset.json, panels."+k+"."+grade
            add("Original document questions",reader+" "+scoring+" on the matched gains",
                str(z["positive"]["records"])+" records improve. P, Q and change in points are "+
                ", ".join(display(t) for t in terms)+".",
                "sec:page-onset tab:page-onset-primary",where+".interval. See data/page_onset/"+k+
                ".json.gz and data/preview.json.gz. Weight 173 components equally and average within component. Of twelve planned contrasts, eleven vary and receive simultaneous limits. The constant SmolVLM2 exact change receives none.")
            add("Original document questions",reader+" "+scoring+" on moving thresholds",
                f"Gain {p['gain']:.2f} and movement {p['movement']:.2f} points. Direct {p['direct']:+.2f}, rest {p['residual']:+.2f}.",
                "tab:page-onset-matrix tab:page-onset-flow",where+".points. Sum the off-diagonal mass. Double the difference at (1,2) and (2,1), with indices starting at zero.")
            def span(which):
                a,c=z["flags"][which]["bounds"]["delta"]
                return f"[{a:.2f}, {c:.2f}]"
            add("Original document questions",reader+" "+scoring+" sensitivity of the change",
                "First "+span("first_or_cap")+", any "+span("tie_or_cap")+
                f". Earlier Q to current Q {z['historical']['signed_drift']:+.2f} points.",
                "tab:page-onset-bounds tab:page-onset-overall",where+".flags and historical. Couple B and O across starts. Keep the earlier execution outside every matched contrast.")


def period_evidence(add):
    table=read("page-period")
    full=read("page-onset")
    rows=json.loads(gzip.decompress((DATA/"page_period.json.gz").read_bytes()))
    for k,expected in (("poeval7",(258,10,1,199,200,1,1,0)),
                       ("poevals",(260,259,139,5,144,138,0,1))):
        panel=table[k]
        base=json.loads(gzip.decompress((DATA/"page_onset"/(k+".json.gz")).read_bytes()))["examples"]
        counter=Counter()
        for x,y in zip(base,rows[k],strict=True):
            check(all(x[t]==y[t] for t in ("group","display","iteration","slot","input_group")),"paired row")
            b,o=4,8*(1-x["slot"])
            gain=x["score"][o]>x["score"][b]
            old=x["exact"][o]>x["exact"][b]
            new=y["exact"][o]>y["exact"][b]
            hit=bool(gain and y["rescued"][o])
            check(not hit or (y["period"][o] and not x["exact"][o]),"period rescue")
            counter.update(dict(gain=gain,final=gain and y["period"][o],hit=hit,old=old,new=new,
                                included=hit and new,lost=old and not new,outside=new and not gain,
                                both=hit and not new and bool(y["exact"][b]) and bool(y["exact"][o])))
        fields=("gain","final","hit","old","new","included","lost","outside")
        check(tuple(counter[t] for t in fields)==expected,"terminal period counts")
        for field,t in (("n","gain"),("terminal","final"),("rescued","hit")):
            check(panel["gains"][field]==counter[t],"prediction only")
        for grade in ("score","exact"):
            z=panel["normalized"][grade]
            check(panel["original"][grade]["positive"]==full["panels"][k][grade]["positive"]["records"],"original gains")
            check(z["P"]<0 and z["Q"]<0 and abs(z["Q"]-z["P"]-z["delta"])<1.e-10,"regraded results")
        check(panel["normalized"]["exact"]["positive"]==counter["new"],"exact gains")
        if k=="poevals":
            check(counter["both"]==1 and counter["hit"]==counter["included"]+1,"shared exact recovery")
            check([round(-panel["normalized"]["exact"][t],2) for t in ("P","Q")]==[13.27,13.06],"Smol after trimming")
    add("Punctuation","Why did SmolVLM2 have only five exact gains?",
        "259 of 260 ANLS gains ended in a period under O. Trim O alone for 139 additional matches. "
        "Trim all arms and references for 144 exact gains, including 5 retained, 138 of the 139 and 1 outside the original ANLS gains. C leads by 13.27 and 13.06 points.",
        "sec:page-onset tab:page-period","page-period.json and data/page_period.json.gz, poevals. Compute both new and old gain sets. One of the 139 also improves to an exact baseline. This calculation followed the original results.")


def complementary_evidence(add):
    """Score item successes by intersection of sets of request IDs, retaining every error."""
    panel=read("photo-complements")
    for key,desc,size in (("fmseen7","Familiar",544),("fmnew7","Single",314)):
        x=json.loads(gzip.decompress((DATA/"photo_match"/(key+".json.gz")).read_bytes()))
        for rule,divisor in (("display",1),("both",2)):
            pair=panel[key][rule]
            memberships=[]
            for layout in ("primary","exchange"):
                row=pair[layout]
                items={}
                successes=[set() for _ in range(6)]
                for i,r in enumerate(x["examples"]):
                    tag=(r["group"],r["iteration"]//2)
                    if rule=="display":tag=tag+(r["display"],)
                    items.setdefault(tag,set()).add(i)
                    a,b=r["preview"]
                    side=int(b<a if r["iteration"]%2 else b>a)
                    check(side==r["slot"],"paired direction")
                    for j,col in enumerate((4,0,3,1,12,10) if side else (4,8,5,7,14,16)):
                        if r[layout]["score"][col]:successes[j].add(i)
                check(len(items)==row["items"]==size//divisor and all(len(v)==2*divisor for v in items.values()),
                      "same cue and opposite clauses")
                ok=[{k for k,records in items.items() if records<=passed} for passed in successes]
                check(dict(zip(("B","O","MP","CP","MQ","CQ"),map(len,ok)))==row["successes"],
                      "success totals across all items")
                gain=ok[1]-ok[0]
                memberships.append(gain)
                p,q=[len(gain&ok[j])-len(gain&ok[j+1]) for j in (2,4)]
                check(row["counts"]==dict(gain=len(gain),P=p,Q=q,delta=q-p),"both clauses")
                check(row["all_failed"]==sum(not(items[t]&successes[0]) for t in gain),"baseline misses")
                check(row["gain_pairs"]==len({k[0] for k in gain}),"pair count")
                moved=len(gain&((ok[2]^ok[4])|(ok[3]^ok[5])))
                check(moved==row["movement"],"moved complementary items")
                check([len(gain&s) for s in ok[2:]]==[row["recovered"][k] for k in ("MP","CP","MQ","CQ")],
                      "recovered items")
            u,v=memberships
            check(pair["membership"]==dict(retained=len(u&v),lost=len(u-v),added=len(v-u),other=len(items)-len(u|v)),
                  "membership after exchange")
            a=pair["primary"]
            b=a["counts"]
            add("Complementary answers",desc+" with "+("one display" if divisor==1 else "both orders"),
                f"{a['items']} items. O succeeds on every constituent and B misses at least one on {b['gain']} items. "+
                f"B misses all constituents on {a['all_failed']} of them. The signed counts go from {b['P']} to {b['Q']}.",
                "tab:photo-complements-counts tab:photo-complements-moves tab:photo-complements-flags",
                "photo-complements.json, "+key+"."+rule+".primary. Take the conjunction per arm before forming gains.")


def paired_sensitivity(add):
    """Verify the non-nested eligibility rules and flag ranges from the archived grades."""
    sizes=json.loads((DATA/"photo_match/answer_sizes.json").read_text())
    for key,name in [("fmseen7","familiar"),("fmnew7","single")]:
        seq=json.loads(gzip.decompress((DATA/"photo_match"/(key+".json.gz")).read_bytes()))["examples"]
        supports=sizes[name]
        eligible={g for g,(x,y,u) in enumerate(supports) if x+y==u}
        check(all(1<=x<=10 and 1<=y<=10 and max(x,y)<=u<=x+y for x,y,u in supports),"answer sizes")
        check({r["group"] for r in seq}==set(range(len(supports))),"index scope")
        questions={};items={}
        splits=[[0,0,0,0] for i in range(2)]
        disjoint=[0]*3
        for r in seq:
            g,j=r["group"],r["iteration"]
            t=r["primary"]
            slot=r["slot"]
            x,y=r["preview"]
            check(slot==int(y<x if j%2 else y>x),"orientation")
            chosen=[4,8,5,7,14,16] if slot==0 else [4,0,3,1,12,10]
            z=[t["score"][i] for i in chosen]
            bits=[{0,1} if t["cap"][i] or t["tie"][i] else {t["score"][i]} for i in chosen]
            part=splits[j%2]
            part[0]+=int(z[1]>z[0])
            part[1]+=int(z[0]>z[1])
            for a,b in enumerate([2,4],start=2):
                part[a]+=(z[b]-z[b+1])*int(z[1]>z[0])
            questions.setdefault((g,j),[]).append(z)
            items.setdefault((g,j//2),[]).append((z,bits))
            if g in eligible and z[:2]==[0,1]:
                for i,v in enumerate((1,z[2]-z[3],z[4]-z[5])):disjoint[i]+=v
        gains,loss,p,q=map(sum,zip(*splits))
        check((len(seq),gains,loss,p,q,splits)=={
              "familiar":(1088,131,57,-59,40,[[45,27,-28,5],[86,30,-31,35]]),
              "single":(628,87,35,-45,23,[[38,21,-24,2],[49,14,-21,21]])}[name],
              "paired photo gains, losses and signed contributions")
        add("Paired photo readings",name.title()+" requests by cue polarity",
            f"Out of {len(seq)} requests O gains {gains} and loses {loss} against B. Losses split {splits[0][1]} presence, {splits[1][1]} absence. On gains, "+
            f"M minus C at P is {splits[0][2]:+d} for presence and {splits[1][2]:+d} for absence. "+
            f"At Q the split is {splits[0][3]:+d} and {splits[1][3]:+d}, summing to {q:+d}.",
            "sec:recovery tab:photo-match-display tab:photo-match-counts",
            "data/photo_match/"+key+".json.gz, examples. Select the preview slot in primary. Loss means B passes and O fails. "+
            "Group the signed count by iteration parity within cues. Descriptive split.")
        scores=[0]*5
        for group in questions.values():
            check(len(group)==2,"two orders per clause")
            if all(z[:2]==[0,1] for z in group):
                scores[0]+=1
                for i in range(4):scores[i+1]+=all(z[i+2] for z in group)
        tally=[[0]*3 for i in range(2)]
        for group in items.values():
            check(len(group)==4,"four answers per cue")
            measured=[];mandatory=[];possible=[]
            for i in range(6):
                measured.append(all(z[i] for z,b in group))
                mandatory.append(all(b[i]=={1} for z,b in group))
                possible.append(all(1 in b[i] for z,b in group))
            for j,wanted in enumerate(([0,1,0,1,1,0],[0,1,1,0,0,1])):
                tally[j][0]+=measured==wanted
                tally[j][1]+=mandatory==possible==wanted
                tally[j][2]+=all(l<=k<=h for l,k,h in zip(mandatory,wanted,possible,strict=True))
        check((len(supports)-len(eligible),disjoint,scores,tally)=={
            "familiar":(62,[70,-36,25],[24,3,19,14,7],[[19,16,21],[0,0,0]]),
            "single":(67,[52,-28,13],[14,0,12,3,3],[[7,5,11],[0,0,0]])}[name],"paired sensitivity")
        add("Eligibility checks",name.title()+" annotation and display rules",
            f"Disjoint answers on {len(eligible)} pairs. The {disjoint[0]} gains give {disjoint[1]:+d} at P and {disjoint[2]:+d} at Q. "+
            f"Separate eligibility in both orders gives {scores[0]} clauses, M and C {scores[1]}/{scores[2]} then {scores[3]}/{scores[4]}. "+
            f"Four-answer switches {tally[0][0]} toward M, range {tally[0][1:]} and no reverses even with flags free.",
            "sec:photo-match tab:photo-complements-moves",
            "Use paired_checks.py, "+key+".json.gz and photo_match/answer_sizes.json. A union smaller than the sum indicates overlap.")


def photo_followup(add):
    """Read preview logits before grades and rebuild the paired matrix in each layout."""
    from itertools import product
    result=read("photo-match")
    b=result["bootstrap"]
    check([b[k] for k in ("draws","seed","contrasts","order")]==[100000,261419,6,95000],"photo family")
    preview=json.loads(gzip.decompress((DATA/"photo_match/preview.json.gz").read_bytes()))
    directions={}
    for tag,signals in preview.items():
        directions[tag]=[]
        for (a,b0),(c,d) in signals:
            directions[tag].extend([int(c-d>a-b0),int(c-d<a-b0)])
    both=True
    for k,name,source,n,r in (("fmseen7","Familiar","prior",136,8),("fmnew7","Single","single",157,4)):
        packet=json.loads(gzip.decompress((DATA/"photo_match"/(k+".json.gz")).read_bytes()))
        rows=packet["examples"]
        check(packet["exchange"]=="all" and len(rows)==len(directions[source])==n*r,"paired photo sizes")
        panel=result["panels"][k]
        missed=sum(x!=t["annotated"] for x,t in zip(directions[source],rows,strict=True))
        check(missed==panel["preview"]["locked"]["misses"],"paired photo preview")
        terms=("P","Q","delta")
        for run,report in (("primary",panel["primary"]),("exchange",panel["exchange"]["repeat"])):
            matrix=[[0]*4 for j in range(4)]
            totals=Counter()
            free={t:[[0,0] for j in range(4)] for t in ("first","tie")}
            for i,(slot,row) in enumerate(zip(directions[source],rows,strict=True)):
                check(row["group"]==i//r and row["slot"]==slot,"photograph assignment")
                arm=row[run]
                s=arm["score"]
                check(len(s)==18 and s[0:9:4]==s[9::4],"unit diagonals")
                idx=(4,0,3,1,12,10) if slot else (4,8,5,7,14,16)
                block=[s[j] for j in idx]
                base,o,m,c,u,v=block
                if o>base:
                    matrix[2*m+c][2*u+v]+=1
                    totals["P"]+=m-c
                    totals["Q"]+=u-v
                    totals["delta"]+=u-v-m+c
                if run=="primary":
                    for tag,bands in free.items():
                        opts=[(0,1) if arm["cap"][j] or arm[tag][j] else (s[j],) for j in idx]
                        possible=[]
                        for a,z,mp,cp,mq,cq in product(*opts):
                            gain=int(z>a)
                            p=gain*(mp-cp)
                            q=gain*(mq-cq)
                            possible.append((gain,p,q,q-p))
                        for band,h in zip(bands,zip(*possible),strict=True):
                            band[0]+=min(h)
                            band[1]+=max(h)
            moved=sum(x for i,row in enumerate(matrix) for j,x in enumerate(row) if i!=j)
            gain=sum(map(sum,matrix))
            check(report["matrix"]==matrix and moved==report["movement"] and gain==report["gain"],"photo transitions")
            check(all(report["counts"][t]==totals[t] for t in terms),"recovery counts")
            if run=="primary":
                for tag,bands in free.items():
                    check(dict(zip(("gain",*terms),bands))==panel["flags"][tag]["bounds"],"photo free grades")
        a=panel["primary"]
        counts=a["counts"]
        f,g=a["matrix"][1][2],a["matrix"][2][1]
        check(a["direct"]==2*(f-g) and a["direct"]+a["residual"]==counts["delta"],"direct contribution")
        signs=[]
        display=[]
        for t in terms:
            z=panel["interval"][t]
            check(math.isclose(z["value"],100*counts[t]/len(rows),abs_tol=1.e-10),"photo contribution")
            if z["se"] is None:
                check(z["low"] is None and z["high"] is None,"constant")
                signs.append(None)
                display.append(f"{z['value']:.2f} (constant)")
            else:
                for key,factor in (("low",-1),("high",1)):
                    check(math.isclose(z["value"]+factor*b["critical"]*z["se"],z[key],abs_tol=1.e-10),"photo limits")
                signs.append(int(z["low"]>0)-int(z["high"]<0))
                display.append(f"{z['value']:.2f} [{z['low']:.2f},{z['high']:.2f}]")
        ok=signs==[-1,1,1]
        both=both and ok
        check(panel["decision"]["reversal"]==ok and panel["decision"]["toward_M"]==(signs[2]==1),"panel signs")
        w="photo-match.json, panels."+k
        add("Paired photo readings",name+" levels and difference",
            f"{n} pairs, {len(rows)} requests, {missed} preview errors. P, Q and change in points are "+
            ", ".join(display)+".","tab:paired-starts tab:photo-match-primary",
            w+".interval. Orient the full grid from data/photo_match/preview.json.gz. Keep all pairs.")
        add("Paired photo readings",name+" movement and direct switches",
            f"Of {a['gain']} gains, {a['movement']} change cell. The count goes from {counts['P']} to {counts['Q']}. "+
            f"Direct switches contribute twice ({f} − {g}) to the difference of {counts['delta']}.",
            "sec:photo-match tab:photo-match-matrix tab:photo-match-flow",w+".primary. Sum the off-diagonal cells.")
        if k=="fmseen7":
            g=a["gain"]
            t=a["recovered"]
            expected=[[word,g,t["M"+side],t["C"+side],counts[side]]
                      for side,word in (("P","From first site"),("Q","From question"))]
            expected.append(["Balanced prefix", g, t["MQ"], t["CP"], t["MQ"]-t["CP"]])
            expected.append(["Skewed prefix", g, t["MP"], t["CQ"], t["MP"]-t["CQ"]])
            check(expected[2][-1]-expected[3][-1]==3 and expected[1][-1]-expected[0][-1]==99,"paired shifts")
            check(read("display-one")["photos"]==expected,"paired photo examples")
            for j,axis in enumerate((a["matrix"],zip(*a["matrix"]))):
                z=list(map(sum,axis))
                check(expected[j][1:]==[sum(z),z[2]+z[3],z[1]+z[3],z[2]-z[1]],"paired successes")
            add("Photo controls","Same-batch familiar photo gains",
                f"Of {g} gains, M and C recover {t['MP']} and {t['CP']} at P, {t['MQ']} and {t['CQ']} at Q. With balanced nominal prefix sums, {t['MQ']} versus {t['CP']}. With both sums skewed, {t['MP']} versus {t['CQ']}. The differences shift by 3 and 99 under matched sums and matched starts.",
                "tab:prefix-pairs-main tab:photo-match-counts",w+".primary.matrix. Use onset_example.py --photos familiar.")
        diffs=panel["exchange"]["flags"]
        for term,total in diffs.items():
            check(total==sum(sum(v["layout_diff"][term]) for v in rows),"layout fields")
        add("Paired photo readings",name+" order and regrading",
            f"Among {len(rows)*18} exchanged readings, {diffs['pred']} strings and {diffs['score']} grades differ. "+
            "Freeing all active ties and caps gives count ranges for P, Q and change of "+
            ", ".join(str(panel["flags"]["tie"]["bounds"][t]) for t in terms)+".",
            "tab:photo-match-execution tab:photo-match-flags",w+".exchange and .flags.tie. Only six distinct calls enter the count ranges.")
    check(result["both"]==both,"paired recurrence")


def movement_evidence(add):
    from fractions import Fraction as F
    studies=read("movement")
    source={"mheval3":"Earlier photos 3B","mheval7":"Earlier photos 7B",
            "mceval3":"Test receipts 3B","mceval7":"Test receipts 7B",
            "poeval7":"Document ANLS 7B","poevals":"Document ANLS Smol",
            "poeval7-exact":"Document exact 7B","poevals-exact":"Document exact Smol",
            "fmseen7":"Familiar photos","fmnew7":"Single-cue photos"}
    check(set(studies)==set(source),"movement panels")
    for name,panel in source.items():
        area="page_onset" if name.startswith("po") else "photo_match" if name.startswith("fm") else "grids"
        key=name.split("-")[0]
        raw=json.loads(gzip.decompress((DATA/area/(key+".json.gz")).read_bytes()))
        rows=raw["examples"]
        n=Counter(row["group"] for row in rows)
        moving=Counter()
        positive=Counter()
        left={j:Counter() for j in n}
        right={j:Counter() for j in n}
        for x in rows:
            if area=="grids":u,v=x["whole_prefix"],x["score"]
            else:
                data=(x["primary"] if area=="photo_match" else x)["exact" if key!=name else "score"]
                u,v=data[:9],data[9:]
            cols=(4,3,1,0) if x["slot"] else (4,5,7,8)
            a,b=([F(str(z[k])) for k in cols] for z in (u,v))
            check(a[::3]==b[::3],"matching anchors")
            j=x["group"]
            if a[3]<=a[0]:continue
            positive[j]+=1
            ends=sorted(t for t in set(a+b) if a[0]<=t<=a[3])
            for lo,hi in zip(ends,ends[1:]):
                cells=[int(t[2]>=hi)+2*int(t[1]>=hi) for t in (a,b)]
                wt=100*(hi-lo)/(len(n)*n[j])
                left[j][cells[0]]+=wt
                right[j][cells[1]]+=wt
                if cells[0]!=cells[1]:moving[j]+=wt
        def bounds(a,b):
            g=sum(a.values(),F(0))
            check(g==sum(b.values()),"common mass")
            pairs=[(a[i]+a[3],b[i]+b[3]) for i in (1,2)]
            return [max(abs(x-y) for x,y in pairs),
                    min(g,sum(g-abs(g-x-y) for x,y in pairs)),
                    g-sum(min(a[i],b[i]) for i in range(4)),
                    g-max([0]+[a[i]+b[i]-g for i in range(4)])]
        def near(x,y):return math.isclose(x,y,rel_tol=0,abs_tol=1.e-10)
        for cutoff,mode in enumerate(("all","two","three"),1):
            m=studies[name][mode]
            keep=[j for j in n if positive[j]>=cutoff]
            l,r=[sum((side[j] for j in keep),Counter()) for side in (left,right)]
            count=sum(positive[j] for j in keep)
            observed=sum(moving[j] for j in keep)
            check((m["total_rows"],m["total_groups"],m["rows"],m["groups"])==
                  (len(rows),len(n),count,len(keep)),"movement coverage")
            check(near(sum(l.values()),m["gain"]) and near(observed,m["moved"]),"linked movement")
            parts=[bounds(left[j],right[j]) for j in keep]
            combined=[sum(z[i] for z in parts) for i in range(4)]
            for label,want in (("pooled",bounds(l,r)),("grouped",combined)):
                check(all(near(x,y) for x,y in zip(m[label]["two"]+m[label]["four"],want,strict=True)),
                      (name,mode,label,"movement bounds"))
                check(want[0]<=want[2]<=observed<=want[3]<=want[1],"bounds contain actual movement")
            for i,field in enumerate(("two","four")):
                ratio=m["percent"][field]
                check(near(ratio,100*combined[i*2]/observed) if observed else ratio is None,"movement percentage")
        x=studies[name]["all"]
        y=studies[name]["two"]
        lo,hi=x["grouped"]["two"]
        if name in ("poeval7","poevals"):
            check(x["moved"]>0 and 100*lo>94*x["moved"],"movement guaranteed from two totals")
            check(y["moved"]>0 and 100*y["grouped"]["two"][0]>92*y["moved"],"groups with multiple gains")
            add("Abstract and conclusion",panel+" at both starts",
                f"On {x['gain']:.2f} positive gain points, {x['moved']:.2f} change state "+
                f"({100*x['moved']/x['gain']:.2f}% of gain). Grouped recoveries imply at least "+
                f"{lo:.2f} points, or {100*lo/x['moved']:.2f}% of observed movement before display rounding.",
                "tab:paired-starts sec:movement tab:movement-total","movement.json, "+name+
                ".all. Compare the lower grouped.two endpoint with moved at full precision, after matching anchors at source.")
        if name in ("fmseen7","fmnew7","poeval7","poevals"):
            low4,high4=x["pooled"]["four"]
            half=x["gain"]/2
            check(low4<half<high4 and (lo>half if name.startswith("fm") else hi<half),"majority from marginal totals")
            add("Separate summaries",panel+" relative to half the gain",
                f"Grouped limits are [{50*lo/half:.2f}, {50*hi/half:.2f}] percent of gain. "+
                "The pooled four-state interval straddles half.",
                "sec:movement tab:movement-total","movement.json, "+name+".all. Check before rounding. See paired_checks.py.")
        add("Separate summaries",panel,
            f"Linked movement {x['moved']:.2f} points. Four pooled cells require at least {x['pooled']['four'][0]:.2f}. "+
            f"Two totals per group allow [{lo:.2f},{hi:.2f}]. With at least two positive records, "+
            f"{y['groups']} groups contribute {y['moved']:.2f} points and the lower bound is {y['grouped']['two'][0]:.2f}."+
            (f" This represents {y['percent']['two']:.2f}% of linked movement in those groups." if y['moved'] else ""),
            "sec:movement tab:movement-total tab:movement-groups","movement.json, "+name+
            ". Integrate over the active thresholds. Divide by original group sizes even when restricting eligibility.")


def measured_evidence(add):
    """Check the two budgets cell by cell without depending on a numerical library."""
    old=receipt("3")
    trial=json.loads(gzip.decompress((DATA/"receipts"/"oitrain3.json.gz").read_bytes()))
    names=("QR","PR","QX","PX")
    keys=[f"{k}.{d}.{v}.{t}" for k in ("f1","n1","n4") for d in (0,1) for v in names for t in "BMCO"]
    check(trial["columns"]==keys and trial["groups"]==186,"matched rows")
    ids={i for i,r in enumerate(old) if r["slot"]!=r["annotated"]}
    check(len(ids)==16,"historical receipt preview")
    out=read("onset-results")
    check(out["n"]==1488 and out["pairs"]==186 and out["misses"]==16 and
          out["bootstrap"]["tests"]==8 and out["bootstrap"]["draws"]==100000,"paired count")
    calls=0
    for i,(a,z) in enumerate(zip(old,trial["examples"],strict=True)):
        check(all(a[k]==z[k] for k in ("slot","annotated","group","display","prompt","same_total")),"same receipt")
        check(z["group"]==i//8 and z["display"]==i//4%2 and z["prompt"]==i%4,"matched prompt")
        for k in ("score","literal","cap","length","tie","first"):
            c=z[k]
            check(len(c)==96,"matched outputs")
            for j in (0,32,64):
                check(c[j]==c[j+16] and c[j+4]==c[j+20],"intact B")
                if j:
                    check(all(c[j+t]==c[j+t+4] for t in (0,3,8,11,16,19,24,27)),"matched native anchor")
        calls+=len(z["score"])
    check(calls==142848,"all outputs")
    def state(t):
        return (label(t[:4]),label(t[4:]))
    def old_bits(row,field,a):
        j=row["slot"]
        return tuple(row[field][7*w+c] for w in (a,3) for c in (0,1+j,3+j,5+j))
    marks=[state(old_bits(r,"score",4)) for r in old]
    sets={"switches":{i for i,t in enumerate(marks) if t==(1,2)},
          "common":{i for i,t in enumerate(marks) if None not in t}}
    check(len(sets["switches"])==55 and len(sets["common"])==149,"original cohorts")
    def members(col):
        s=list(map(state,col))
        return {"low":{i for i,(x,y) in enumerate(s) if x is not None},
            "high":{i for i,(x,y) in enumerate(s) if y is not None},
            "common":{i for i,t in enumerate(s) if None not in t},
            "forward":{i for i,t in enumerate(s) if t==(1,2)},
            "reverse":{i for i,t in enumerate(s) if t==(2,1)}}
    def signed(t):
        return 1 if t==2 else -1 if t==1 else 0
    for path,orig,low in (("fixed",4,0),("native",0,32)):
        for grade,archive in (("score","score"),("literal","exact")):
            tab=out[path][grade]
            bits={"history":[old_bits(r,archive,orig) for r in old]}
            clear={"history":{i for i,r in enumerate(old) if
                    not any(old_bits(r,"tie",orig)+old_bits(r,"cap",orig))}}
            for v in names:
                bits[v],clear[v]=[],set()
                for i,z in enumerate(trial["examples"]):
                    idx=[b+16*z["slot"]+4*names.index(v)+arm for b in (low,64) for arm in range(4)]
                    bits[v].append(tuple(z[grade][j] for j in idx))
                    if not any(z["tie"][j] or z["cap"][j] for j in idx):clear[v].add(i)
            index={v:members(c) for v,c in bits.items()}
            for key,rows in bits.items():
                actual=tab["results"][key]
                m=index[key]
                for event,positions in m.items():
                    if event in ("low","high","common"):
                        check(len(positions)==actual[event],"eligibility")
                        if event!="common":continue
                    marked=actual[event if event!="common" else "common_counts"]
                    check(marked==dict(n=len(positions),pairs=len({i//8 for i in positions}),
                                       clear=len(positions&clear[key])),"marked events")
                counts=Counter(map(state,rows))
                table=[[counts[j,k] for k in range(4)] for j in range(4)]
                check(actual["matrix"]==table and actual["clear"]==len(clear[key]),"full matrix")
                w=2*(table[1][2]-table[2][1])
                s=sum((signed(u)-signed(t))*n for (t,u),n in counts.items() if None not in (t,u))
                d=sum((signed(u)-signed(t))*n for (t,u),n in counts.items())
                check((w,s,d-s,d)==tuple(actual[k] for k in ("W","S","E","deltaH")),"W S E and delta")
            for k,item in tab["comparisons"].items():
                a,b=k.split("_")
                shared=clear[a]&clear[b]
                check(item["clear"]==len(shared) and item["exact"]==sum(x==y for x,y in
                      zip(bits[a],bits[b],strict=True)),"full agreement")
                for metric in index[a]:
                    u,t=index[a][metric],index[b][metric]
                    check(item[metric]==dict(first=len(u),second=len(t),joint=len(u&t),new=len(t-u),
                          lost=len(u-t),clear_joint=len(u&t&shared)),"link changes")
            res=tab["results"]
            for k,t in tab["contrasts"].items():
                j="W" if k=="W_interaction" else k
                extra=res["QX"]["W"]-res["PX"]["W"] if k=="W_interaction" else 0
                units=res["QR"][j]-res["PR"][j]-extra
                clear_ids=clear["QR"]&clear["PR"]
                if k=="W_interaction":clear_ids&=clear["QX"]&clear["PX"]
                check(t["numerator"]==units and t["clear"]==len(clear_ids) and
                      t["bounds"][0]<=units<=t["bounds"][1] and
                      abs(t["points"]-units*100/1488)<1.e-10,"contrast")
            # Count losses of the original eight-bit pattern. A holds eligibility fixed.
            # U also includes baseline improvements. Check the saved sensitivity separately
            # from the observed counts. The analysis program enumerates allowable completions.
            selected={i for i,r in enumerate(old) if state(old_bits(r,"score",orig))==(1,2)}
            check(len(selected)==(55 if path=="fixed" else 37),"selected switches")
            change=read("onset-changes")[path][grade]
            extra=read("onset-added")[path][grade]
            for mode in ("original","all","reverse"):
                chosen=selected if mode=="original" else set(range(1488))
                first,second=("PR","QR") if mode=="reverse" else ("QR","PR")
                fwd=index[first]["forward"]&chosen
                both=fwd&index[second]["forward"]
                losses=fwd-both
                c=clear[first]&clear[second]
                def classify(r):
                    if None in state(r):return "ineligible"
                    if not r[2]*r[5]:return "winner_failed"
                    return "both" if r[1]*r[6] else "M96" if r[1] else "C384"
                groups={tag:{i for i in losses if classify(bits[second][i])==tag}
                        for tag in ("ineligible","winner_failed","M96","C384","both")}
                subset={"A":groups["M96"]|groups["C384"]|groups["both"],"J":groups["C384"],
                        "U":{i for i in losses if all(x<=y for x,y in zip(bits[first][i],bits[second][i]))}}
                check(subset["J"]<=subset["A"]<=subset["U"]<=losses,"addition sets")
                if (path,grade,mode)==("fixed","score","original"):
                    check(len(subset["U"]-subset["A"])==2 and
                          all(bits["PR"][i][:4]==(1,1,1,1) for i in subset["U"]-subset["A"]),
                          "loss of gain when baseline improves")
                if mode!="reverse":
                    base=change[mode]
                    check(base["pairs"]==len({i//8 for i in losses}),"affected pairs")
                    for view,scope in (("observed",chosen),("clear",chosen&c)):
                        n=len(losses&scope)
                        a=len(subset["A"]&scope)
                        check(base[view]==dict(n=len(scope),forward=len(fwd&scope),retained=len(both&scope),
                              lost=n,counts={key:len(val&scope) for key,val in groups.items()},
                              added=a,more_added=2*a-n,more_C384=2*len(subset["J"]&scope)-n),"loss partition")
                for key,good in subset.items():
                    item=extra[mode][key]
                    check(item["observed"]==[len(good),len(losses)] and
                          item["clear"]==[len(good&c),len(losses&c)],"grade improvements")
                if mode=="original":continue
                observed=extra[mode]
                if mode=="all":
                    check(observed["U"]["observed"][0]*2>observed["U"]["observed"][1],
                          "majority on full panel")
                    check(observed["U"]["margin"][0]>0,"robust strict majority")
            for j in ("U","J"):
                (a,b),(d,e)=extra["all"][j]["share"][0],extra["reverse"][j]["share"][1]
                check((a*e>b*d)==(path=="fixed" or j=="J"),"directional ordering")
                if path=="native" and j=="U":
                    (u,v),(w,y)=extra["reverse"][j]["share"][0],extra["all"][j]["share"][1]
                    check(u*y<=w*v,"opposite overlap edge")
            if path=="fixed" and grade=="score":
                xc=[{i for i in selected if bits[v][i][2] and bits[v][i][5]} for v in ("QX","PX")]
                check(len(xc[0]&xc[1])==7 and not selected&(index["QX"]["forward"]|index["PX"]["forward"]),
                      "both copy controls and full switches")
            if path!="fixed":continue
            for cohort,target in sets.items():
                t=tab["history"][cohort]
                exact={i for i in target if bits["history"][i]==bits["QR"][i]}
                now=index["QR"]["forward"]&target
                both=now&index["PR"]["forward"]
                check(t["current_exact"]==len(exact) and t["current_gain"]==len(target&index["QR"]["common"]) and
                      t["current_forward"]==len(now) and t["joint_forward"]==len(both),"matched cohort")
                check(t["joint_clear"]==len(both&clear["QR"]&clear["PR"]) and
                      t["joint_pairs"]==len({i//8 for i in both}),"paired flags and distinct pairs")
                for key,cases in t["cases"].items():
                    v=index[key]
                    orig_state=cases["all"]["states"]
                    values=[len(target&v["forward"]),len(target&v["reverse"]),len(target&v["common"]-v["forward"]-v["reverse"]),
                        len((target&v["high"])-v["low"]),len((target&v["low"])-v["high"]),len(target-v["low"]-v["high"])]
                    check(values==[orig_state[k] for k in ("forward","reverse","other_common",
                          "lost_low","lost_high","lost_both")],"cohort states")
                    check(cases["all"]["two_successes"]==sum(bits[key][i][2]*bits[key][i][5] for i in target)
                           and cases["on_exact"]["exact"]==sum(bits[key][i]==bits["QR"][i] for i in exact),
                           "conditional comparisons")
    d=out["fixed"]["score"]
    keep=d["history"]["switches"]
    check([keep[k] for k in ("n","current_forward","joint_forward","joint_clear","joint_pairs")]==[55,51,20,14,15],
          "switch identities")
    check([keep["cases"][k]["all"]["two_successes"] for k in names]==[55,50,9,9],"two winning controls")
    literal=out["fixed"]["literal"]["history"]["switches"]
    check([literal["current_forward"],literal["cases"]["PR"]["all"]["states"]["forward"],
          literal["joint_forward"]]==[42,16,14],"literal selected switches")
    comp=d["comparisons"]
    check(comp["history_QR"]["forward"]["lost"]==comp["history_QR"]["forward"]["new"]==4 and
          comp["history_QR"]["common"]["lost"]==comp["history_QR"]["common"]["new"]==5,"membership")
    check(d["history"]["common"]["current_exact"]==137 and
          d["history"]["common"]["cases"]["PR"]["on_exact"]["exact"]==61,"grade strings")
    check([comp["QR_PR"]["forward"][k] for k in ("joint","lost","new")]==[21,34,13],"full loss sets")
    check(out["native"]["score"]["comparisons"]["QR_PR"]["common"]["joint"]==126,"native overlap")
    controls=d["contrasts"]
    check(controls["W"]["bounds"]==[-2,74] and
          all(y["bounds"][0]<0<y["bounds"][1] for path in ("fixed","native") for g in ("score","literal")
              for y in out[path][g]["contrasts"].values()),"separate flag bounds")
    check([[round(controls[k][z],2) for z in ("points","low","high")] for k in ("W","W_interaction")]==
          [[2.82,0.19,5.46],[2.82,0.10,5.55]],"fixed limits")
    check(abs(controls["S"]["low"])<=1.e-10 and sum(x["low"]>1.e-10 for p in ("fixed","native")
          for x in out[p]["score"]["contrasts"].values())==2,"two positive limits")
    change=read("onset-changes")["fixed"]["score"]
    extra=read("onset-added")["fixed"]["score"]
    check([extra["original"][k]["observed"] for k in ("U","A","J")]==[[26,31],[24,31],[21,31]] and
          change["original"]["observed"]["counts"]==dict(ineligible=4,winner_failed=3,M96=2,C384=21,both=1),
          "three grades of loss")
    check(extra["all"]["A"]["share"][0]==[16,32] and extra["all"]["U"]["share"][0]==[19,29] and
          extra["reverse"]["U"]["share"][1]==[9,15],"extreme count pairs")
    check(extra["all"]["J"]["observed"]==[23,34] and extra["reverse"]["J"]["observed"]==[0,13],
          "only C at 384 changes")
    add("Onset","Which original 3B receipt switches recur under the matched execution?",
        "Of 55 original switches, QR repeats 51. PR preserves 20 of those 51 requests across 15 pairs. Fourteen requests are clear at both starts. With literal grades on the same 55, the counts are 42 in QR, 16 in PR and 14 in both.",
        "sec:onset-measured tab:onset-cohort","data/receipts/rktrain3.json.gz and oitrain3.json.gz. Select 00110101 at fixed total using the original parsed grades. Keep every preview choice. Recompute all eight grades within each condition.")
    add("Onset","Are the winning readings alone enough to count a switch?",
        "Requiring only C at 96 and M at 384 gives 55 and 50 of those 55, versus 9 and 9 under copying with 7 in common. No copy switch survives on this set.",
        "tab:onset-cohort","onset-results.json, fixed.score.history.switches.cases. Test both controls and compare to each forward count.")
    add("Onset","Can repeated totals hide changes of membership?",
        "Run I and QR both give 149 common gains and 55 switches. Five gains and four switches leave, replaced by equal numbers. Across QR and PR the full panel has 21 shared forward switches, 34 QR alone and 13 PR alone.",
        "tab:onset-panel tab:onset-cells tab:onset-links","onset-results.json, fixed.score.comparisons. The four-by-four transitions use common gains in the indicated condition. The comparison counts use all 1,488.")
    add("Onset","What uncertainty applies to the matched 3B contrast?",
        "The fixed-total switch contribution differs by 2.82 points [0.19, 5.46] on intact features and its interaction with copying equals 2.82 [0.10, 5.55]. The former admits −2 to 74 count units under flag changes.",
        "tab:onset-contrasts","onset-results.json, fixed.score.contrasts. W = twice forward minus twice reverse, divided by 1,488. Eight intervals use the same pair draws. Each of the 16 flag ranges is a separate sensitivity calculation.")
    add("Onset","How can a switch disappear among the 51 repetitions?",
        "Of the 31 losses, 26 preserve every correct grade, 24 also preserve both gains and 21 add only the C success at 384. Two improvements lose a gain at 96 when B becomes correct. Both add M at 96 as well.",
        "sec:onset-loss tab:onset-changes tab:onset-added","onset-changes.json and onset-added.json, fixed.score.original. Count the 4 losses of eligibility first, including 2 that improve B. The 3 winning control failures retain both gains. Compare binary grades. The original answers can change.")
    add("Onset","Does a majority preserve every correct grade while adding at least one?",
        "On the full fixed-total amount panel the share preserving both gains and all prior successes can fall to 16/32. Including improvements to B gives a lower limit of 19/29 moving earlier and an upper limit of 9/15 moving later.",
        "tab:onset-added","onset-added.json, fixed.score.all and reverse. Use each endpoint as a joint pair of attainable counts. Enumerate flagged responses jointly inside each request. Different bounds can have different witnesses.")
    add("Onset","Is the change confined to C at 384 more frequent among losses moving earlier?",
        "On the full fixed-total amount panel this fraction is 23/34 when moving earlier and 0/13 moving later. For each grading rule and total the first lower bound exceeds the other upper bound.",
        "tab:onset-added","onset-added.json, all.J and reverse.J. Compare shares of losses of the same forward switch starting from different sets of requests. These are retrospective fixed records.")


def role_witness(add):
    from fractions import Fraction as F
    visible=[v for v in read("visible-weights-tables")["visible-weights"]["rows"] if isinstance(v,list)]
    check(len(visible)==8,"two slot orders, four readings")
    def pair(u,v):
        return f"$({u},{v})$"
    expected=[]
    for pick in ("Left","Right"):
        for arm in "BMCO":
            k=252 if arm in "CO" else 144
            s=252 if arm in "MO" else 144
            if pick=="Right":
                k,s=288-k,288-s
            sites=pair(k,288-k)
            sums=pair(s,288-s)
            factors=pair(F(s,k),F(288-s,288-k))
            expected.append([pick,arm,sites,factors,k,s,sites,sums,sums])
    check(expected==visible,"visual factors at each delimiter and question")
    add("Direct query masks","Which visual keys are visible at the three intervening delimiters?",
        "For a prediction on the right M has 144 left keys with factor 1/4, C has 36 with factor 4. "+
        "Of the three delimiters after visual keys, the first two see visual keys from the left image alone. Both images are visible at the last closer. "+
        "At that closer, with offsets on, M gives the prediction a multiplier sum of 252 and C gives it 144. With offsets off the sums exchange.",
        "sec:roles tab:visible-weights",
        "visible-weights-tables.json, visible-weights.rows. From the two quotas 144 and 252 compute k and s, "+
        "reversing slot order on a right prediction. Multiply visible counts by s/k when on and by one otherwise.")
    toy=read("role-illustration")
    big=read("role-witness")
    check((toy["K"],toy["k"],toy["s"],toy["query"])==(8,4,7,"vvvvddvvvvdq"),"direct mask diagram")
    for mode,visible in {"P":"vdq","V":"vq","D":"dq","Q":"q"}.items():
        for j,(role,s) in enumerate(zip(toy["query"],toy["positions"][mode],strict=True)):
            count=toy["query"][:j+1].count("v")
            check(s==("+" if role in visible else "o")*count+"."*(8-count),"mask diagram rows")
    check((big["K"],big["low"],big["high"],big["threshold"],big["coefficients"])==
          (288,144,252,["1/288","33/8"],[0,4]),"role quotas")
    for raw,u,v in ((toy,4,7),(big,144,252)):
        keys=[(k,s) for k in (u,v) for s in (u,v)]
        def score(k,s,biased):
            return sum(F(s,k+j*(s if biased else k)) for j in range(1,k+1))
        threshold={s:((score(u,s,True)+score(v,s,True))/2 if u==4 else F(33,8)+F(s,288)) for s in (u,v)}
        top=max(abs(score(k,s,a)-threshold[s]) for k,s in keys for a in (True,False))
        gaps=[abs(score(k,s,a)-score(s,s,a)) for k,s in keys if k!=s for a in (True,False)]
        check(min(gaps)>0,"mixed score separation")
        scale=1+top if u==4 else F(4)
        if u==4:check(F(toy["second_coefficient"])==scale,"eight-site coefficient")
        else:check(F(raw["m"])<=min(gaps) and raw["L"]>max(gaps),"clip slack")
        check(scale>top,"strict mixed flip")
        gap=scale
        for reader,coefficient in (("visual",0),("other",scale)):
            for mode in "PVDQ":
                values=[]
                for i,(k,s) in enumerate(keys):
                    p=score(k,s,mode in "PV")
                    sign=1 if s==v else -1
                    x=p-score(s,s,True)
                    h=lambda z:F(1,2+z)
                    marker=(h(s if mode in "PD" else k)-h(s))/(h(u)-h(v))
                    gate=sign if sign*x>0 else 0
                    residual=marker-gate
                    check(residual==((1 if mode=="V" else -1)*sign if mode in "VD" and k!=s else 0),"vanishing feature")
                    value=p-threshold[s]+coefficient*residual
                    if u==4:check(value==F(raw["logits"][reader][mode][i]),"small scores")
                    else:check(abs(float(value)-raw["scores"][reader][mode][i])<1e-12,"photo quota scores")
                    values.append(str(int(value>0)))
                    gap=min(gap,abs(value))
                outcome="0011" if mode in ("PV" if reader=="visual" else "PD") else "0101"
                check("".join(values)==raw["answers"][reader][mode]==outcome,"opposing mixed signs")
        check(gap>0 and (u==4 or (gap>F(1,16) and abs(float(gap)-big["minimum_margin"])<1e-12)),
              "role construction margin")
    add("Two answer logits","Can identical P and Q scores leave the mixed masks undetermined?",
        "At 8 and 288 sites the two output maps agree at both endpoints on every arm. Both mixed decisions flip on both off-diagonal arms. At 288 sites the gap exceeds 1/16.",
        "fig:query-roles sec:roles-identify","role-illustration.json and role-witness.json. Sum causal marker weights with exact fractions. The first logit changes by a multiple of 0, +1 or −1. The second is zero.")


def anchor_screen_evidence(add):
    """Check denominators, possible completions and measured replay separately."""
    a=read("anchor-profiles")
    panel=a["panels"]
    paired=read("prefix-balance")["panels"]
    photos=read("photo-match")["panels"]
    pages=read("page-onset")["panels"]
    def same(x,y):
        check(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-10),("grade query",x,y))
    check(a["contrast_order"]==["QP","PQ"] and set(panel)==set(paired)-{"familiar-VD","single-VD"} and
          len(panel)==12,"fixed-profile coverage")
    replayed=set()
    for name,v in panel.items():
        base=paired[name]
        n=v["requests"]
        f=v["fixed"]
        check((n,v["width"],v["groups"],f["budget"])==
              (base["requests"],base["width"],base["groups"],2*n),name)
        same(f["gain"],base["gain"])
        asks=[]
        for pair,slot,code in [("QP","second","101"),("PQ","first","010")]:
            p=f["profiles"][pair]
            d=base["crossed"][slot]
            same(d,p["fixed_input_H"])
            check(p["read"]==code and 0<=p["required"]<=p["for_either_total"]<=p["for_gain"]<=n,
                  (name,pair))
            check(p["low"]<=min(0,d)+1e-10 and p["high"]>=max(0,d)-1e-10 and
                  p["additional_C"]>=0 and p["additional_M"]>=0 and
                  re.fullmatch("[0-9a-f]{64}",p["mask"]),name)
            same(p["sufficient_retention_ratio"],1+(d+p["additional_M"])/f["gain"])
            asks.append(p["required"])
        check(sum(asks)==f["required"] and max(asks)<=f["touched"]<=min(n,sum(asks)),name)
        if "one_way" not in v:
            continue
        replayed.add(name)
        r=v["one_way"]
        h=r["plans"]["reverse"]
        xx=r["plans"]["reverse-same"]
        xy=r["plans"]["reverse-crossed"]
        check(r["records"]==n and h["inputs"]<=h["records"]<=n and
              h["H"]=={**xx["H"],**xy["H"]} and
              h["records"]==xx["records"]+xy["records"]-r["overlap"] and
              h["records"]==r["same_only"]+xy["records"]==r["crossed_only"]+xx["records"],name)
        # Separate earlier archives give full transition masses. Sum cell contributions
        # for all four pairs, with the two C grades exchanged for QP and PQ.
        if name in photos:
            q=photos[name]["exclude_opposite"]
            matrix=q["matrix"]
            factor=100/n
            same(r["gain"],q["gain"]*factor)
            check(v["exchange"] and h["inputs"]==h["records"] and r["inputs"]==n,name)
            for key,section in [("common","same_only"),("crossed","crossed_only")]:
                j=base[key]
                same(j["forward"]+j["reverse"],r[section]*factor)
        else:
            key=name.split("-")[0]
            q=pages[key]["exact" if name.endswith("-exact") else "score"]["stricter"]
            matrix=q["points"]["matrix"]
            factor=1
            same(r["gain"],q["points"]["gain"])
            check(not v["exchange"] and r["inputs"]==831 and n==834,name)
        for pair in ("PP","QQ","QP","PQ"):
            value=0
            for i,row in enumerate(matrix):
                for j,mass in enumerate(row):
                    m=(i if pair[0]=="P" else j)//2
                    c=(i if pair[1]=="P" else j)%2
                    value+=factor*mass*(m-c)
            same(h["H"][pair],value)
        same(h["H"]["PP"],q["points"]["P"])
        same(h["H"]["QQ"],q["points"]["Q"])
    check(replayed==set("fmseen7 fmnew7 poeval7 poevals poeval7-exact poevals-exact".split()),"reverse")
    for k,expected in [("fmseen7",(1088,306,14.1,115,10.6,115)),
                       ("fmnew7",(628,163,13.0,72,11.5,72)),
                       ("poeval7",(834,485,29.1,239,28.7,238)),
                       ("poevals",(834,501,30.0,223,26.7,223))]:
        p=panel[k]
        n=p["requests"]
        f=p["fixed"]["required"]
        h=p["one_way"]["plans"]["reverse"]
        r=h["records"]
        check((n,f,round(50*f/n,1),r,round(100*r/n,1),h["inputs"])==expected,k)
    add("Measured replay","How many reverse grades can affect four signed sums?",
        "115/1,088 (10.6%) and 72/628 (11.5%) on the two photo panels. For ANLS, 239 and 223 of 834 records (28.7% and 26.7%), representing 238 and 223 distinct document inputs. Six dense transition matrices reproduce all 24 signed sums.",
        "sec:fixed-anchors tab:anchor-main tab:anchor-reverse sec:anchor-screen",
        "anchor-profiles.json, panels → one_way → plans → reverse. Compare with photo-match.json, exclude_opposite.matrix and page-onset.json, stricter.points.matrix (both grades). Cell labels 2M+C. Query if any pair disagrees on part of (b,o]. Keep all original weights. This is an offline count on observed grades, including flagged calls.")
    add("Method","Minimum extra fixed-profile grades for exact signed differences",
        "306/2,176 and 163/1,256 on photos, 485/1,668 and 501/1,668 on pages (ANLS). The earlier six-reading grids omit 101 and 010. Separate eight-reading batches supply them for photos.",
        "tab:anchor-main sec:anchor-words tab:anchor-missing sec:anchor-screen",
        "anchor-profiles.json, fixed.profiles, QP and PQ. Count positive-length intersections with (b,1] and (0,o] separately. Each of two anchors can require a grade per record. A request may need both. Minimum under independent unknown grades after six known values. Different targets and timing need separate evidence.")
    for key,old,names in [("fmseen7",131,([-8,-11],16,12,21,[4,1])),("fmnew7",87,([-14,-8],8,16,24,[1,1]))]:
        p=panel[key]
        w=p["witnesses"]
        net,c2,minimum,plus,drop=names
        d=[1-t for t in net]
        check((w["ordinary"],w["net"],w["common_C"],w["need"],w["minimum_union"])==
              (old,net,c2,d,max(*d,sum(d)-c2)) and minimum==w["minimum_union"],key)
        same(100*old/p["requests"],p["fixed"]["gain"])
        for k,z in zip(a["contrast_order"],net):
            same(100*z/p["requests"],p["fixed"]["profiles"][k]["fixed_input_H"])
        for mode,count,final in (("add",plus,[1,1]),("drop",minimum,drop)):
            first=w[mode+"_tied"]
            other=w[mode+"_favor_M"]
            check({k:v for k,v in first.items() if k!="net"}=={k:v for k,v in other.items() if k!="net"} and
                  first["net"]==net and other["net"]==final and first["modified"]==count and
                  first["common"]==(old if mode=="add" else old-minimum),key)
    add("Partial identification","Can two identical pairs of anchor accuracies and gain counts imply opposite winners?",
        "On Familiar retain all 131 corrections and add 9 and 12 gains, giving (−8,−11) or (+1,+1). On Single retain all 87 and add 15 and 9 for (−14,−8) or (+1,+1). Removing 12 and 16 shared records respectively also permits either ranking.",
        "sec:fixed-anchors tab:anchor-cases sec:anchor-coverage",
        "anchor-profiles.json, witnesses for fmseen7 and fmnew7. Compare the tied and M-favoring completions separately within add and drop. The lower bound is max(d0,d1,d0+d1−c2). Hypothetical outcomes in QP,PQ order.")
    for key,limit in [("poeval7",46.23),("poevals",51.29)]:
        f=panel[key]["fixed"]
        top=100*max(p["sufficient_retention_ratio"] for p in f["profiles"].values())
        check(limit-.01<top<limit<52,key)
        for p in f["profiles"].values():
            check(p["fixed_input_H"]+.48*f["gain"]+p["additional_M"]<0,key)
    add("Conditional result","Sufficient common retention on two-page ANLS",
        "52% shared credit suffices for a C lead at both profiles for each reader. The maximum sufficient thresholds are below 46.23% and 51.29%. No overlap was measured.",
        "sec:fixed-anchors tab:anchor-missing sec:anchor-coverage",
        "anchor-profiles.json, fixed.profiles for poeval7 and poevals. For both profiles verify D + 0.48 G + A⁺ < 0 from fixed_input_H, gain and additional_M. Use unrounded thresholds. The condition is sufficient only.")


def prefix_pairing_evidence(add):
    """Recover each transition and both comparisons from linked gain states."""
    data=read("prefix-balance")
    panels=data["panels"]
    check(set(panels)==set(("fmseen7 fmnew7 familiar-PQ familiar-VD single-PQ single-VD "
                           "mheval3 mheval7 mceval3 mceval7 poeval7 poevals poeval7-exact poevals-exact").split()),"pairing coverage")
    def same(x,y):
        check(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-10),("pairing identity",x,y))
    for name,t in panels.items():
        u,v=t["common"],t["crossed"]
        a=b=w=first=second=g=0
        for z in (u,v):
            m=z["matrix"]
            check(len(m)==4 and all(len(row)==4 for row in m),name)
            same(m[1][2],z["forward"])
            same(m[2][1],z["reverse"])
            same(m[3][0],z["both_to_neither"])
            same(m[0][3],z["neither_to_both"])
            same(z["second"]-z["first"],z["shift"])
        for i in range(4):
            for j in range(4):
                mx,cx=divmod(i,2)
                my,cy=divmod(j,2)
                x=u["matrix"][i][j]
                check(x>=0,name)
                same(x,v["matrix"][2*mx+cy][2*my+cx])
                g+=x
                w+=x*(i!=j)
                a+=x*(my-mx)
                b+=x*(cx-cy)
                first+=x*(mx-cx)
                second+=x*(my-cy)
                same(int(i!=j),(abs((my-mx)+(cx-cy))+abs((my-mx)-(cx-cy)))/2)
        same(g,t["gain"])
        same(w,u["movement"])
        same(w,v["movement"])
        same(first,u["first"])
        same(second,u["second"])
        same(a,t["a"])
        same(b,t["b"])
        same(a+b,u["shift"])
        same(a-b,v["shift"])
        same(first+second,v["first"]+v["second"])
        check(max(abs(a),abs(b))<=t["group_lower"]+1e-10 and t["group_lower"]<=w+1e-10,name)
    add("Comparison and conclusion","What survives changing the pairing?",
        "Swapping C preserves whether either control changes, at every gain threshold. It exchanges direct switches with changes between neither and both. The 14 transition pairs give identical movement after exchange.",
        "sec:prefix-pairing tab:prefix-pairs","prefix-balance.json, all panels. For cells i=2M_X+C_X and j=2M_Y+C_Y send (i,j) to (2M_X+C_Y,2M_Y+C_X). Recompute movement and both shifts from the matrix. a+b uses the same mask and a−b matches nominal totals.")
    stats=data["precision"]
    check((stats["seed"],stats["draws"],stats["order"],len(stats["rows"]))==
          (261435,100000,95000,14),"paired family")
    same(stats["critical"]**2,53332800000/6460194917)
    terms=("a","b","skewed","balanced","change","overall_skewed","overall_balanced")
    for nm,key,expected in (("familiar","fmseen7",[51,48,-11,-8,3,117,68]),
                            ("single","fmnew7",[31,37,-8,-14,-6,67,23])):
        p=panels[key]
        u,v=p["common"],p["crossed"]
        n=p["requests"]
        check(p["equal_size"] and p["binary"] and p["width"]==288,nm)
        def count(x):
            y=round(x*n/100)
            same(y,x*n/100)
            return y
        points=(p["a"],p["b"],v["first"],v["second"],v["shift"],
                p["overall"]["crossed_first"],p["overall"]["crossed_second"])
        rows=[r for r in stats["rows"] if r["panel"]==nm]
        check([r["name"] for r in rows]==list(terms) and [r["count"] for r in rows]==expected,nm)
        for i,(r,x) in enumerate(zip(rows,points,strict=True)):
            check(count(x)==r["count"] and r["se"]>0,terms[i])
            same(r["point"],x)
            for sign,side in ((-1,"low"),(1,"high")):
                same(x+sign*stats["critical"]*r["se"],r[side])
            lo,hi=r["range"]
            check(lo<=count(x)<=hi,"freed grades")
            if i<2:check(lo>0 and r["low"]>0,"balance increases")
            if 2<=i<=4:check(r["low"]<0<r["high"],"matched uncertainty")
            if i in (2,3):check((hi<0)==(nm=="single"),"matched flag result")
            if i>=5:check(lo>0 and (r["low"]>0)==(i==5 or nm=="familiar"),"overall")
        raw=[count(x) for x in [p["gain"],u["first"],u["second"],u["forward"],u["reverse"],
                                v["forward"],v["reverse"],u["movement"],p["group_lower"]]]
        check(raw==([131,-59,40,22,1,0,0,92,84] if key=="fmseen7" else
                    [87,-45,23,16,0,0,1,61,54]),nm)
        gains,start,end,f,r,cf,cr,moved,lower=raw
        a,b,s,e,delta,os,oe=map(count,points)
        add("Abstract and comparison",f"{nm.capitalize()} with 18 rows, {gains} corrections in {n} requests",
            f"Changing to balanced nominal prefix sums adds {a} M and {b} C recoveries. Both lower limits and both minimum changes with freed flags are positive. Same mask {start:+d} to {end:+d}, matched totals {s:+d} to {e:+d}. Matched overall leads {os:+d} and {oe:+d}. The intervals on both matched gain contrasts and on their change ({delta:+d}) span zero.",
            "tab:prefix-pairs-main tab:prefix-pair-limits sec:prefix-pairing",
            f"prefix-balance.json, panels/{key}, precision/rows for {nm}. Convert points to counts by {n}/100. Retrospective family of 14, critical value from the 95000th joint maximum. Matching nominal sums treats all sites as visible.")
        add("Abstract and comparison",f"Changes on the same {nm} gains",
            f"Switches forward and reverse go from {f} and {r} to {cf} and {cr}. They supplied {2*(f-r)} of {end-start} units under the same mask, leaving {end-start-2*(f-r)}. Both pairings move {moved}. The grouped totals force at least {lower} and pooled totals {max(abs(a),abs(b))}.",
            "tab:prefix-pairs sec:prefix-pairing",
            f"prefix-balance.json, panels/{key}, compare common and crossed matrices on identical gain thresholds. Each direct switch has magnitude two. Take the larger absolute aggregate change for the pooled bound.")
    z=panels["familiar-VD"]
    check([round(z["crossed"][k]*z["requests"]/100) for k in ("first","second")]==[10,-2],"mixed")
    check(all(panels[k]["a"]<0 for k in ("poeval7","poevals")),"page signs")
    add("Scope of the comparison","How far does matching extend?",
        "Matching mixed prefix roles on the 22-row Familiar sample gives +10 then −2. Both document ANLS changes for M from P to Q are negative.",
        "tab:prefix-pairs sec:prefix-pairing",
        "prefix-balance.json, panels/familiar-VD/crossed, poeval7/a and poevals/a. Distinct executions or grades. The paired 18-row limits do not apply here.")


def factor_evidence(add):
    """Recompute the displayed counts and critical signs using the standard library."""
    from fractions import Fraction as F
    from itertools import permutations,product
    def load(where):
        return json.loads(gzip.decompress((DATA/(where+".json.gz")).read_bytes()))["examples"]
    def oriented(d,table):
        x,y=d["preview"]
        s=int(y<x if d["iteration"]%2 else y>x)
        check(s==d["slot"],"choice before reading grade")
        return [table[s][i] for i in range(len(table[s]))]
    def bits(k):return format(k,"03b")
    def key(i,j):return bits(i)+"-"+bits(j)
    margins=read("factor-contrasts")
    def signed(panel,gains,whole):
        runs=margins[panel]
        check(runs["primary"]==runs["exchange"],panel)
        for target,numbers in (("corrections",gains),("overall",whole)):
            r=runs["primary"][target]["signed_counts"]
            for i,j,c in ((1,4,"S-K"),(1,2,"S-J"),(4,2,"K-J")):
                if numbers[i] is None or numbers[j] is None:continue
                lo=numbers[i]-numbers[j]
                hi=numbers[7-j]-numbers[7-i]
                w=r["contrasts"][c]
                check([F(w[z]) for z in ("alone","removal","uniform","low","high")]==
                    [lo,hi,F(lo+hi,2),min(lo,hi),max(lo,hi)],panel+" context weights")
                if c=="S-K":
                    pp,qq=numbers[3]-numbers[4],numbers[1]-numbers[6]
                    check(lo+hi==pp+qq and r["pairings"]==
                        dict(PP=str(pp),QQ=str(qq),QP=str(lo),PQ=str(hi)),panel+" cancellation")
            if None in numbers:continue
            contributions=Counter()
            for order in permutations((1,2,4)):
                start=0
                for i in order:
                    contributions[i]+=numbers[start+i]-numbers[start]
                    start+=i
            check({k:F(r["uniform_marginals"][k]) for k in "KJS"}==
                  {k:F(contributions[i],6) for i,k in ((4,"K"),(2,"J"),(1,"S"))},"order means")
    first=[[4,14,2,5,7,15,16,8],[4,12,6,3,1,11,10,0]]
    for file,label,expected in (("fmseen7","familiar",(1088,131,803,751,33,123)),
                                ("fmnew7","single",(628,87,436,426,30,80))):
        examples=load("photo_match/"+file)
        # Slots for 010 and 101 have different meanings in the earlier 18-row experiments.
        n,ng,m,o,miss,union=expected
        check(len(examples)==n,label)
        for branch in ("primary","exchange"):
            rows=[]
            for row in examples:
                cols=oriented(row,first)
                ans=row[branch]["score"]
                rows.append([ans[j] if i not in (2,5) else None for i,j in enumerate(cols)])
            gains=[v for v in rows if v[0]==0 and v[7]==1]
            def counts(z):return [sum(t) if None not in t else None for t in zip(*z)]
            f,u=counts(gains),counts(rows)
            check((len(rows),len(gains),u[1],u[7],ng-f[1],sum(max(v[1],v[4]) for v in gains))==
                  expected,"comparison on the same questions "+label)
            signed(label,f,u)
        add("Abstract and introduction",label.capitalize()+" with 7B in 18 rows.",
            f"M at Q gets {m} right to O’s {o} ({m-o:+d}). It misses {miss} of {ng} corrections. M at Q or C at P succeeds on {union} of them.",
            "tab:photo-match-counts sec:factor-main","data/photo_match/"+file+".json.gz. On the same display read columns 4,14,7,8 if the first slot is selected, else 4,12,1,0. Count their union for the two middle columns when B fails and O succeeds.")
        if label=="familiar":
            check(u[7]==751 and u[7]-ng==620 and (n-u[7])>=57,"two margins")
            possible=[x for x in range(ng+1) if 0<=u[7]-143-x<=620 and 0<=665-(u[7]-143)<=n-u[7]]
            check(possible==list(range(132)),"all attainable counts")
            add("Two margins","Hypothetical recovery count for 010 given only margins on the original six-reading Familiar grid.",
                "Every count from 0 to 131 is attainable with 665 successes and 143 losses to O. Also stipulating 131 shared corrections forces zero.",
                "tab:anchor-cases sec:anchor-coverage","The Add row fixes the two margins and Shared. Keeping only the two margins leaves 608 successes inside O hits and 57 outside. Allocate 608−x among the 620 joint hits.")
    add("Marginal contributions","The six readings identify the relative contribution of suffix versus count changes.",
        "Familiar. On gains the endpoints are −8 and −11, mean −9.5 answers. Overall they are +68 and +117, mean +92.5.",
        "tab:prefix-pairs-main tab:factor-margins sec:factor-marginal",
        "factor-contrasts.json, familiar.primary, signed_counts. Compare 001 to 100 and 011 to 110 at the same thresholds. The uniform mean is half their sum, also half the sum under the two common masks.")
    check([F(margins["familiar"]["primary"][part]["signed_counts"]["contrasts"]["S-K"][k])
           for part in ("corrections","overall") for k in ("alone","removal")]==[-8,-11,68,117],"four endpoints")
    src=read("factor-inventory")
    inv=src["panel"]
    check(inv["pool"]["indexed"]-inv["pool"]["seen"]==inv["pool"]["eligible_images"]==4382,
          "distinct eligible photos")
    check(inv["selection"]==dict(candidates=1317,two=226,disjoint=226,requests=1808,pairs=226) and
          sum(inv["votes"].values())==452 and inv["rendered"]==904,"selection")
    dev=src["development"]
    check(dev["replays"]==180 and dev["strict"]==177 and dev["changed"]==3 and dev["all_tied"] and
          dev["minimum"]>.99 and round(100*dev["reserved"]/dev["total"],2)==81.28,"split replay")
    add("Three changes","A separate panel from the same sources, with an answer-informed construction.",
        "1,317 candidate combinations yield 226 pairs. Two cues × two polarities × two orders give 1,808 requests. The ungraded pair gives 177 of 180 equal first choices with the unsplit path.",
        "sec:factor-design sec:factor-compute","factor-inventory.json, panel, development. Rebuilding the enrollment requires the original licensed sources. See FACTOR.md. Split ties account for the three exceptions.")
    data=read("factor")
    rows=load("factor/fxtext7")
    check(data["pairs"]==226 and data["requests"]==len(rows)==1808,"new panel")
    groups=set()
    preview_errors=preview_ties=0
    chosen=[]
    for i,d in enumerate(rows):
        slots=oriented(d,first)
        check((d["group"],d["display"],d["iteration"])==(i//8,i//4%2,i%4),"request keys")
        groups.add(d["group"])
        preview_errors+=d["slot"]!=d["annotated"]
        preview_ties+=d["preview"][0]==d["preview"][1]
        chosen.append(slots)
    check(len(groups)==226 and preview_errors==data["preview"]["all"]["errors"]["count"]
          and preview_ties==data["preview"]["all"]["ties"]["count"],"all decisions")
    check(sum(r["minimum"]>=6 for r in rows)==175*8,"vote subset")
    check(all(d["primary"]==d["exchange"] for d in rows) and data["layouts"]["primary"]==
          data["layouts"]["exchange"],"exchange equality of selected fields")
    for field,report in data["difference"].items():
        if field=="membership":
            check(not any(report.values()),"gains under exchange")
        else:
            check(sum(sum(d["layout_diff"][field]) for d in rows)==report["all"],field)
    raw=data["layouts"]["primary"]
    main=raw["subgroups"]["all"]
    check(main["requests"]==len(rows) and main["pairs"]==len(groups),"panel sizes")
    def pick(r,cols,k):return tuple(r["primary"][k][i] for i in cols)
    yy=[pick(d,c,"score") for d,c in zip(rows,chosen)]
    eligible=[v for v in yy if not v[0] and v[7]]
    g=len(eligible)
    success=[sum(x) for x in zip(*yy)]
    hits=[sum(x) for x in zip(*eligible)]
    check(g>0 and hits[7]==g and hits[0]==0,"nonempty new gains")
    check(main["retained"]==dict(zip(map(bits,range(8)),hits)) and
          main["total"]==dict(zip(map(bits,range(8)),success)),"observed totals")
    signed("text",hits,success)
    check(Counter("".join(map(str,v)) for v in yy)==Counter(raw["patterns"]),"all response patterns")
    singles=[4,2,1]
    tests=[(4,2),(1,2),(4,1)]
    balanced=[(0,2),(1,3),(4,6),(5,7),(1,7)]
    for ids in product(range(2),repeat=6):
        name="".join(map(str,ids))
        found=[row["group"] for row,v in zip(rows,yy) if not v[0] and v[7] and
               tuple([v[i] for i in singles]+[1-v[7-i] for i in singles])==ids]
        check(raw["joint"][name]==dict(count=len(found),pairs=len(set(found))),"joint pattern "+name)
    def censor(v):
        on=(1-v[0])*v[7]
        n=sum(v[i] for i in singles)
        u=sum(v[7-i] for i in singles)
        z={"gain":on,"one":on*int(n>0),"two":on*int(not n and u>0),
           "three":on*int(not n and not u)}
        for i in singles:
            z["gain_"+bits(i)]=on*v[i]
            z["loss_"+bits(i)]=on*(1-v[7-i])
            z["exclusive_"+bits(i)]=on*v[i]*int(n==1)
            z["all_omissions_"+bits(i)]=on*v[i]*int(n==1)*(1-v[7-i])
        for i,j in tests:z[key(i,j)]=on*(v[i]-v[j])
        for i,j in balanced:z["all_"+key(i,j)]=v[i]-v[j]
        return z
    observed=Counter()
    lo,hi=Counter(),Counter()
    for d,cols,v in zip(rows,chosen,yy):
        observed.update(censor(v))
        calls=[(0,1) if a or b else (t,) for a,b,t in zip(pick(d,cols,"tie"),pick(d,cols,"cap"),v)]
        by_field=[censor(x) for x in product(*calls)]
        for name in by_field[0]:
            values_=[r[name] for r in by_field]
            lo[name]+=min(values_)
            hi[name]+=max(values_)
    check(all(raw["bounds"][k]==[lo[k],n,hi[k]] for k,n in observed.items()),"joint flag bounds")
    add("Eight readings","Ordinary corrections, all preview decisions retained.",
        f"Of 1,808 choices, {preview_errors} miss the annotated image and {preview_ties} tie. In bit order 000 through 111 the eight totals are "+", ".join(map(str,success))+
        f". On {g} gains they are "+", ".join(map(str,hits))+".",
        "tab:factor-cells tab:factor-slices sec:factor-main",
        "data/factor/fxtext7.json.gz, preview, primary and exchange. Between ordered preview scores take the larger for presence or the smaller for absence, ties first. Select 4,14,2,5,7,15,16,8 for the first slot and 4,12,6,3,1,11,10,0 for the second.")
    def row_values(k):return ", ".join(str(observed[k+bits(i)]) for i in singles)
    add("Which change works?","Counts, prefix and suffix in that order.",
        "Success on gains "+row_values("gain_")+". Exclusive single success "+row_values("exclusive_")+
        ". Loss after removal "+row_values("loss_")+". Success alone with all omissions failing "+row_values("all_omissions_")+
        ". Minimum successful size one, two or three gives "+", ".join(str(observed[x]) for x in ("one","two","three"))+".",
        "tab:factor-main tab:factor-omit tab:factor-grid",
        "factor.json, layouts.primary.support and joint. Use the three single successes followed by the complementary double failures. Recompute membership while freeing ties and caps.")
    passing=set()
    for i,j in tests:
        k=key(i,j)
        t=raw["limits"][k]
        check(t["value"]==100*observed[k]/len(rows),"all groups in mean")
        check(t["low"] is not None and t["se"]>0,"three nonconstant terms")
        radius=t["se"]*raw["bootstrap"]["critical"]
        check(max(abs(t["value"]-radius-t["low"]),abs(t["value"]+radius-t["high"]))<1.e-10,k)
        if t["low"]>0 and lo[k]>0:passing.add((i,j))
        if t["high"]<0 and hi[k]<0:passing.add((j,i))
        add("New primary comparisons",k+" on the same corrections.",
            f"{observed[k]:+d} answers. Nominal simultaneous 95% interval in points {t['value']:+.2f} [{t['low']:.2f}, {t['high']:.2f}]. Fixed-input count range [{lo[k]},{hi[k]}].",
            "tab:factor-tests sec:factor-test","factor.json, layouts.primary.limits and bounds, "+k+". Use all 226 groups. Exchange gives the same fields. The two checks are separate.")
    decisions=data["decision"]
    winners=[bits(i) for i in singles if all(i==j or (i,j) in passing for j in singles)]
    last=all((i,2) in passing for i in (4,1))
    check(decisions["grade_agreement"] and decisions["membership_agreement"] and
          decisions["supported_winner"]==winners and decisions["supported_prefix_last"]==last,"strict decision")
    add("Decision","Single changes beating both alternatives. Does prefix alone trail both others?",
        "Supported winners "+(", ".join(winners) if winners else "none")+". Supported prefix-last prediction "+("yes" if last else "no")+".",
        "tab:factor-tests sec:factor-test","factor.json, decision. Require two positive lower endpoints in the chosen orientation for each of the two checks and identical memberships and grades on exchange.")
    values=[observed["all_"+key(i,j)] for i,j in balanced]
    check(decisions["robust_preservation"]==(lo["gain"]>0 and hi["loss_010"]==0),"robust preservation")
    check(decisions["by_layout"]["primary"]["consistent"]==all(x>0 for x in values[:4]),"prefix balancing")
    add("Balancing the prefix","Net changes overall and losses on gains.",
        "For 000−010, 001−011, 100−110 and 101−111 the changes are "+", ".join(f"{x:+d}" for x in values[:4])+
        f". The last comparison loses {observed['loss_010']} of {g} gains. For 001−111 the net is {values[-1]:+d}.",
        "tab:factor-balance tab:factor-omit","factor.json, layouts.primary.subgroups.all.changes. Subtract all harms from improvements, then restrict to BO = 01 to read losses on gains.")
    for mode in ("fixed","reverse"):
        count=raw["profiles"]["screen"][mode]
        scores=margins["text"]["primary"]["screen"][mode]
        check(count["queried"]==scores["queried"],"query totals")
        for name,v in scores["points"].items():
            sub=name if mode=="fixed" else "reverse"
            check(F(v)*len(rows)==100*raw["profiles"]["dense"][sub][name]["net"],"lookup replay")
        add("Measured replay",mode.capitalize()+" signed comparisons on new photos.",
            f"{count['queried']} of {count['naive']} grades on {count['distinct_requests']} distinct requests. The anchor-only eligibility test leaves {count['eligible']} grades.",
            "tab:factor-screen tab:factor-profiles","factor.json, layouts.primary.profiles.screen and dense. Verify full-panel point totals against factor-contrasts.json, text.primary.screen. The experiment measured all cells.")


    # Compare unchanged control grades under the two eligible sets in the full grid.
    for label,b,o,m,c in (("QP",0,5,1,4),("PQ",2,7,3,6)):
        found={}
        parts=[]
        for state,old,new in (("kept",1,1),("lost",1,0),("added",0,1)):
            z=[v for v in yy if (1-v[0])*v[7]==old and (1-v[b])*v[o]==new]
            u=sum(v[m]*(1-v[c]) for v in z)
            w=sum(v[c]*(1-v[m]) for v in z)
            check(len(z)==raw["profiles"]["membership"][label][state]["count"],"fixed "+label+state)
            found[state]=(len(z),u,w)
            parts.append(f"{state} {len(z)} ({u} vs {w}, {u-w:+d})")
        for group,extra in (("ordinary","lost"),(label,"added")):
            x=raw["profiles"]["dense"][group][label]
            check(tuple(a+b for a,b in zip(found["kept"],found[extra]))==
                  (x["n"],x["wins"],x["losses"]),"recombine "+label)
        add("Changing anchors",label+" on old and new corrections with both control grades held fixed.",
            ". ".join(parts)+". Parentheses give M only, C only and their net.",
            "tab:factor-profiles tab:factor-sets sec:factor-screen",
            "factor.json, layouts.primary.patterns in 000 to 111 order. Compare 001 with 100 on corrections by 111 or 101 relative to 000. For PQ compare 011 with 110 on corrections by 111 relative to 000 or 010.")
    item="101101"
    cell=raw["joint"][item]
    bound=raw["bounds"]["joint_"+item]
    check(bound[1]==cell["count"] and bound[0]>0,"two successes and two removal failures")
    def joint_event(v):
        return (1-v[0])*v[7]*v[4]*v[1]*(1-v[3])*(1-v[6])
    off=[(r["group"],v) for r,v in zip(rows,yy) if joint_event(v)]
    check(len(off)==41 and sum(v[5] for _,v in off)==cell["count"]==40,"two individual passes and removal failures")
    check(all(not v[2] for _,v in off) and raw["joint"]["101111"]["count"]==1,"prefix alone on these gains")
    check(len(off)==read("agreement")["photos"]["two"]["counts"]["all"]["forward"],"direct switches")
    l=h=0
    for d,cols,v in zip(rows,chosen,yy):
        opts=[(0,1) if a or b else (t,) for a,b,t in zip(pick(d,cols,"tie"),pick(d,cols,"cap"),v)]
        flags=[joint_event(x) for x in product(*opts)]
        l+=min(flags)
        h+=max(flags)
    check(0<l<=len(off)<=h,"flag bounds on joint event")
    add("Single changes","Counts and suffix each work alone. Removing either breaks the joint success.",
        f"{len(off)} ordinary gains on {len(set(q for q,_ in off))} pairs. These are the forward switches. Across flag completions the number ranges from {l} to {h}.",
        "tab:factor-grid sec:factor-main sec:factor-needed","data/factor/fxtext7.json.gz and factor.json. Require 000,011,110 wrong and 111,100,001 right. Free tied or capped grades across all requests. In the observed grid add cells 101101 and 101111.")
    add("Single changes","Within that set, prefix alone fails and removing prefix skew preserves success.",
        f"{cell['count']} requests on {cell['pairs']} pairs in row 101, column 101. The attainable range is {bound[0]} to {bound[2]}.",
        "tab:factor-grid sec:factor-needed","factor.json, layouts.primary.joint.101101 and bounds.joint_101101. The two 101 labels refer to different triples of outcomes.")
    expenses=read("factor-cost")
    old=read("anchor-profiles")["panels"]
    for label,source in (("familiar","fmseen7"),("single","fmnew7"),
                       ("7B-ANLS","poeval7"),("Smol-ANLS","poevals"),("text",None)):
        for branch,x in expenses[label].items():
            check(x["requests"]*2==x["all"] and x["marginals"]==2*x["singles"] and
                  x["singles"]==x["removals"],label)
            check(x["combined"]==x["marginals"]+x["fixed"]-x["overlap"]==
                  x["marginals"]+sum(x["outside_by_cell"].values()),label)
            if source:
                check(x["fixed"]==old[source]["fixed"]["required"] and "replay" not in x,"older profile")
            else:
                for bit in (5,2):
                    m,c=(1,4) if bit==5 else (3,6)
                    n=sum(not (v[7] and not v[0]) and v[m]!=v[c] and
                          (not v[0] if bit==5 else v[7]) for v in yy)
                    check(n==x["outside_by_cell"][bits(bit)],"lookup outside ordinary gains")
                sparse=x["replay"]["combined"]
                check(x["singles"]==g and x["fixed"]==raw["profiles"]["screen"]["fixed"]["queried"] and
                      x["combined"]==sparse["grade_requests"],"measured lookup cost")
                check(all(v==margins["text"][branch]["corrections"][k]
                          for k,v in sparse["corrections"].items()),"uniform replay")
                check(sparse["fixed_points"]==margins["text"][branch]["screen"]["fixed"]["points"],
                      "combined fixed replay")
    q=expenses["familiar"]["primary"]
    check((q["marginals"],q["outside_by_cell"],q["combined"],q["all"])==
          (262,{"101":65,"010":126},453,2176),"Familiar combined plan")
    x=expenses["text"]["primary"]
    add("Computational scope","After six known readings, which further grades matter?",
        f"Familiar needs 262+65+126=453 out of 2,176. On Text, {x['combined']} of {x['all']} extra grades per layout reproduce the combined numerical target.",
        "tab:factor-cost sec:factor-cost","factor-cost.json, combined, marginals and outside_by_cell. The target uses the uniform-order contrasts on ordinary gains and two other signed contrasts fixing the prefix allocation even on the anchors. No runtime estimate.")


def hint_evidence(add):
    """Replay word routing, the ten sums, per-request envelopes and membership changes."""
    from itertools import product
    from hashlib import sha256
    history=read("hint-history")
    before=history["cases"]["original"]
    after=history["cases"]["command"]
    values=lambda t:[t["all"]["B"],t["all"]["O"],t["gains"],t["net"]]
    check((history["requests"],history["rows"],history["mask"])==(1088,9,"Q") and
          values(before)==[679,757,134,45] and values(after)==[819,870,59,5],"earlier command")
    add("Instruction","What did an older command change?",
        "The nine-row Q lookup replaces the selection clause. B 679 to 819, O 757 to 870. Gains 134 to 59 and the M minus C net on those gains +45 to +5.",
        "sec:hint-design tab:hint-command",
        "hint-history.json, cases.original and command. This execution also included P. Only Q is used here.")
    study=read("hint")
    choices=read("hint-choices")
    data=json.loads(gzip.decompress((DATA/"hint"/"hteval7.json.gz").read_bytes()))["examples"]
    labels=[format(i,"03b") for i in range(8)]
    modes=("primary","exchange")
    family=("B_A-B_N","OB_A-OB_N","P_N","Q_N","D_N","P_A","Q_A","D_A","I","I_absence-I_presence")
    check(list(family)==study["family"] and len(data)==2784 and study["physical"]==2*18*len(data),"hint records")
    check(study["decision"]["grade_agreement"] and study["decision"]["membership_agreement"],"layout validity")
    order=((4,14,2,5,7,15,16,8),(4,12,6,3,1,11,10,0))
    arms="UNAX"
    groups=study["layouts"]["primary"]["subgroups"]
    check(groups==study["layouts"]["exchange"]["subgroups"],"layout summaries")
    combined=groups["all"]
    # Each row gives B, O minus B, two signed counts, their shift and the gain.
    def row(y):
        b,s,_,ps,k,_,kp,o=y
        g=(1-b)*o
        p,q=g*(ps-k),g*(s-kp)
        return b,o-b,p,q,q-p,g

    def interval(call,cols):
        actual=[call["score"][j] for j in cols]
        candidates=product(*[(0,1) if call["tie"][j] or call["cap"][j] else (a,)
                             for a,j in zip(actual,cols,strict=True)])
        scores=list(map(row,candidates))
        return [(min(v),a,max(v)) for v,a in zip(zip(*scores,strict=True),row(actual),strict=True)]

    def sub(a,b):
        return a[0]-b[2],a[1]-b[1],a[2]-b[0]

    flow=[[0]*4 for _ in range(4)]
    parts=Counter()
    sizes=Counter()
    links=[]
    directions=[]
    first=[]
    for mode in modes:
        observed=study["layouts"][mode]
        intervals=[]
        record=[]
        for i in range(696):
            r=data[4*i:4*i+4]
            a,b=r[0]["preview"]
            choice=int(b<a if i%2 else b>a)
            check(all((t["group"],t["display"],t["iteration"],t["word"],t["slot"])==
                      (i//4,i//2%2,i%2,j,choice) for j,t in enumerate(r)),"word order and prediction")
            cols=order[choice]
            if mode=="primary":
                directions.append(choice)
                links.append((r[0]["annotated"]!=choice,a==b))
            for j in (0,1,2+choice,3-choice):
                record.append([r[j][mode]["score"][p] for p in cols])
            n=interval(r[1][mode],cols)
            h=interval(r[2+choice][mode],cols)
            change=sub(h[4],n[4])
            delta=[2*w for w in (change if i%2 else sub(n[4],h[4]))]
            intervals.append([sub(h[0],n[0]),sub(h[1],n[1]),*n[2:5],*h[2:5],change,delta,n[5],h[5]])
            if mode=="primary":
                u,v=record[-3],record[-2]
                old,new=2*u[0]+u[7],2*v[0]+v[7]
                flow[old][new]+=1
                name=("neither","arrivals","departures","retained")[2*int(old==1)+int(new==1)]
                sizes[name]+=1
                parts[name]+=change[1]
        check(len(record)==len(data),"physical continuation count")
        if mode=="primary":first=record
        else:check(record==first,"agreement by request and word")
        for key,column in zip((*family,"gain_N","gain_A"),zip(*intervals,strict=True),strict=True):
            triple=list(map(sum,zip(*column,strict=True)))
            check(triple==observed["bounds"][key],(mode,key,triple))
    check(sha256(bytes(directions)).hexdigest()==choices["slots_sha256"] and
          choices["checked"]==696 and choices["previews"]==348 and
          [sum(k) for k in zip(*links,strict=True)]==[choices["misses"],choices["ties"]],"hint preview replay")
    add("Selection","How is the hinted side chosen?",
        f"From 348 previews use 696 decisions on 174 pairs. Keep {choices['misses']} errors and {choices['ties']} requests with ties. Both layouts agree on selected grades.",
        "sec:hint-design tab:hint-shifts tab:hint-all",
        "hint-choices.json and data/hint/hteval7.json.gz. Compare the two differences in preview, take the higher for presence and lower for absence, first on ties. The opposite word changes no allocation.")
    def pos(v):
        return ("—" if v is None else f"{v:.2f}")
    for j,w in enumerate(arms):
        for sub in ("all","wrong_choice"):
            cases=[z for r,z in enumerate(first[j::4]) if sub=="all" or links[r][0]]
            vals=groups[sub]["texts"][w]
            S=sum(y[7] and not y[0] for y in cases)
            L=sum(y[0] and not y[7] for y in cases)
            check((S,L)==(vals["gain"]["count"],vals["loss"]["count"]),"membership")
            for k,on in (("overall",False),("on_gains",True)):
                subset=[y for y in cases if not on or y[7] and not y[0]]
                total=[sum(y[i] for y in subset) for i in range(8)]
                check(vals[k]["success"]==dict(zip(labels,total,strict=True)),"eight selected successes")
                if on:saved=total
                else:overall=total
            if sub=="all":
                add("Eight settings",f"Which answers count under wording {w}?",
                    f"B {overall[0]}, O {overall[7]}, gains {S}, losses {L}. Counts, prefix and suffix alone recover {saved[4]}, {saved[2]}, {saved[1]}. PP {saved[3]-saved[4]:+d}, QQ {saved[1]-saved[6]:+d} on the same gains.",
                    "tab:hint-levels tab:hint-all tab:hint-gains tab:hint-net-all tab:hint-net-gains",
                    "hint.json, layouts.primary.subgroups.all.texts."+w+". Compare with the same eight grades on all requests.")
    errors=groups["wrong_choice"]["texts"]
    add("Scope","How many corrections follow wrong predictions?",
        ", ".join(f"{w} {errors[w]['gain']['count']}" for w in arms)+
        ". A recovery fraction with no corrections is undefined.",
        "tab:hint-gains tab:hint-losses tab:hint-shifts",
        "hint.json, layouts.primary.subgroups.wrong_choice. The preview stays fixed and grading uses the designated answer under every wording.")
    a,b=[study["layouts"][m] for m in modes]
    q=a["bootstrap"]
    check((q["seed"],q["draws"],q["order"],q["contrasts"])==(261456,100000,95000,10),"matched draws")
    check(a["limits"]==b["limits"],"shared limits")
    assertions=study["decision"]
    signs={}
    for key in family:
        u,v=[layout["bounds"][key] for layout in (a,b)]
        ci=a["limits"][key]
        low,high=ci["low"],ci["high"]
        check(u[1]==v[1] and math.isclose(ci["value"],100*u[1]/696,abs_tol=1e-10),"scale")
        verdict=0
        if low is not None and high is not None:
            check(low<=ci["value"]<=high and ci["se"]>0,"bootstrap order")
            if min(u[0],v[0],low)>0:verdict=1
            if max(u[2],v[2],high)<0:verdict=-1
        check(assertions["supported_signs"][key]==verdict,"support for "+key)
        signs[key]=verdict
        note={-1:"negative",0:"unresolved",1:"positive"}[verdict]
        add("Ten comparisons","Direction of "+key+"?",
            f"{u[1]:+d} units. {pos(ci['value'])} points, simultaneous limits [{pos(low)}, {pos(high)}]. Flag ranges [{u[0]}, {u[2]}] and [{v[0]}, {v[2]}] units. Direction {note}.",
            "sec:hint-inference tab:hint-tests tab:hint-flags",
            "hint.json, layouts.*.limits and bounds, "+key+". Discrete extrema recompute all eight grades and membership jointly within a wording and request. The last comparison counts absence twice and subtracts presence twice.")
    decisions={k:all(x["bounds"]["gain_"+k][0]>0 for x in (a,b)) and
               [signs[t+"_"+k] for t in "PQD"]==[-1,1,1] for k in "NA"}
    att=signs["I"]==-1 and signs["D_A"]==signs["D_N"]==1
    check(assertions["reversal"]==decisions and assertions["attenuation"]==att and
          assertions["both"]==(signs["B_A-B_N"]==1 and signs["OB_A-OB_N"]==-1),"ten decisions")
    def status(decision):return "supported" if decision else "unresolved"
    add("Joint decisions","Which prespecified conclusions clear every check?",
        f"Better B together with smaller O advantage {status(assertions['both'])}. Reversal with N {status(decisions['N'])}, with A {status(decisions['A'])}. Attenuation {status(att)}.",
        "sec:hint-results tab:hint-tests tab:hint-flags",
        "hint.json, decision. Require both sign checks in both layouts. Unresolved means the stated directional conjunction did not pass, including cases where a reverse sign is supported.")
    turn=combined["turnover"]
    check(turn["N_to_A"]==flow and sum(parts.values())==turn["I"]["net"]==a["bounds"]["I"][1],"turnover")
    for k in ("retained","arrivals","departures","neither"):
        t=turn["parts"][k]
        check((t["count"],t["net"])==(sizes[k],parts[k]),"turnover "+k)
    old_gains=sum(flow[1])
    repaired=flow[1][2]+flow[1][3]
    check(repaired==sum(v[0] for u,v in zip(first[1::4],first[2::4],strict=True) if u[7] and not u[0]),"balanced on N gains")
    check(old_gains==sizes["departures"]+sizes["retained"] and repaired+flow[1][0]==sizes["departures"],"loss of eligibility")
    add("Same corrections","Which requests contribute to the change in shift?",
        ", ".join(f"{k} {sizes[k]} requests ({parts[k]:+d} units)" for k in ("retained","arrivals","departures"))+f". Total {sum(parts.values()):+d}. With the predicted word, B answers {repaired} of {old_gains} neutral gains correctly.",
        "sec:hint-transition tab:hint-flow tab:hint-turnover tab:hint-shifts",
        "hint.json, layouts.primary.subgroups.all.turnover. In N_to_A sum cells 10 and 11 of row 01 for the new B successes there. The sign for departures is already reversed. Each contribution in points shares the same denominator of 696. Descriptive.")


def neutral_evidence(add):
    from fractions import Fraction as F
    def packet(name):return json.loads(gzip.decompress((DATA/(name+".json.gz")).read_bytes()))
    source=read("neutral-page")
    links=read("neutral-links")
    check(links==json.loads((DATA/"neutral_page/links.json").read_bytes()),"drift record")
    preview=packet("preview")
    predictions=[int(y>x) for x,y in preview]
    check(Counter(predictions)=={0:425,1:409},"preview slots")
    def fmt(x):return "{:.3f}".format(float(x)) if x is not None else "constant"
    def part(u):return max(F(),u)
    for g in ("score","exact"):
        family=source["bootstrap"][g]
        check([family[x] for x in ("seed","draws","order","components","contrasts")]==
              [261492,100000,95001,173,28],"quota intervals")
    nominal=[]
    changes=[]
    resolved=Counter()
    for key,name in (("npeval7","Qwen 7B"),("npevals","SmolVLM2")):
        obj=source["panels"][key]
        raw=packet("neutral_page/"+key)["examples"]
        sizes=Counter(t["group"] for t in raw)
        ids=Counter(t["input_group"] for t in raw)
        check(len(raw)==834 and len(sizes)==173 and Counter(ids.values())=={1:828,2:3},name+" groups")
        check(len({r["display"] for r in raw})==184,"displays")
        check(predictions==[r["slot"] for r in raw] and sum(r["annotated"]!=r["slot"] for r in raw)==126,
              name+" orientation")
        for ratio,center in (("7",4),("3",13)):
            setting=obj[ratio]
            selected=[[center+d*(1-2*slot) for d in (0,1,3,2,4)] for slot in predictions]
            fields=("cap","tie","first","score","exact","length")
            check(all(x[f][4]==x[f][13] for x in raw for f in fields),"balanced copies")
            free=sum(x["cap"][j] or x["tie"][j] for x,v in zip(raw,selected) for j in v)
            check(free==setting["flags"]["free"]["marked"],"marked grades")
            for grade,h in (("score","ANLS"),("exact","exact")):
                y=setting[grade]
                credit=[[F(t[grade][j]).limit_denominator(100000) for j in row]
                        for t,row in zip(raw,selected,strict=True)]
                hits=[t["group"] for t,x in zip(raw,credit) if x[-1]>x[0]]
                check(y["positive"]==dict(records=len(hits),components=len(set(hits))),"positive")
                vals={}
                for drop in (False,True):
                    arr=[(t["group"],x) for t,x in zip(raw,credit) if not drop or ids[t["input_group"]]==1]
                    sizes_now=Counter(k for k,x in arr)
                    panel=y["without_repeats"] if drop else y
                    check(len(arr)==panel["records"]==(828 if drop else 834),"grade sample")
                    check(len(sizes_now)==panel["components"],"surviving groups")
                    w=[F(100,len(sizes_now)*sizes_now[k]) for k,x in arr]
                    for j,k in enumerate("BMCRO"):
                        for value,term in (("all",""),("kept","K")):
                            amount=sum(m*(x[j] if not term else part(min(x[j],x[4])-x[0]))
                                       for m,(_,x) in zip(w,arr))
                            check(abs(panel[value][k]-float(amount))<1.e-10,(key,ratio,h,value,k))
                            vals[term+k]=amount
                    for t in ("RO","MC","MR","RC","KMC","KMR","KRC"):
                        z=t[:-2]
                        net=vals[z+t[-2]]-vals[z+t[-1]]
                        check(abs(panel["effects"][t]-float(net))<1.e-10,(name,t,drop))
                        if not drop:
                            cell=y["intervals"][t]
                            check(abs(cell["value"]-float(net))<1.e-10,"bootstrap center")
                            lo,hi=map(F,cell["bounds_exact"])
                            check(lo<=net<=hi and list(map(float,(lo,hi)))==cell["bounds"],"regrading")
                            sign=cell["direction"]
                            if cell["low"] is None:
                                check(sign is None and cell["high"] is None,"constant")
                            else:
                                want=int(lo>0 and cell["low"]>0)-int(hi<0 and cell["high"]<0)
                                check(sign==want and cell["low"]<=cell["value"]<=cell["high"],"direction")
                for prefix,field in (("","all"),("K","kept")):
                    names=[prefix+t for t in (("MC","MR","RC") if prefix else ("RO","MC","MR","RC"))]
                    item=y["intervals"]
                    reversal={item[prefix+k]["direction"] for k in ("MC","MR")}=={-1,1}
                    check(y["reversal"][field]==reversal,"reversal")
                    check(not reversal,"no resolved reversal on the page inputs")
                    for term in names:
                        s=item[term]
                        if s["direction"]:
                            check(term in ("MC","MR","KMC","KMR") and s["direction"]==-1,"supported orders")
                            resolved[grade]+=1
                        if term in ("KMC","KMR") and grade=="score":
                            check(s["direction"]==-1 and s["high"]<0 and s["bounds"][1]<0,"primary page contrast")
                            nominal.append(-s["value"])
                        delta=y["without_repeats"]["effects"][term]-s["value"]
                        changes.append(abs(delta))
                        check(y["without_repeats"]["components"]==173,"drop groups")
                    values=", ".join(v+" "+fmt(y[field][k]) for k,v in sorted(source["codes"].items(),key=lambda pair:pair[1]))
                    stats=" / ".join(t+" "+fmt(item[t]["value"])+" sign "+str(item[t]["direction"]) for t in names)
                    add("Original page questions",name+", "+ratio+" to 1, "+h+", "+field,
                        f"{len(hits)} positive records over {len(set(hits))} groups. Points over 173 groups. "+
                        values+". Differences and decisions "+stats+". Opposite resolved M comparisons "+str(reversal)+".",
                        "sec:neutral-pages tab:neutral-levels tab:neutral-tests",
                        "neutral-page.json, panels."+key+"."+ratio+"."+grade+". Orient five entries by the saved likelihoods and average within groups, with eligibility recomputed from both anchors.")
        t=links[key]
        check(t["fractions"]["verified"]==15012,(key,"raw fractions"))
        for mode,n in (("both",7),("selected",4)):
            u=t[mode]
            check(u["traces"]["rows"]==831*n and u["grades"]["rows"]==834*n,(name,"physical matches"))
            check(u["traces"]["fingerprints"]==831*(3 if mode=="both" else 2),"logit coverage")
        add("Original page questions",name+" matched 7 to 1 generations",
            "With both directions, "+str(t["both"]["traces"]["tokens"])+" differing token sequences among 5,817. "+
            str(t["selected"]["grades"]["score"])+" ANLS differences among 3,336 chosen grades. Full-layout marks "+
            str(obj["all_flags"]["free"]["calls"])+" of 14,958 generations.",
            "tab:neutral-traces tab:neutral-grades tab:neutral-marks",
            "neutral-links.json, "+key+". Compare the common 7 settings and the four corresponding to the preview. Raw tokens remain outside the export. See neutral-page.json for flag counts.")
    check(len(nominal)==8 and len(changes)==56 and max(changes)<.08 and
          resolved=={"score":14,"exact":8},"page decision counts")
    add("Original page questions","Two suffix conventions over two quotas and two readers",
        f"On retained ANLS credit 100 and 101 lead 001 by {min(nominal):.2f} to {max(nominal):.2f} points across all eight comparisons. "
        "14 of 28 ANLS differences and 8 of 28 exact differences clear both checks. No resolved reversal or 101 advantage over 111. "
        f"The largest absolute change on removing all six repeated records is {max(changes):.5f} points.",
        "sec:additional sec:neutral-pages tab:neutral-tests",
        "neutral-page.json, panels.*.*.*.intervals and without_repeats.effects. Use separate whole-component families and regrading ranges within each metric. KMC and KMR record the opposite sign.")


def visibility_precision(add,tests,group,obs):
    from fractions import Fraction as F
    law=read("visibility-limit")
    cert=read("visibility-certificate")
    batches=json.loads((DATA/"visibility/integration.json").read_bytes())
    check(len(batches)==64 and cert["names"][1]=="familiar_QQ","simulation sizes")
    exact=[]
    for j,(name,c) in enumerate(zip(cert["names"],cert["cuts"],strict=True)):
        part,term=name.split("_")
        net=0
        var=F(0)
        for panel,b in obs.items():
            if panel!=part and part!="pool":continue
            x=[group[panel,i][term] for i in range(len(b))]
            net+=sum(x)
            var+=sum(k*k for k in x)-F(sum(x)**2,len(b))
        t=law["by_term"][name]
        check(var>0 and net==tests["terms"][name]["value"]==t["x"] and F(t["var"])==var,name)
        check(F(t["threshold"])==net**2/var and c*c<F(17,2)*var<=(c+1)**2,name+" cutoff")
        check([sum(v["counts"][j][k] for v in batches) for k in (0,1)]==[t["strict"],t["inclusive"]],name)
        check(sum(int(F(b["square"])*F(b["variances"][j])<net*net) for b in batches)==t["passes"],name+" batch decisions")
        exact.append(c*c/var)
    bound=max(exact)
    check(bound==F(88215312918,10408863965) and exact.index(bound)==11,"lattice")
    check(bound*F(1152,17)<(24-F(352,10000))**2,"residual endpoint")
    t=law["by_term"]["familiar_QQ"]
    m=[F(b["square"])*F(b["variances"][1])-24**2 for b in batches]
    check([sum(v<0 for v in m),m.count(0),sum(v>0 for v in m)]==[51,11,2],"borderline")
    check(t["strict"]==6100606 and t["inclusive"]==6108684 and t["limits"]==[952870688,953567044],"strict probability")
    check(t["strict_lower"]==945099521 and cert["strict"]["familiar_QQ"][0]==950743303 and
          cert["strict"]["U_QQ"][1]==872404389 and len(cert["edges"])==14,"probability bounds")
    q=tests["terms"]["familiar_QQ"]
    check(abs(24-math.sqrt(F(q["rad_sq"]))-.0028227197)<1.e-9,"original endpoint")
    add("Cue visibility","Separate numerical integration from data uncertainty",
        "The original lower endpoint for Familiar QQ is about 0.00282. In 64 further batches it is positive in 51, equal to zero in 11 and negative in two. The other decisions stay fixed. With exact scales, 6,100,606 of 6,400,000 maxima are strictly below the threshold and another 8,078 tie.",
        "tab:visibility-frequency sec:visibility-integration","visibility-limit.json and data/visibility/integration.json. Recompute the effect and conditional variance from all pair totals, including zeros. Compare the recorded order statistic times its variance as a fraction.")
    add("Cue visibility","Empirical band with known variances",
        "Familiar QQ has conditional variance 1152/17, threshold 17/2 and a strict probability bounded below by 0.950743303. Cutoff 12 gives the maximum squared ratio 88215312918/10408863965. The limiting lower endpoint exceeds 0.0352 requests.",
        "sec:visibility-tree tab:visibility-edges","visibility-certificate.json records the independently checked tree calculation. Compute each integer cutoff from the pair totals and bound the limiting quantile by the largest ratio.")


def mixture_evidence(add,menus,counts):
    from fractions import Fraction as F
    mix=read("visibility-mixture")
    grid={}
    for (tag,word,candidate),opts in menus.items():
        cell=mix["cells"][tag][word][candidate]
        def bottom(f):
            return sum(min(f(*v) for v in choices) for choices in opts)
        frac=F(cell["fraction"])
        check(bottom(lambda g,h,k:g)==cell["least_g"]>0,"positive denominator")
        check(bottom(lambda g,h,k:h)==cell["least_h"] and bottom(lambda g,h,k:k)==cell["least_k"],"group minima")
        check(bottom(lambda g,h,k:k*frac.denominator-g*frac.numerator)==0,"sharp share")
        check(bottom(lambda g,h,k:h+2*k)==cell["least_triple"],"triple payoff")
        if candidate=="101":
            check(frac>0 and bottom(lambda g,h,k:h+11*k)>=0,"common price")
        grid[tag,word,candidate]=frac
    check(len(grid)==16 and min(v for k,v in grid.items() if k[2]=="101")==grid["U","with","101"]==F(1,37),"site fractions")
    check(min(v for k,v in grid.items() if k[2]=="100")==grid["single","without","100"]==F(-5,41),"count fractions")
    s=counts["single","both","without"]
    check([s["MC"],s["MCk"]]==[18,1],"price impossible")
    # For U with the named cue keep the joint triples. Testing the
    # three one-dimensional extrema separately is insufficient.
    live={(0,0,0)}
    for choices in sorted(menus["U","with","101"],key=len):
        if choices!={(0,0,0)}:
            live={(g+a,h+b,k+c) for g,h,k in live for a,b,c in choices}
    check({(37,-10,1),(24,-11,1)}<=live and (37,-11,1) not in live,"joint witnesses")
    check(min(h+11*k for g,h,k in live)==0 and all(k>0 for g,h,k in live),"attained price")
    add("Cue visibility","Mixtures of panels and polarities",
        "101 minus 001 keeps at least 1/37 more of the gains as a fraction of all gains under whole-cue readmission and flagged grades. The minimum for 100 minus 001 is −5/41. All eight denominators stay positive.",
        "sec:visibility-mixture tab:visibility-mixture","visibility-mixture.json. Build cue supports over two displays. For each proposed a/b take the sum of independent cue minima of bk−ag. This must equal zero. Extremes allow concentrating all weight in a single cell.")
    add("Cue visibility","Pairwise price and joint attainability",
        "The smallest common price is 12 for 101 against 001. U with admits (37,−10,1) and (24,−11,1) but excludes (37,−11,1). No price ≥1 works for 100 because the aligned Single absence cell is already down 18 overall and one on gains.",
        "sec:visibility-mixture tab:visibility-mixture","Sum full cue supports in U with. Test the minimum of h+11k over all eight cells. This is a pairwise comparison.")


def hard_page_evidence(add):
    """Check the components directly, with independent endpoint sensitivity."""
    from fractions import Fraction as F
    from itertools import product
    packet=read("hard-page")
    tables=read("hard-page-tables")
    raw=json.loads(gzip.decompress((DATA/"preview.json.gz").read_bytes()))
    slots=[int(y>x) for x,y in raw]
    names=("000","001","Keep","H","101","X","111","Z")
    index=((4,14,7,16,15,6,8,5),(4,12,1,10,11,2,0,3))
    both=("X-H","Z-H","H-111","X-101","X-Keep","Z-111","X-Z")
    keep=tuple("kept."+x for x in both)
    terms=both+tuple(x for x in keep if "111" not in x)
    boot=packet["bootstrap"]
    check(packet["terms"]==list(terms) and len(terms)==12,"page comparisons")
    check([boot[k] for k in ("draws","order","seed","contrasts","components")]==
          [100000,95001,26122017,24,173],"page resampling")
    def policy(a,b,o):
        return min(max(0,a-b),max(0,o-b))
    def orient(r,k):
        return {a:F(r[k][i]).limit_denominator(100000) for a,i in zip(names,index[r["slot"]])}
    def number(x,signed=False,d=2):
        if x is None:return "--"
        a=round(float(x),d) or 0.
        return "$"+("+" if signed and a>0 else "")+format(a,"."+str(d)+"f")+"$"
    def band(lo,hi):
        if lo is None and hi is None:return "--"
        return "$["+number(lo).strip("$")+","+number(hi).strip("$")+"]$"
    cells={k:[v for v in t["rows"] if type(v) is list] for k,t in tables.items()}
    cols=[[("Hard" if a=="H" else a)] for a in names]
    family=[]
    skipped=[]
    marks=[]
    link=None
    for key,model in (("hpeval7","7B"),("hpevals","Smol")):
        rawfile="data/hard_page/"+key+".json.gz"
        rows=json.loads(gzip.decompress((ROOT/"reproduction"/rawfile).read_bytes()))["examples"]
        panel=packet["panels"][key]
        layout=[tuple(r[k] for k in ("group","display","iteration","input_group","slot","annotated")) for r in rows]
        if link is None:link=layout
        check(layout==link and slots==[r["slot"] for r in rows] and
              sum(r["slot"]!=r["annotated"] for r in rows)==126,"page choices")
        freq=Counter(r["input_group"] for r in rows)
        check(Counter(freq.values())=={1:828,2:3} and len(layout)==len(set(layout))==834,"input map")
        for size,kind in ((8,"flags"),(18,"all_flags")):
            seen={}
            counts=Counter()
            for r in rows:
                idx=index[r["slot"]] if size==8 else range(18)
                flags=[(r["first"][i],r["tie"][i],r["cap"][i],
                        r["length"][i]==32 and not r["cap"][i],
                        r["tie"][i] or r["cap"][i]) for i in idx]
                check(seen.setdefault(r["input_group"],flags)==flags,"shared response flags")
                if any(a[-1] for a in flags):counts[r["group"]]+=1
            call=[sum(v[i] for seq in seen.values() for v in seq) for i in range(5)]
            affected=[sum(any(v[-1] for v in seq) for seq in seen.values()),sum(counts.values()),len(counts)]
            marks.append([model,size,size*831,*call,*affected])
            check(call==[panel[kind][k]["calls"] for k in ("first","tie","cap","stop32","free")],"marks")
        for grade in ("score","exact"):
            for drop in (False,True):
                sub=[r for r in rows if not drop or freq[r["input_group"]]==1]
                count=Counter(r["group"] for r in sub)
                check(len(count)==173 and len(sub)==834-6*drop,"component weights")
                s=panel[grade]["without_repeats"] if drop else panel[grade]
                total,good,up,down=Counter(),Counter(),Counter(),Counter()
                outer={t:[F(),F()] for t in both+keep}
                for r in sub:
                    w=F(100,173*count[r["group"]])
                    z=orient(r,grade)
                    q={k:policy(a,z["000"],z["111"]) for k,a in z.items()}
                    for k in names:
                        total[k]+=w*z[k]
                        good[k]+=w*q[k]
                    for tag in both+keep:
                        u,v=tag.split(".")[-1].split("-")
                        m=q if tag in keep else z
                        diff=w*(m[u]-m[v])
                        up[tag]+=max(0,diff)
                        down[tag]+=max(0,-diff)
                    if drop or grade!="score":continue
                    free={k for k,i in zip(names,index[r["slot"]]) if r["tie"][i] or r["cap"][i]}
                    # At fixed candidates the signed overlap is monotone in each anchor.
                    # When the second candidate is O, the deficit is max(0,o-max(a,b)).
                    for pair in both:
                        x,y=pair.split("-")
                        active=sorted(free.intersection(("000","111",x,y)))
                        observed,credit=[],[]
                        for bits in product((0,1),repeat=len(active)):
                            b=z|dict(zip(active,bits))
                            observed.append(b[x]-b[y])
                            credit.append(policy(b[x],b["000"],b["111"])-policy(b[y],b["000"],b["111"]))
                        for t,v in ((pair,observed),("kept."+pair,credit)):
                            outer[t][0]+=w*min(v)
                            outer[t][1]+=w*max(v)
                for code,values in (("all",total),("kept",good),("gains",up),("losses",down)):
                    check(values=={k:F(v) for k,v in s["estimates_exact"][code].items()},key+code)
                for col,a in zip(cols,names):col.extend([number(total[a]),number(good[a])])
                if drop or grade!="score":continue
                check(outer=={k:list(map(F,v)) for k,v in s["outer_exact"].items()},"endpoint ranges")
                for t in terms:
                    e=s["intervals"][t]
                    net=up[t]-down[t]
                    lo,hi=outer[t]
                    check(net==F(e["value_exact"]) and lo<=net<=hi,"page estimate")
                    if e["se"] is None:
                        direction=None
                        check(e["low"] is e["high"] is None,"constant")
                    else:
                        width=boot["critical"]*e["se"]
                        check(max(abs(e["low"]-float(net)+width),abs(e["high"]-float(net)-width))<2e-10,"limits")
                        direction=int(e["low"]>0 and lo>0)-int(e["high"]<0 and hi<0)
                    check(direction==e["direction"],"joint sign")
                    sign={1:"$+$",-1:"$-$",0:"open",None:"c"}[direction]
                    text=t.split(".")[-1].replace("H","Hard").replace("-"," minus ")
                    family.append([model,"Kept" if t in keep else "All",text,number(up[t]),number(down[t]),
                        number(net,True),number(e["se"],d=3),band(e["low"],e["high"]),band(lo,hi),sign])
                    limits="constant" if direction is None else f"band [{e['low']:.3f}, {e['high']:.3f}]"
                    add("All sites on one page",model+" "+text+(" on corrections" if t in keep else " overall"),
                        f"{float(net):+.3f} ANLS points, {limits}, regrading [{float(lo):.3f}, {float(hi):.3f}]. "+e["status"].capitalize()+".",
                        "sec:hard-page sec:hard-joint tab:hard-page-levels tab:hard-page-family",
                        rawfile+", orient by preview.json.gz. Equal component averages. Compare hard-page.json, panels."+key+".score.intervals."+t+".")
        for arm in ("H","Z"):
            a,b=panel["score"],panel["exact"]
            line=[model,"Hard" if arm=="H" else arm]
            for info in (a,b):
                loss=info["kept"]["111"]-info["kept"][arm]
                check(abs(loss-info["forfeited"][arm])<1e-11 and loss>=0,"forfeit")
                line.extend([number(info["kept"]["111"]),number(info["kept"][arm]),number(info["forfeited"][arm])])
                if info is a:
                    l,h=info["outer"]["kept."+arm+"-111"]
                    line.append(band(-h,-l))
            skipped.append(line)
        add("All sites on one page",model+" flagged calls and repeated references",
            f"{marks[-2][7]} of {831*8} oriented calls are tied or capped. The original 834 references and the 828 after dropping duplicates cover 173 components.",
            "sec:hard-page tab:hard-page-flags tab:hard-page-forfeits tab:hard-page-levels",
            rawfile+", group by input_group for call counts. Remove all references to repeated inputs before recomputing group weights.")
    for key,v in (("levels",cols),("family",family),("forfeits",skipped),("flags",marks)):
        check(v==cells["hard-page-"+key],"hard page table "+key)


def site_credit_evidence(add):
    """Use only the three raw actions of each all-sites batch, and verify all three displays."""
    from fractions import Fraction as F
    from itertools import product
    packet=read("site-credit")
    tables=read("site-credit-tables")
    summary=read("site-margins")
    photo_packet=read("hard-photo")
    page_packet=read("hard-page")
    check([packet[k] for k in ("denominator","draws","order","seed")]==[180,100000,99446,26122053],"site design")
    raw=json.loads(gzip.decompress((DATA/"preview.json.gz").read_bytes()))
    slots=[int(y>x) for x,y in raw]
    def row(o,z,h):
        g=max(h-o,0)
        i=min(max(z-o,0),g)
        return (o,z,h,g,i,max(z-o,0)-i,max(o-h,0),max(o-z,0),max(h-z,0),
                h-o,(z-o)-(h-z),i-(g-i))
    keys=("O","Z","Hard","G","R","extra","lost_h","lost_z","h_over_z","D","N","C")
    def pct(a,n):
        if a in (0,n):return str(100*a//n)
        if 10000*min(a,n-a)<n:return "$<0.01$" if a*2<n else "$>99.99$"
        y=round(F(10000*a,n))
        return f"{y//100}.{y%100:02d}"
    level_rows=[]
    interval_rows=[]
    main_rows=[]
    observed_cues=json.loads((DATA/"visibility"/"observations.json").read_bytes())
    check(observed_cues["order"]=="designated positive then partner","cue order")
    shares={}
    group_tags=[("photos","Photos",3132,557),("hpeval7","Pages 7B",834,173),("hpevals","Pages Smol",834,173)]
    check(set(packet["panels"])=={t[0] for t in group_tags},"site panels")
    for key,label,size,groups in group_tags:
        photo=key=="photos"
        file="hard_photo/hfeval7" if photo else "hard_page/"+key
        raw=json.loads(gzip.decompress((DATA/(file+".json.gz")).read_bytes()))["examples"]
        if photo:raw=raw[1088:]
        p=packet["panels"][key]
        sizes=Counter(r["group"] for r in raw)
        check(size==p["records"]==len(raw) and groups==len(sizes)==p["pairs" if photo else "components"],"site sizes")
        if photo:check(set(sizes)==set(range(136,693)),"site evaluation pairs")
        else:check(set(sizes)==set(range(173)),"site components")
        by_group={g:Counter() for g in sizes}
        previous=Counter()
        weights=Counter()
        marks=misses=0
        priors=Counter()
        threshold_cells={g:Counter() for g in sizes}
        cue_groups={i:set() for i in (False,True)}
        cue_counts={i:Counter() for i in (False,True)}
        cue_rows=Counter()
        examples={199:[],235:[]}
        wrong_choice=set()
        freed_group=set()
        for j,r in enumerate(raw):
            g=r["group"]
            w=F(1) if photo else F(100,groups*sizes[g])
            if photo:
                a,b=r["preview"]
                selected=int(a>b if r["iteration"]%2 else a<b)
                record=r["primary"]
            else:
                selected=slots[j]
                record=r
            check(r["slot"]==selected,"site orientation")
            misses+=int(selected!=r["annotated"])
            pos=(0,3,10) if selected else (8,5,16)
            y=[F(record["score"][i]).limit_denominator(100000) for i in pos]
            free=[record["tie"][i] or record["cap"][i] for i in pos]
            for arm,a in zip(("O","Z","Hard"),free):priors[arm]+=a
            marks+=int(any(free))
            if selected!=r["annotated"]:wrong_choice.add(g)
            if any(free):freed_group.add(g)
            if photo and g in (199,235):
                check(selected==r["annotated"] and not any(free),"example prediction and flags")
                examples[g].append((r["display"],r["iteration"],tuple(int(v) for v in (y[0],y[2],y[1]))))
            basic=row(*y)
            grid=sorted(set(y)|{0,1})
            # Threshold the linked grades into eight cells. Altering any one while
            # preserving every two-way margin forces opposite changes on all neighbours.
            for low,high in zip(grid,grid[1:]):
                cell=tuple(int(value>=high) for value in (y[0],y[2],y[1]))
                threshold_cells[g][cell]+=(high-low)*w
            if photo:
                tag,first=("single",136) if g<293 else ("two",293) if g<519 else ("U",519)
                cue,polarity=divmod(r["iteration"],2)
                owner,codes=observed_cues["panels"][tag][g-first][cue]
                check(owner^polarity^r["display"]==r["annotated"],"cue orientation")
                supported=codes==["YN","YN"]
                cue_groups[supported].add(g)
                cue_counts[supported].update({"n":1,"G":basic[3],"J":basic[4],"U":basic[4]+basic[5]})
                cue_rows[g,cue]+=1
            choices=[grid if v else [x] for v,x in zip(free,y)]
            support=[row(*option)[-3:] for option in product(*choices)]
            for t,value in zip(keys,basic,strict=True):
                weights[t]+=w*value
                by_group[g][t]+=value
            for t,col in zip(keys[-3:],zip(*support,strict=True),strict=True):
                previous[t,"low"]+=w*min(col)
                previous[t,"high"]+=w*max(col)
        c={t:F(x) for t,x in p["counts"].items()}
        check(misses==p["preview_errors"] and marks==p["marked"],label+" errors")
        check({a:c[a] for a in keys}==weights,label+" levels")
        for field,x,y in (("gross_share",c["R"],c["G"]),("net_share",c["Z"]-c["O"],c["D"])):
            check((field in c)==(y>0) and (y<=0 or c[field]*y==x),label+" percentages")
        if photo:
            q4={g for g,n in sizes.items() if n==4}
            matches=q4-wrong_choice
            unmarked=matches-freed_group
            check([len(q4),len(matches),len(unmarked)]==[331,316,260],"candidate eligibility")
            shortlist=sorted((g,by_group[g]["R"]) for g in unmarked if
                             [by_group[g][k] for k in ("O","Hard","Z","G")]==[3,4,3,1])
            check(shortlist==[(199,1),(235,0),(284,0),(288,0)],"worked example candidates")
            check(tuple(next(g for g,r in shortlist if r==retained) for retained in (1,0))==(199,235),
                  "first example per outcome")
            for k,want in ((199,("1011","1111","1110")),(235,("1110","1111","1110"))):
                eg=examples[k]
                check([(d,i) for d,i,y in eg]==[(0,0),(0,1),(1,0),(1,1)],"example order")
                actual=tuple("".join(str(y[i]) for d,j,y in eg) for i in range(3))
                check(actual==want and [v.count("1") for v in actual]==[3,4,3],"example scores")
                check(by_group[k]["G"]==1 and by_group[k]["R"]==int(k==199),"example overlap")
            add("Introduction","Can the same policy totals hide different repairs?",
                "The O, Hard and Z hits for group 199 are 1011, 1111, 1110. For 235 they are 1110, 1111, 1110. "
                "In each group all four previews match and all twelve grades are unflagged.",
                "sec:intro sec:hard-photo",
                "reproduction/data/hard_photo/hfeval7.json.gz, examples with group 199 and 235. In export order "
                "use primary.score, tie and cap at indices (8,16,5) for slot zero or (0,10,3) for slot one. "
                "Both groups give 3, 4 and 3 hits. Only in 199 does Z also correct the single error of O. "
                "Selected after scoring for illustration.")
            prev=photo_packet["panels"]["evaluation"]
            findings=summary["C"]
            check(c["G"]==prev["contrasts"]["Hard-111"]["all"]["win"],"gross gains")
            check(c["h_over_z"]==prev["contrasts"]["Z-Hard"]["all"]["loss"],"missed gains bound")
            lower=c["G"]-2*c["h_over_z"]
            cost=priors["O"]+2*priors["Z"]+priors["Hard"]
            check(lower==findings["credit_lower"]==205 and cost==findings["penalty"]==200 and
                  c["R"]>=findings["recovered_lower"]==297,"summary proof")
            # Descriptive consequence of only the three pooled two-way tables.
            total=prev["n"]["all"]
            hit={k:prev["hits"][k]["all"] for k in ("111","Hard","Z")}
            hz=hit["Hard"]-prev["contrasts"]["Z-Hard"]["all"]["loss"]
            win,extra=[prev["contrasts"][k+"-111"]["all"]["win"] for k in ("Hard","Z")]
            feasible=[]
            for q in range(total+1):
                wrong=(q,win-q,extra-q,total-hit["111"]-win-extra+q)
                right=tuple(x-y for x,y in zip(
                    (hz,hit["Hard"]-hz,hit["Z"]-hz,total-hit["Hard"]-hit["Z"]+hz),wrong,strict=True))
                check(wrong==(q,389-q,356-q,201+q) and
                      right==(2404-q,q-297,q-294,373-q),"three binary tables")
                if min(wrong+right)>=0:
                    check(sum(right)==hit["111"] and sum(wrong+right)==total,"retained margins")
                    feasible.append(q)
            check(feasible==list(range(297,357)) and c["R"]==328 and c["R"] in feasible,"pooled overlaps")
            add("Pooled binary photo grades","How tight is the overlap bound with only three pairwise tables?",
                "All integers 297 through 356 are feasible. Linked records give 328.",
                "sec:site-margins tab:site-credit-levels tab:hard-photo-family",
                "hard-photo.json, panels.evaluation. Fix q for O wrong, Hard and Z correct. Complete the "
                "other three cells with O wrong using their win counts and 946 O errors. Subtract these "
                "from the Hard by Z cells (2404, 92, 62, 574) and retain nonnegative solutions only.")
            blocks=[(136,293,4),(293,519,8),(519,693,4)]
            gg=[sum(by_group[i]["G"] for i in range(a,b)) for a,b,_ in blocks]
            check(gg==[76,210,103],"prior improvements per stratum")
            variance=sum(w*value for (_,_,w),value in zip(blocks,gg))
            bound=max(w+math.ceil(value/(b-a)) for (a,b,w),value in zip(blocks,gg))
            check(variance==findings["variance_upper"]==2396 and bound==findings["draw_upper"]==9,"tail constants")
            check(lower**2/(2*(variance+bound*lower/3))>6 and sum(F(6**i,math.factorial(i)) for i in range(10))>360,
                  "exponential comparison")
            check(F(findings["tail_upper"])<F(1,180) and findings["flag_lower"]==5,"majority condition")
            prior=summary["net"]
            check(prior["cutoff"]==80 and prior["N"]==250 and prior["flag_lower"]==91 and prior["empirical_lower"]==13,
                  "step certificate")
            check(all(360*prior[k]["tail"]<prior[k]["total"] for k in ("A","D")),"tail union")
            for k in ("low","high"):
                v=prev["contrasts"]
                check(previous["N",k]==v["Z-111"]["all"][k]+v["Z-Hard"]["all"][k],"same Z endpoint")
                check(previous["D",k]==v["Hard-111"]["all"][k],"repeated D")
            check([c[t] for t in ("O","Z","Hard")]==[prev["hits"][a]["all"] for a in ("111","Z","Hard")],"O Z Hard")
            add("Earlier photo summaries","A sufficient majority check",
                "Hard gains are 76, 210 and 103. Subtracting 92 gives at least 297 shared out of 389. "
                "Twice the shared amount less 389 is at least 205 before regrading and 5 after the worst flag penalty. "
                "The centered pair bound 9 and variance bound 2,396 imply the positive empirical sign.",
                "sec:site-margins tab:hard-photo-family tab:hard-photo-counts",
                "site-margins.json. Use analysis.site_margins on hard-photo.json, without linked grades.")
        else:
            v=page_packet["panels"][key]["score"]["estimates_exact"]["all"]
            check([c[t] for t in ("O","Z","Hard")]==[F(v[a]) for a in ("111","Z","H")],label+" repeats")
        def number(x,diff=False):
            if photo:
                check(x.denominator==1,"integer counts")
                return format(int(x),"+d" if diff and x else "d")
            if 0<abs(x)*200<1:return ("+" if x>0 else "-")+r"{<}0.01"
            return format(float(x),"+.2f" if x and diff else ".2f")
        def span(a,b):return "$["+number(a)+","+number(b)+"]$"
        line=[label,size,misses,marks]+["$"+number(c[t])+"$" for t in keys[:9]]
        line+=[f"{float(c[t]*100):.1f}" if t in c else "--" for t in ("net_share","gross_share")]
        level_rows.append(line)
        parts=[]
        check(set(p["family"])==set(keys[-3:]),"three outcomes")
        for t in keys[-3:]:
            q=p["family"][t]
            a,lo,hi=map(F,q["net"])
            radius=F(q["radius"])
            check(q["denominator"]==180 and (a,lo,hi)==(c[t],previous[t,"low"],previous[t,"high"]),label+" "+t)
            if photo:
                n=q["total"]
                check(180*q["below"]<179*n<=180*q["through"],"photo radius")
                hist=[Counter(int(by_group[i][t]) for i in range(b,e)) for b,e,w in blocks]
                check([dict(z) for z in q["histograms"]]==hist,"site credit strata")
            else:
                n=q["draws"]
                check(n==100000 and q["below"]<99446<=q["through"],"page radius")
            direction=int(a-radius>0 and lo>0)-int(a+radius<0 and hi<0)
            check(direction==q["sign"],"site common sign")
            interval_rows.append([label,t,"$"+number(a,True)+"$","$"+number(radius)+"$",
                                  span(a-radius,a+radius),span(lo,hi),pct(q["below"],n),pct(q["through"],n),
                                  {-1:"$-$",1:"$+$",0:"open"}[direction]])
            parts.append(t+" "+number(a,True)+" "+span(a-radius,a+radius)+", regrading "+span(lo,hi))
        def ends(cells):
            even,odd=([cells[index] for index in product((0,1),repeat=3) if sum(index)%2==bit]
                      for bit in (0,1))
            x=cells[0,1,1]
            return x-min(even),x+min(odd)
        cells=sum(threshold_cells.values(),Counter())
        check(sum(cells.values())==(size if photo else 100) and cells[0,1,1]==c["R"],"common threshold")
        g=c["G"]
        u=c["R"]+c["extra"]
        j=c["R"]
        check(g==j+cells[0,1,0] and u==j+cells[0,0,1],"gains")
        lo,hi=ends(cells)
        per_group={i:ends(v) for i,v in threshold_cells.items()}
        a,b=map(sum,zip(*per_group.values(),strict=True))
        open_ids=sorted(i for i,(l,r) in per_group.items() if l<r)
        check(lo==g-c["h_over_z"] and hi==u and lo<=a<=j<=b<=hi<=g,"pairwise limits")
        check(open_ids=={"photos":[464],"hpeval7":[],"hpevals":[56,144,155]}[key],"component limits")
        check(sum(s==1 for s in sizes.values())==(0 if photo else 13),"singleton groups")
        active=sum(q["G"]>0 and q["R"]+q["extra"]>0 for q in by_group.values())
        check(active=={"photos":208,"hpeval7":11,"hpevals":23}[key],"both gain")
        jointly=sum(q["R"]>0 for q in by_group.values())
        check(jointly=={"photos":208,"hpeval7":10,"hpevals":21}[key],"positive shared credit")
        if photo:
            q=threshold_cells[464]
            check([q[o,h,z] for o in (0,1) for h,z in ((1,1),(1,0),(0,1),(0,0))]==
                  [1,2,0,1,2,1,1,0] and (a,b)==(327,328),"photo ambiguity")
            check(len(cue_rows)==783 and set(cue_rows.values())=={4},"record counts per cue")
            for good,nk,ng,t,x,y in [(True,2364,449,275,227,247),(False,768,176,114,101,109)]:
                check(cue_counts[good]==dict(n=nk,G=t,J=x,U=y) and len(cue_groups[good])==ng,"supported cues")
            add("Photo cues","Does Z retain the wins on supported cues?",
                "On 591 supported cues Z keeps 227 of 275 Hard wins over O, of 247 Z improvements on "
                "2,364 requests. Elsewhere Z keeps 101 of 114, of 109 improvements on 768 requests.",
                "sec:factor-main sec:directional-overlap sec:aligned-policy",
                "Use the Hard batch and visibility/observations.json. Each selected cue has two YN passes. "
                "Join on pair and integer division of iteration by two, validating the owner on each display.")
        def level(x):
            return str(int(x)) if photo else format(float(x),".3f")
        def part(x):
            return format(float(100*x),".1f")
        def precise(x):
            return str(int(x)) if photo else format(float(x),".6f")
        shares[key]=(j/g,lo/g,hi/g,j/u)
        check(j/g==(u/g)*(j/u),"two directions")
        main_rows.append(["Photos 7B" if photo else label,"$"+level(g)+"$","$"+level(u)+"$",
                          "$"+level(j)+"$",part(u/g),part(j/g),part(j/u),
                          {1:"Above",0:"Open",-1:"Below"}[direction]])
        add("Directional recovery",label,
            f"G {precise(g)}, U {precise(u)}, shared J {precise(j)}. In percent U/G {part(u/g)}, "
            f"J/G {part(j/g)}, J/U {part(j/u)}. Pooled J in [{precise(lo)}, {precise(hi)}], "
            f"by group in [{precise(a)}, {precise(b)}]. Both improve in {active} groups and share credit in {jointly}. "
            f"Distinct endpoints in {len(open_ids)} groups. Singleton groups {0 if photo else 13}.",
            "sec:directional-overlap tab:site-credit-main sec:intro sec:factor-main sec:conclusion",
            "Threshold each grade triplet in data/"+file+".json.gz at all its distinct positive values. "
            "Weight each pass pattern by its interval length and request weight. Vary the (0,1,1) cell "
            "in O, Hard, Z order by adding the same change to the other even-parity cells and subtracting "
            "it from all odd-parity cells. Stop at the first zero in each direction. This checks the "
            "pairwise formula in shared_improvement.py independently of its implementation.")
        add("O to Hard with Z in between",label,
            f"O, Z, Hard score {number(c['O'])}, {number(c['Z'])}, {number(c['Hard'])}. "
            f"Z recovers {number(c['R'])} of {number(c['G'])} Hard gains. Net and gross percentages {line[-2]} and {line[-1]}. "
            +". ".join(parts)+".","sec:site-credit tab:site-credit-main tab:site-credit-levels tab:site-credit-family sec:intro sec:conclusion",
            "data/"+file+".json.gz. Use only the preview orientation. Calculate shared improvement before aggregation. "
            "See site-credit.json, panels."+key+".")
    def head(weights,partner):
        mass=sum(weights[:6])+weights[6]/2
        return mass/(mass+partner/2+7)
    ordinary=head([F(1)]*7,F(1))
    matched=head([F(8,7)]*7,F())
    hard=(6+2*F(1,2))/(6+2*F(1,2)+7)
    chosen=head([F(11,10)]*7,F(3,10))
    copied=head([F(1)]*6+[F(2)],F())
    check([ordinary,matched,hard,chosen,copied]==[F(13,28),F(52,101),F(1,2),F(1,2),F(1,2)],
          "fixed query")
    check(ordinary<F(49,100)<hard<F(51,100)<matched and 7*F(11,10)==F(77,10),
          "same grades with a different uniform setting")
    equalized=F(13,14)
    # A common uniform coefficient multiplies the sum of the seven masses.
    # The same sum also keeps Hard's output when one extra half is added.
    check(7*equalized==6+F(1,2) and (7*equalized+F(1,2))/(7*equalized+F(1,2)+7)==hard,
          "uniform predicted mass and Hard")
    check(8*equalized/(8*equalized+7)==matched!=copied,
          "arbitrary redistribution at fixed sums when all masses agree")
    for s,answer in [(F(31,4),F(403,802)),(F(15,2),F(195,398))]:
        check(head([s/7]*7,8-s)==answer==s*equalized/(s*equalized+(8-s)/2+7),
              "two fixed splits, same output with equalized masses")
    add("Finite examples","Does failing on Z exclude a different choice on O's keys?",
        "For nonvisual mass seven and one half-mass partner the outputs are 13/28, 52/101 and 1/2 "
        "for O, Z and Hard. Weights 1.1 on the seven predicted keys and 0.3 on the partner give 1/2. "
        "Doubling the last predicted key and masking the partner separately gives 1/2. "
        "Making all seven old masses equal to 13/14 preserves every uniform output and Hard's output. "
        "Now every assignment at (8,0) yields 52/101. At splits 31 to 1 and 15 to 1 the two "
        "systems agree on 403/802 and 195/398, respectively.",
        "sec:directional-overlap sec:site-credit sec:intro sec:conclusion",
        "Constructed attention scores in the final example of Z.11. Sum six unit masses and one "
        "half, apply the multipliers, and divide the predicted mass by the total. Only the new key "
        "has nonzero value in the final example, so any finite reweighting of old keys gives zero.")
    point=shares["photos"][0]-shares["hpeval7"][0]
    extent=shares["photos"][1]-shares["hpeval7"][2]
    check(extent>F(66,100) and round(10000*extent)==6640 and round(10000*point)==7568,
          "forced directional separation")
    add("Two 7B panels","What follows from the unrounded pooled pairwise margins?",
        "Lower bound 76.35% on photos and upper bound 9.95% on pages, to two decimals. "
        "Hence at least 66.40 percentage points to that precision. Recorded difference 75.68 points.",
        "sec:directional-overlap sec:site-margins sec:intro tab:site-credit-main",
        "Subtract the exact page ceiling U/G from the photo floor 297/389. Use the difference of J/G "
        "for the recorded gap. No inference about reverse shares or equality across tasks follows.")
    for stem,items in (("main",main_rows),("levels",level_rows),("family",interval_rows)):
        shown=[a for a in tables["site-credit-"+stem]["rows"] if type(a) is list]
        check(shown==items,"site "+stem+" cells")


def preview_mix_evidence(add,inputs,cut_options):
    """Use the orientation checked for credit scales. Preserve original within-stratum weights."""
    from fractions import Fraction as F
    from itertools import product
    paper=read("preview-mix-tables")
    rep=read("preview-mix")
    earlier=read("site-credit")["panels"]
    panels=(("photos","Photos 7B"),("hpeval7","Pages 7B"),("hpevals","Pages Smol"))
    rates={k:F(v) for k,v in rep["rates"].items()}
    check(rates=={"match":0,"photo":F(108,3132),"page":F(81056813,529909380)},"miss masses")
    cap=max(rates.values())
    parts,limits=[],[]
    def d(v,p=3):return "$"+format(float(v),f".{p}f")+"$"
    def totals(y):
        o,z,h=y
        g=max(h-o,0)
        r=min(g,max(0,z-o))
        return g,r,2*r-g
    def recorded(y,mask):
        allowed=set(y)|{0,1}
        support=list(product(*(allowed if mask&(1<<j) else [t] for j,t in enumerate(y))))
        values=[totals(v) for v in support]
        low=min(values,key=lambda a:(a[2],-a[0]))
        high=max(values,key=lambda a:(a[2],a[0]))
        return totals(y)+low+high
    def pack(w):
        return dict(zip("G R C low_G low_R low high_G high_R high".split(),map(str,w),strict=True))
    original_tags=None
    for k,title in panels:
        raw=inputs[k]
        photo=k=="photos"
        packet=rep["panels"][k]
        count=Counter(x[0] for x in raw)
        if not photo:
            tags=[(g,e,s) for g,_,_,e,s in raw]
            if original_tags is not None:check(original_tags==tags,"matched preview strata")
            original_tags=tags
        support={F(1)}|{a for _,t,_,_,_ in raw for a in t if a>0}
        check(packet["cuts"]==len(support),"union of cuts")
        curves={}
        masses=[]
        details=[]
        for side,flag in (("match",0),("miss",1)):
            data=[x for x in raw if x[3]==flag]
            weights=[F(1,len(raw)) if photo else F(1,len(count)*count[x[0]]) for x in data]
            p=sum(weights)
            check(0<p<1,"positive support")
            masses.append(p)
            scaled=[w*100/p for w in weights]
            rows=[(w,y,m) for w,(_,y,m,_,_) in zip(scaled,data,strict=True)]
            pairs=[(w,recorded(y,m)) for w,y,m in rows]
            measured=[sum(w*v[j] for w,v in pairs) for j in range(9)]
            marks=sum(m>0 for _,_,m in rows)
            check(packet[side]==dict(n=len(rows),marked=marks,mass=str(p),observed=pack(measured)),"mix stratum")
            g,r,c=measured[:3]
            suffix="--" if not g else d(100*r/g,2)
            parts.append([title,side.capitalize(),format(len(rows),","),marks,d(100*p),d(g),d(r),suffix,
                          d(c),d(measured[5]),d(measured[8])])
            share="undefined" if not g else f"{float(100*r/g):.2f}%"
            details.append(f"{side} {len(rows):,} with {marks} marked. G {float(g):.3f}, R {float(r):.3f}, share {share}")
            if photo:
                check((g*len(rows)/100,r*len(rows)/100)==((0,0) if flag else (389,328)),"photo match gain")
            # Aggregate the pass and flag bit masks at each cut, then apply their exact nine coefficients.
            curves[flag]={F(0):measured}
            denom=math.lcm(*(w.denominator for w in scaled))
            votes=[(int(w*denom),y,m) for w,y,m in rows]
            for cut in sorted(support):
                freq=Counter()
                for w,y,m in votes:
                    code=int(y[0]>=cut)+2*int(y[1]>=cut)+4*int(y[2]>=cut)
                    freq[code,m]+=w
                curves[flag][cut]=[F(sum(w*cut_options[pair][j] for pair,w in freq.items()),denom)
                                   for j in range(9)]
        own="photo" if photo else "page"
        check(sum(masses)==1 and masses[1]==rates[own],"mixture reconstitution")
        def line(q,t):
            return [(1-q)*a+q*b for a,b in zip(curves[0][t],curves[1][t],strict=True)]
        for name,q in rates.items():
            check(pack(line(q,0))==packet["by_rate"][name],"mixture at original rates")
        original=line(rates[own],0)
        weight=F(len(raw),100) if photo else 1
        prev=earlier[k]
        check([weight*original[i] for i in (2,5,8)]==list(map(F,prev["family"]["C"]["net"])),"mix earlier C")
        check([weight*v for v in original[:3]]==[F(prev["counts"][item]) for item in ("G","R","C")],"mix earlier totals")
        a,b=[curves[j][0][2] for j in range(2)]
        root="none" if a*b>0 else str(a/(a-b)) if a!=b else "all"
        check(root==packet["zero"],"zero mixture")
        points=", ".join(f"{float(line(rates[u],0)[2]):+.3f}" for u in ("match","photo","page"))
        for nm,tag,columns in (("recorded","Original",(2,2)),("flags","Flags",(5,8)),
                               ("scale","Scale",(2,2)),("joint","Both",(5,8))):
            keys=sorted(support) if nm in ("scale","joint") else [F()]
            row=[title,tag]
            for end,sign,j in zip(("lower","upper"),(1,-1),columns,strict=True):
                v=[]
                for q,t in product((F(0),cap),keys):
                    g,r,c=line(q,t)[j-2:j+1]
                    v.append((sign*c,-g,q,t,r))
                z,f,q,t,r=min(v)
                g,c=-f,z*sign
                proof=dict(q=str(q),cut=str(t) if t else "original",G=str(g),R=str(r),C=str(c))
                check(proof==packet["interval"][nm][end],"mix optimum")
                row.extend([d(c),"D" if q else "0","$"+str(t)+"$" if t else "--",d(g),d(r)])
            limits.append(row)
        extra=""
        if k=="hpevals":
            t0=F(32,33)
            fixed=[line(q,t0)[2] for q in (F(0),rates["photo"],cap)]
            check([d(c) for c in fixed]==["$0.061$","$0.015$","$-0.141$"],"Smol common cut")
            best=max(line(0,t)[2] for t in support)
            ties=[t for t in support if line(0,t)[2]==best]
            check(len(ties)==14 and min(ties)==t0 and max(ties)==1,"Smol cut maximum on matches")
            extra=" For Smol a maximizing cut on matches is 32/33, one of 14 ties. At that cut C gives +0.061, +0.015, −0.141 at the three rates above."
        add("Recorded preview mixtures",title,
            ". ".join(details)+". C with disagreement mass zero, 1/29 and the component-weighted 15.296% gives "+points+
            ". All endpoints use a common rate and grading rule across both strata within a panel. "
            "No preview decision changes."+extra,
            "sec:preview-mix tab:preview-mix-parts tab:preview-mix-limits tab:site-credit-main sec:factor-main",
            "preview-mix.json, panels."+k+". Use the same three scored calls as credit-scale.json. "
            "Stratify by the annotation only after orientation. Reweight by the original stratum probabilities.")
    for name,rows in (("parts",parts),("limits",limits)):
        check(rows==[t for t in paper["preview-mix-"+name]["rows"] if type(t) is list],"preview mixture cells")


def credit_scale_evidence(add):
    """Evaluate every threshold directly on the three stored grades and their flags."""
    from fractions import Fraction as F
    p=read("credit-scale")
    reported=read("credit-scale-tables")["credit-scale-grid"]["rows"]
    reported=[a for a in reported if isinstance(a,list)]
    preview=json.loads(gzip.decompress((DATA/"preview.json.gz").read_bytes()))
    slots=[int(v>u) for u,v in preview]
    linked=read("site-credit")["panels"]
    labels="G R C low_G low_R low high_G high_R high".split()
    out=[]
    def display(x,n=2):
        return "$"+format(float(x),f".{n}f")+"$"
    def choices(b,free):
        o,z,h=b
        gain=int(h and not o)
        got=gain*z
        can_gain=(not o or free[0]) and (h or free[2])
        can_lose=(o or free[0]) or (not h or free[2])
        # A non-gain has zero signed contribution. Ties prefer a larger G.
        states=[(0,0,0)] if can_lose else []
        if can_gain:
            if z or free[1]:states.append((1,1,1))
            if not z or free[1]:states.append((1,0,-1))
        return (gain,got,2*got-gain)+min(states,key=lambda t:t[2])+max(states,key=lambda t:t[2])
    options={(i,j):choices([(i>>k)&1 for k in range(3)],[(j>>k)&1 for k in range(3)])
             for i in range(8) for j in range(8)}
    mix_inputs={}
    for key,model in (("photos","Photos"),("hpeval7","7B"),("hpevals","Smol")):
        photo=key=="photos"
        file="hard_photo/hfeval7" if photo else "hard_page/"+key
        source=json.loads(gzip.decompress((DATA/(file+".json.gz")).read_bytes()))["examples"]
        if photo:source=source[1088:]
        indices=Counter(e["input_group"] for e in source) if not photo else Counter()
        if not photo:check(Counter(indices.values())=={1:828,2:3},"scale duplicate counts")
        parsed=[]
        for j,r in enumerate(source):
            if photo:
                a,b=r["preview"]
                chosen=int(a>b if r["iteration"]%2 else a<b)
                entry=r["primary"]
            else:
                chosen=slots[j]
                entry=r
            check(chosen==r["slot"],"scale slot")
            pos=(0,3,10) if chosen else (8,5,16)
            ys=[F(entry["score"][i]).limit_denominator(100000) for i in pos]
            check(all(float(x)==entry["score"][i] or abs(float(x)-entry["score"][i])<1e-12
                      for i,x in zip(pos,ys)),"scale rational")
            if photo:check(set(ys)<={0,1},"scale binary")
            else:check([x==1 for x in ys]==[entry["exact"][i] for i in pos],"scale exact")
            flags=sum((1<<k) for k,i in enumerate(pos) if entry["tie"][i] or entry["cap"][i])
            single=photo or indices[r["input_group"]]==1
            check(single or not flags,"no selected marks in repeated records")
            parsed.append((r["group"],ys,flags,chosen!=r["annotated"],single))
        mix_inputs[key]=parsed
        cases=[("all","records",p["photos"])] if photo else [
             (sample,unit,p[key][sample][unit]) for sample in ("all","single") for unit in ("components","records")]
        for sample,unit,rpt in cases:
            rows=[a for a in parsed if sample=="all" or a[-1]]
            n=len(rows)
            groups=Counter(r[0] for r in rows)
            record=unit=="records"
            scale=n if photo else 100
            check(n==(3132 if photo else 834 if sample=="all" else 828),"scale n")
            check(len(groups)==(557 if photo else 173),"scale groups")
            check([rpt[s] for s in ("n","groups","unit","scale","errors","marked")]==
                  [n,len(groups),unit,scale,sum(a[3] for a in rows),sum(a[2]>0 for a in rows)],"scale summaries")
            votes={g:F(scale,n if record else len(groups)*k) for g,k in groups.items()}
            # Each grade causes one pass bit to switch off above its observed level.
            # Update the population sums at those breakpoints instead of enumerating assignments.
            change={}
            v=[F(0)]*9
            for group,ys,flags,_,_ in rows:
                weight=votes[group]
                mask=sum(1<<i for i,y in enumerate(ys) if y>0)
                for j,x in enumerate(options[mask,flags]):v[j]+=x*weight
                for cut in sorted(set(ys)-{F(0)}):
                    before=options[mask,flags]
                    mask-=sum(1<<i for i,y in enumerate(ys) if y==cut)
                    after=options[mask,flags]
                    dx=change.setdefault(cut,[F() for _ in v])
                    for j,(a,b) in enumerate(zip(before,after)):dx[j]+=(b-a)*weight
            change.setdefault(F(1),[F() for _ in v])
            check(len(change)==len(rpt["steps"])==(1 if photo else 81 if model=="7B" else 116),"scale levels")
            best={}
            measured=[F(0)]*3
            prev=0
            for t,step in zip(sorted(change),rpt["steps"],strict=True):
                check(t==F(step["threshold"]) and v==[F(step[k]) for k in labels],"scale threshold")
                for j in range(3):measured[j]+=v[j]*(t-prev)
                for name,q,sign in (("minimum",2,-1),("maximum",2,1),("free_minimum",5,-1),("free_maximum",8,1)):
                    triple=v[q-2:q+1]
                    best[name]=max(best.get(name,()),(sign*v[q],triple[0],-t,triple))
                if t==1:check(v==[F(rpt["exact"][k]) for k in labels],"scale exact row")
                prev=t
                v=[a+b for a,b in zip(v,change[t])]
            check(measured==[F(rpt["measured"][i]) for i in labels[:3]],"scale identity")
            if photo or sample=="all" and not record:
                check(measured==[F(linked[key]["counts"][i]) for i in labels[:3]],"scale linked identity")
            line=[]
            for name,(_,_,neg_t,triple) in best.items():
                witness=rpt[name]
                check(-neg_t==F(witness["threshold"]) and triple==[F(witness[k]) for k in labels[:3]]
                      and F(witness["value"])==triple[2],"scale witness")
                line.extend((display(triple[2],3),"$"+str(-neg_t)+"$"))
            if photo:
                check(measured==[389,328,267] and best["free_minimum"][3][2]==220
                      and best["free_maximum"][3][2]==308,"scale photo")
                continue
            factor=F(n,100) if record else F(1)
            exact=[F(rpt["exact"][j])*factor for j in labels[:3]]
            lo,hi=[F(rpt["exact"][j])*factor for j in ("low","high")]
            if record:
                check(exact+[lo,hi]==([48,6,-36,-69,-6] if model=="7B" else [3,1,-1,-57,16]),"scale counts")
                if model=="7B":
                    step0=rpt["steps"][0]
                    check(F(step0["threshold"])==F(1,2) and [F(step0[k])*factor for k in ("G","R","C")]==
                          [36,5,-26],"recorded threshold example")
                    eq={a["threshold"]:(F(a["high_G"])*factor,F(a["high_R"])*factor) for a in rpt["steps"] if F(a["high"])==0}
                    check(eq=={k:(54,27) for k in ("9/17","8/15","6/11")},"half ties")
                    check([a*factor for a in best["free_maximum"][3]]==[53,28,3] and
                          -best["free_maximum"][2]==F(1,2),"scale counterexample")
            value=best["maximum"][3][2]
            relaxed=best["free_maximum"][3][2]
            check(value<0 and (relaxed<0)==(model=="7B" and not record) and relaxed!=0,"scale signs")
            if model=="Smol" and record:
                ties=[a["threshold"] for a in rpt["steps"] if F(a["C"])==value]
                check(len(ties)==14 and ties[0]=="32/33" and ties[-1]=="1","tied Smol cuts")
            out.append([model,n,"Record" if record else "Group",len(change),
                        *[display(x,0 if record else 2) for x in exact],display(measured[2]),*line])
            detail=" Exact G, R and C use counts." if record else " All results in points."
            if model=="7B" and record:detail+=" At 1/2, the recorded overlap is 5 of 36 and the free maximum keeps 28 of 53. The upper endpoint is 27 of 54 at 9/17, 8/15 and 6/11."
            if model=="Smol" and record:detail+=" The recorded maximum is attained at 14 cuts, including 32/33 and 1."
            add("Common grade scales",f"{model}, {n} records, equal votes per "+("record" if record else "group"),
                f"Exact G, R, C give {float(exact[0]):.2f}, {float(exact[1]):.2f}, {float(exact[2]):.2f}."
                +detail+f" Maximum C over {len(change)} cuts in points gives {float(value):.3f} on recorded grades "
                +f"and {float(relaxed):.3f} with flags free. These are finite sensitivity bounds.",
                "sec:credit-scale tab:credit-scale-grid sec:site-credit tab:site-credit-main",
                "data/"+file+".json.gz. Enumerate common pass thresholds for O, Z and Hard, sharing pass bits "
                "within each record. Check measured, exact and free extrema against credit-scale.json.")
    check(out==reported,"scale display")
    preview_mix_evidence(add,mix_inputs,options)


def separate_multiplier_evidence(add):
    """Rebuild the independent multipliers, interaction and all four exhibits."""
    from fractions import Fraction
    from itertools import product
    src=json.loads(gzip.decompress((DATA/"split_weights/tweval7.json.gz").read_bytes()))
    check((src["name"],src["panel"],src["blocks"],src["exchange"],len(src["examples"]))==
          ("tweval7","menu",693,"dev",4220),"separate weights batch")
    s=read("split-weights")
    tables=read("split-weights-tables")
    names=("000","Keep","Hard","111","101","Mask","Boost","X")
    params=[(144,144,144,144),(144,144,288,0),(288,288,288,0),(252,252,252,36),
            (252,144,252,36),(252,144,252,0),(252,144,288,36),(252,144,288,0)]
    index=[(4,7,16,8,15,14,5,6),(4,1,10,0,11,12,3,2)]
    terms=("Mask-101","X-Boost","Boost-101","X-Mask","interaction")
    masks={"all":"Hits","gain":"Kept","both_wrong":"Shared"}
    def contrasts(b,o,a,m,u,x):
        weights=(1,(1-b)*o,(1-b)*(1-o))
        # m-a and x-u block the partner. u-a and x-m upweight the prediction.
        return [w*change for change in (m-a,x-u,u-a,x-m,x+a-u-m) for w in weights]
    plan=(("familiar",136,8),("single",157,4),("two",226,8),("U",174,4))
    labels=dict(familiar="Familiar",single="Single",two="Two cues",U="U",evaluation="Eval.",pool="All")
    n={k:Counter() for k in labels}
    stats={(k,a):Counter() for k in labels for a in names}
    values=[Counter() for _ in range(15)]
    by_pair={i:[0]*15 for i in range(136,693)}
    offset=g=0
    for k,count,number in plan:
        parts=(k,"pool") if k=="familiar" else (k,"evaluation","pool")
        for _ in range(count):
            for p in parts:n[p]["pairs"]+=1
            for j in range(number):
                q=src["examples"][offset]
                offset+=1
                d,i=divmod(j,number//2)
                check((q["group"],q["display"],q["iteration"])==(g,d,i),"layout")
                a,b=q["preview"]
                choose=int(a>b if i%2 else b>a)
                check(math.isfinite(a) and math.isfinite(b) and choose==q["slot"],"preview")
                r=q["primary"]
                for field in ("score","cap","tie"):
                    v=r[field]
                    check(len(v)==18 and set(v)<={0,1} and v[:9:4]==v[9::4],field)
                yy=[r["score"][t] for t in index[choose]]
                ff=[max(r["cap"][t],r["tie"][t]) for t in index[choose]]
                b,o=yy[0],yy[3]
                gain,other=(1-b)*o,(1-b)*(1-o)
                args=[(0,1) if ff[t] else (yy[t],) for t in (0,3,4,5,6,7)]
                feasible=[contrasts(*trial) for trial in product(*args)]
                bounds=[[(1-b0)*o0*(1-y0) for b0 in args[0] for o0 in args[1] for y0 in options]
                        for options in args[2:]]
                for p in parts:
                    n[p].update(dict(all=1,correct=b,errors=1-b,gain=gain,both_wrong=other,
                                     preview_errors=int(q["annotated"]!=choose),marked=max(ff)))
                    for t,(arm,y,f) in enumerate(zip(names,yy,ff,strict=True)):
                        c=stats[p,arm]
                        c.update(dict(all=y,correct=y*b,errors=y*(1-b),gain=y*gain,both_wrong=y*other,
                                      lost=b*(1-y),forfeited=gain*(1-y),flags=f))
                        if t>=4:
                            c["low"]+=min(bounds[t-4])
                            c["high"]+=max(bounds[t-4])
                if g<136:continue
                point=contrasts(b,o,*yy[4:])
                for t,x in enumerate(point):
                    by_pair[g][t]+=x
                    v=values[t]
                    v["low"]+=min(r[t] for r in feasible)
                    v["high"]+=max(r[t] for r in feasible)
                    if (1,gain,other)[t%3]:v[x]+=1
            g+=1
    check(g==693 and offset==4220,"coverage")
    def span(a,b):return f"$[{a},{b}]$"
    def shown(tag):
        return [x for x in tables["split-weights-"+tag]["rows"] if type(x) is list]
    sets=[]
    for k in ("single","two","U","familiar","evaluation","pool"):
        p=s["panels"][k]
        z=n[k]
        check(z==Counter(**p["n"],pairs=p["pairs"],marked=p["marked"],preview_errors=p["preview_errors"]),k)
        row=[labels[k],z["pairs"],format(z["all"],","),z["preview_errors"],z["marked"],
             format(z["correct"],","),z["gain"],z["both_wrong"]]
        for arm in names:
            c=stats[k,arm]
            check({a:c[a] for a in ("all","gain","both_wrong","correct","errors","lost","forfeited")}==
                  p["hits"][arm] and c["flags"]==p["flags"][arm],(k,arm))
            if arm in names[4:]:
                x=p["contrasts"][arm+"-111"]["gain"]
                check((x["net"],x["low"],x["high"])==(-c["forfeited"],-c["high"],-c["low"]),"forfeited")
                row.extend((c["forfeited"],span(c["low"],c["high"])))
        sets.append(row)
    check(sets==shown("sets"),"support")
    rows=[]
    for l,r in (("single","two"),("U","familiar"),("evaluation","pool")):
        for arm,params4 in zip(names,params,strict=True):
            row=[labels[l],arm,*params4]
            for k in (l,r):
                if k==r:row.append(labels[r])
                c=stats[k,arm]
                row.extend([format(c["all"],","),c["gain"],c["both_wrong"],c["lost"],c["flags"]])
            rows.append(row)
    check(rows==shown("counts"),"arms")
    def pct(a,n):
        if a in (0,n):return str(100*a//n)
        if 10000*min(a,n-a)<n:return "$<0.01$" if a*2<n else "$>99.99$"
        y=round(Fraction(10000*a,n))
        return f"{y//100}.{y%100:02d}"
    check(len(s["family"])==15,"family")
    rows=[]
    compact=[]
    dest="sec:split-weights tab:split-weights-main sec:factor-main tab:split-weights-counts tab:split-weights-sets tab:split-weights-family"
    for i,term in enumerate(terms):
        desc=[]
        name="Interaction" if i==4 else term.replace("-"," minus ")
        display=[name]
        for j,(mask,unit) in enumerate(masks.items()):
            t=i*3+j
            key=term+"."+mask
            x=values[t]
            packet=s["family"][key]
            counts=[x[z] for z in range(-2,3)]
            net=sum(z*x[z] for z in range(-2,3))
            lo,hi=x["low"],x["high"]
            c=s["panels"]["evaluation"]["contrasts"][term][mask]
            check(c==dict(win=x[1]+x[2],loss=x[-1]+x[-2],counts=counts,net=net,low=lo,high=hi),key)
            check([net,lo,hi]==packet["net"] and sum(counts)==n["evaluation"][mask],key+" net")
            h=[Counter(by_pair[g][t] for g in range(a,b)) for a,b in ((136,293),(293,519),(519,693))]
            check([dict(b) for b in packet["histograms"]]==h and sum(b[t] for b in by_pair.values())==net,key+" pairs")
            check(packet["total"]==157**157*226**226*174**174 and packet["denominator"]==300 and
                  300*packet["below"]<299*packet["total"]<=300*packet["through"],key+" mass")
            r=packet["radius"]
            direction=int(net-r>0 and lo>0)-int(net+r<0 and hi<0)
            check(packet["sign"]==direction,key+" direction")
            val=f"${net:+d}$" if net else "0"
            display.append(r"$\mathbf{"+format(net,"+d")+"}$" if direction else val)
            if not j:display.extend([r,span(lo,hi)])
            rows.append([name,unit,*counts,f"${net:+d}$" if net else "0",r,span(net-r,net+r),span(lo,hi),
                         pct(packet["below"],packet["total"]),pct(packet["through"],packet["total"]),
                         {-1:"$-$",1:"$+$",0:"--"}[direction]])
            desc.append(f"{unit} {net:+d} [{net-r}, {net+r}], regrading [{lo}, {hi}]")
        compact.append(display)
        add("Independent suffix weights",name,". ".join(desc)+".",dest+(" sec:conclusion" if i==0 else ""),
            "data/split_weights/tweval7.json.gz, 557 evaluation pairs. Orient by the preview, "
            "keep the prefix fixed and recompute each interaction under one common assignment.")
    check(rows==shown("family"),"independent effects")
    check(compact==shown("main"),"independent main effects")


def embedded_rows(name,source=None):
    if source is None:source=(ROOT/"checks/inline/Z_credit.tex").read_text()
    mark=r"\label{tab:"+name+"}"
    check(source.count(mark)==1,name)
    within=source.split(mark)[1].split(r"\end{tabular}",1)[0]
    body=within.split(r"\midrule",1)[1].split(r"\bottomrule",1)[0]
    return [[v.strip().replace("$","") for v in line.strip().removesuffix(r"\\").split("&")]
            for line in body.splitlines() if "&" in line]


def price_evidence(add,requests,source=None):
    """Check all price lines and the empirical tail counts from the selected rows."""
    from fractions import Fraction as F
    from itertools import product
    names={"B":"000","001":"001","Keep":"Keep","Hard":"Hard",
           "101":"101","X":"X","O":"111","Z":"Z"}
    check(len(requests)==3132,"price inputs")
    lines={}
    def sign(d):return f"{d:+d}" if d else "0"
    for ref in ("O","X"):
        endpoint=[]
        for direction in (-1,0,1):
            records=[]
            for pair,y,free in requests:
                v={a:(int((a!=ref)==(direction>0)) if direction and free[b] else y[b])
                   for a,b in names.items()}
                records.append(v)
            hits={a:sum(v[a] for v in records) for a in names}
            gains=[v for v in records if v[ref] and not v["B"]]
            costs={a:sum(1-v[a] for v in gains) for a in names}
            premiums=[F(1)]
            for a in names:
                d=hits[a]-hits[ref]
                l=costs[a]
                if not direction:lines[ref,a]=[f"{hits[a]:,}",str(len(gains)-l),sign(d),str(l)]
                if d>0:
                    check(l>0,"infinite price")
                    premiums.append(1+F(d,l))
            price=max(premiums)
            check(all(hits[ref]>=hits[a]-(price-1)*costs[a] for a in names),ref)
            endpoint.append(price)
        check(endpoint==([F(304,53),F(34,3),F(387,22)] if ref=="O" else
                         [F(1),F(10,7),F(107,30)]),ref)
    observed=[[a,*lines["O",a],*lines["X",a][1:]] for a in names]
    check(observed==embedded_rows("price-lines",source),"price lines")
    labels="sec:prices tab:price-lines tab:price-decisions sec:conclusion"
    loc="data/hard_photo/hfeval7.json.gz, evaluation rows. For each incumbent, protect its corrections over B."
    add("Switching costs","Threshold for the incumbent to tie or beat all seven",
        "O needs 34/3, ranging from 304/53 to 387/22. X needs 10/7, ranging from 1 to 107/30.",
        labels,loc+" Give ordinary successes weight one. Maximize the required premium over challengers. "
        "Use opposite extremes for all flagged incumbent and other grades.")
    # Translate all single-draw outcomes by their minima. Discard partial
    # sums already too large to reach the nonpositive region.
    def tail(values):
        strata=[Counter(values[i] for i in range(l,h)) for l,h in
                ((136,293),(293,519),(519,693))]
        limit=-sum(min(hist)*sum(hist.values()) for hist in strata)
        mass={0:1}
        for hist in strata:
            terms=[(k-min(hist),n) for k,n in hist.items()]
            for _ in range(sum(hist.values())):
                out={}
                for k,n in terms:
                    for j,c in mass.items():
                        if j+k<=limit:out[j+k]=out.get(j+k,0)+c*n
                mass=out
        return F(sum(mass.values()),157**157*226**226*174**174)
    stressed=Counter()
    for pair,y,free in requests:
        def value(k):
            return int(k!="X") if free[k] else y[k]
        protected=value("X") and not value("000")
        stressed[pair]+=(value("X")-value("Hard"))*(4 if protected else 1)
    adverse=tail(stressed)
    check(sum(stressed.values())==13 and F(32769493,10**8)<adverse<F(32769494,10**8),"adverse tail")
    add("Switching costs","Stress the resampling calculation itself at price four",
        "X keeps a 13-point advantage over Hard with every permitted grade assigned against X. "
        "After this regrading, 32.77 percent of pair resamples have a nonpositive advantage.",
        labels,loc+" Fix every free X grade to zero and all other free grades to one before resampling whole pairs.")
    tested=[]
    bad=F()
    for ref,other in [("O","Hard")]+[("X",a) for a in names if a!="X"]:
        left,right=(other,ref) if ref=="O" else (ref,other)
        price=5 if ref=="O" else 4
        involved=sorted({"B",ref,other})
        def delta(values):
            return (values[left]-values[right])*(price if values[ref] and not values["B"] else 1)
        by=Counter()
        lo=hi=0
        for pair,y,free in requests:
            by[pair]+=delta({a:y[names[a]] for a in involved})
            choices=[(0,1) if free[names[a]] else (y[names[a]],) for a in involved]
            vals=[delta(dict(zip(involved,u,strict=True))) for u in product(*choices)]
            lo+=min(vals)
            hi+=max(vals)
        check(len(by)==557 and lo>0,(ref,other))
        frac=tail(by)
        bad+=frac
        m,e=f"{float(frac):.2e}".split("e")
        value=m+r"\times10^{"+str(int(e))+"}"
        tested.append([ref,left+" minus "+right,str(price),f"{sum(by.values()):,}",f"[{lo},{hi}]",value])
    check(tested==embedded_rows("price-decisions",source),"price decisions")
    check(bad<F(17,1000000),"union fraction")
    add("Switching costs","Retrospective continuum from four to five votes per protected success",
        "Hard leads O by at least 39 protecting O. X leads every challenger by at least 13 protecting X. "
        "For recorded grades the sum of eight empirical nonpositive fractions is under 0.000017.",
        labels,loc+" Check each least favorable endpoint. Independently enumerate common flagged grades and "
        "convolve exact empirical whole-pair sums separately within each of the three strata. "
        "The empirical bound excludes price selection and does not combine resampling and regrading.")


def quota_tables(p):
    from fractions import Fraction as F
    check(p["family"]["tests"]==12 and p["family"]["rank"]==119501,"page family")
    choices="0 12 24 48 96 192 288 336 360 372 384 Any".split()
    out={"quota-levels":[],"quota-tests":[],"quota-other":[]}
    flag=p["flags"]
    panels=p["panels"]
    def f(a,d=3):
        return format(float(F(a)),f".{d}f")
    def share(row):
        return f(F(row["share"])*100,2) if "share" in row else "--"
    for s in choices:
        x=panels["all"]["rows"][s]
        z=flag[s]
        labels=[str(z.get(k,"--")) for k in ("tie","first","cap","marked","involved")]
        out["quota-levels"].append([s,*[f(x[k]) for k in ("level","gain","loss","J")],
                                    share(x),str(x["has_shared"]),*labels])
        band="["+f(x["band"][0])+","+f(x["band"][1])+"]"
        free="["+f(x["low"])+","+f(x["high"])+"]"
        out["quota-tests"].append([s,f(x["C"]),str(x["active"]),f(x["radius"]),band,free,
                                   str(x["below"]),str(x["through"]),
                                   {1:"Above",-1:"Below",0:"Open"}[x["sign"]]])
        alt=[s]
        for a in ("exact","agreement","unique"):
            y=panels[a]["rows"][s]
            entry=[f(y[k]) for k in ("gain","loss","J")]
            if a=="exact":
                counts=[F(y[k])*834/100 for k in ("gain","loss","J")]
                check(all(v.denominator==1 for v in counts),s)
                entry=list(map(str,counts))
            alt.extend([*entry,share(y)])
        out["quota-other"].append(alt)
    return out


def decomposed_tables(out, photo):
    """Format the five cache interventions and both page displays."""
    from fractions import Fraction as F
    from decimal import Decimal, localcontext
    def fmt(v,n=3,sign=False):
        x=F(v)
        with localcontext() as ctx:
            ctx.prec=90
            d=Decimal(x.numerator)/Decimal(x.denominator)
            return ("+" if sign and d>0 else "")+format(d,"."+str(n)+"f")
    def pct(s,n=2):
        return fmt(100*F(s),n)
    panels=out["panels"]
    all_data=panels["all"]
    arms=all_data["arms"]
    def span(pair):
        return "["+",".join(fmt(x) for x in pair)+"]"
    levels=[]
    for name in ("O","Hard","D","U","Z","A11","A12","A13"):
        v=arms[name]
        row=[name]+[fmt(v[k]) for k in ("level","gain","loss","J")]
        row.extend([pct(v["share"]),str(v["shared_refs"]),str(v["shared"])])
        row.extend(pct(panels[k]["arms"][name]["share"]) for k in ("exact","agreement","unique"))
        levels.append(row)
    tests=[]
    for key in ("D","U","Z","A11","A12","A13","D-U","D-Z"):
        t=all_data["tests"][key]
        tests.append([key,str(t["active"]),fmt(t["value"]),fmt(t["radius"]),
                      span(t["band"]),span(t["regrade"]),str(t["below"]),str(t["through"]),
                      {-1:"Below",0:"Open",1:"Above"}[t["sign"]]])
    main=[]
    counts=photo["evaluation"]
    for name,title,weights in (("O","O","(1,1)"),("D","Mask","(1,0)"),
                               ("U","Boost","(8/7,1)"),("Z","Both (Z)","(8/7,0)"),
                               ("Hard","Hard",r"(1,\text{--})")):
        v=arms[name]
        row=counts["all"]["effects"][name+"-O"] if name!="O" else {"gain":0,"loss":0}
        assert counts["all"]["hits"][name]-counts["all"]["hits"]["O"]==row["gain"]-row["loss"]
        main.append([title,weights,str(row["gain"]),str(row["loss"]),str(counts["E"]["hits"][name]),
                     fmt(v["gain"]),fmt(v["loss"]),fmt(v["J"])])
    return {"cache-actions":main,"decomposed-levels":levels,"decomposed-tests":tests}

def decomposed_evidence(add,source=None,root=None,supplied=None,photo=None,tables=True):
    """Recompute the grades, all signed contrasts and regrading limits without NumPy.

    Check rank brackets and interval arithmetic. For the actual 120,000 draws,
    run analysis.decomposed_page using the numerical environment.
    """
    if not __debug__:raise RuntimeError("enable assertions")
    from fractions import Fraction as F
    from itertools import product
    from math import isfinite
    def q(x):
        y = F(x).limit_denominator(100000)
        assert abs(float(y) - x) < 2.e-13
        return y


    def physical(root):
        def read(name):
            return json.loads(gzip.decompress((root/name).read_bytes()))
        scores = read("preview.json.gz")
        blocks = [read("quota_page/q"+s+"eval7.json.gz")["examples"] for s in ("a", "b")]
        records = read("decomposed_page/dceval7.json.gz")["examples"]
        assert len(scores) == len(records) == 834
        groups, ids, seen = Counter(), Counter(), set()
        rows = []
        metrics = ("score", "first", "tie", "cap", "length", "exact")
        for pair, t, a, b in zip(scores, records, *blocks, strict=True):
            assert all(isfinite(v) and v <= 0 for v in pair) and pair[0] != pair[1]
            j = int(pair[1] > pair[0])
            for field in ("group", "display", "iteration", "input_group", "slot", "annotated"):
                assert t[field] == a[field] == b[field]
            ix = tuple(t[k] for k in ("group", "display", "iteration"))
            assert j == t["slot"] and ix not in seen
            seen.add(ix)
            group = t["group"]
            groups[group] += 1
            ids[t["input_group"]] += 1
            for k in metrics:
                assert all(t[k][x] == t[k][x+9] for x in (0, 8))
                assert all(t[k][n] == a[k][n] for n in range(18) if n not in (2, 4, 7, 13))
                assert all(t[k][n] == b[k][n] for n in (0, 1, 3, 5, 6, 8, 9, 10, 16, 17))
            # Use the *other copy* of O to exercise the duplicate invariant.
            orient = ([17, 16, 13, 7, 5, 6, 14, 15],
                      [9, 10, 4, 2, 3, 1, 11, 12])[j]
            extra = ([7, 13], [2, 4])[j]
            low = ([7, 13, 14, 15], [2, 4, 11, 12])[j]
            calls = [(t, z) for z in orient] + [(a, z) for z in extra] + [(b, z) for z in low]
            # O Hard D U Z 96 360 372 192 288 0 12 24 48
            values = [q(r["score"][i]) for r, i in calls]
            flags = [[r[key][i] for r, i in calls] for key in ("first", "tie", "cap")]
            marks = [bool(tie or cap) for tie, cap in zip(flags[1], flags[2], strict=True)]
            assert [int(x == 1) for x in values] == [r["exact"][i] for r, i in calls]
            assert all(0 <= h <= t <= 1 for h, t in zip(*flags[:2], strict=True))
            assert all(r["cap"][i] == 0 or r["length"][i] == 32 for r, i in calls)
            rows.append((group, t["input_group"], j == t["annotated"], values, marks, flags))
        assert set(groups) == set(range(173)) and Counter(ids.values()) == {1:828, 2:3}
        assert sum(not t[2] for t in rows) == 126
        return rows, groups, ids


    def compare(x):
        # Use differences in positive gains, clipping each before subtraction.
        o, h, d, u, z = x[:5]
        g = max(0, h - o)
        a = max([o] + x[4:])
        b = max(a, d)
        c = max(b, u)
        levels = dict(O=o, Hard=h, D=d, U=u, Z=z, A11=a, A12=b, A13=c)
        def values(y):
            gain = max(y-o, 0)
            return [y, gain, max(o-y, 0), min(g, gain)]
        out = {k: values(y) for k, y in levels.items()}
        tests = {k: 2*r[-1]-g for k, r in out.items() if k not in ("O", "Hard")}
        for name in ["U", "Z"]:
            tests["D-"+name] = out["D"][-1]-out[name][-1]
        return out, tests


    def envelope(x, marked):
        # For fixed O and Hard, each contrast is monotone in each alternative.
        # Enumerate all possible O/Hard breakpoints at once, including superfluous
        # knots of unrelated unflagged alternatives. A11 excludes only D,U,Hard.
        knots = {F(0), F(1)} | {v for v, flag in zip(x, marked, strict=True) if not flag}
        pairs = product(knots if marked[0] else [x[0]], knots if marked[1] else [x[1]])
        lower, upper = {}, {}
        for o, h in pairs:
            lo, hi = [], []
            for y, flag in zip(x, marked, strict=True):
                lo.append(0 if flag else y)
                hi.append(1 if flag else y)
            lo[:2] = hi[:2] = [o, h]
            for opposite in (False, True):
                if opposite:
                    lo[3], hi[3] = hi[3], lo[3]
                    lo[4], hi[4] = hi[4], lo[4]
                for name, t in compare(lo)[1].items():
                    if opposite == ("-" in name):
                        lower[name] = min(lower.get(name, t), t)
                for name, t in compare(hi)[1].items():
                    if opposite == ("-" in name):
                        upper[name] = max(upper.get(name, t), t)
        return lower, upper


    def verify(root, data):
        assert (data["order"],data["draws"],data["seed"]) == (119251,120000,26122055)
        rows, sizes, ids = physical(root)
        # A post hoc illustration in Z.17 uses file order, counting from one.
        changed = []
        for number,(group,_,_,grades,_,flags) in enumerate(rows,1):
            scores = compare(grades)[0]
            for name in ("A12","A13"):
                if scores[name][0] != scores["A11"][0]:
                    assert number==424 and group==83 and sizes[group]==9
                    assert scores["A11"][0]==scores["O"][0]==F(8,11)
                    assert scores[name][0]==scores["Hard"][0]==scores["D"][0]==F(10,11)
                    assert [step[2] for step in flags]==[0,1,0]
                    revised = list(grades)
                    revised[2] = revised[0]
                    assert compare(revised)[0][name]==scores["A11"]
                    changed.append((number,name))
        assert changed==[(424,"A12"),(424,"A13")]
        signatures = []
        low, high = Counter(), Counter()
        by_group = [Counter() for _ in range(173)]
        for group, _, _, x, marks, flags in rows:
            _, tests = compare(x)
            lower,upper = envelope(x, marks)
            for key, value in tests.items():
                by_group[group][key] += F(100,sizes[group])*value
                low[key] += F(100,173*sizes[group])*lower[key]
                high[key] += F(100,173*sizes[group])*upper[key]
            first,tie,cap = (any(bits[k] for k in (2,4)) for bits in flags)
            signatures.append((x[2]!=x[4],first,tie,cap,x[2]>x[4],x[2]<x[4]))
        for match,label in enumerate(["equal","different"]):
            subset = [r for r in signatures if r[0]==match]
            counts = Counter()
            for _,a,b,c,d,e in subset:
                counts.update(records=1,tie=b,first=a,cap=c,marked=b or c,late_only=b and not a,
                              first_cap=a and c,late_only_cap=b and not a and c,D_ahead=d,Z_ahead=e,
                              unmarked_D_ahead=d and not b and not c,unmarked_Z_ahead=e and not b and not c)
            assert dict(counts)==data["D_Z"][label]
        for key, result in data["panels"]["all"]["tests"].items():
            assert [low[key],high[key]] == list(map(F,result["regrade"]))
        recovered = 0
        for mode, panel in data["panels"].items():
            chosen = [r for r in rows if (mode!="unique" or ids[r[1]]==1) and (mode!="agreement" or r[2])]
            assert len(chosen) == panel["records"] and len(set(r[0] for r in chosen))==panel["components"]
            same = Counter(r[0] for r in chosen) if mode=="unique" else sizes
            w = [F(1,same[r[0]]) if mode!="exact" else F(1) for r in chosen]
            total = sum(w)
            cards = {}
            members = {}
            support = Counter()
            diffs = {}
            for (group,_,_,x,marks,_),weight in zip(chosen,w,strict=True):
                y = x if mode!="exact" else [int(a==1) for a in x]
                values, _ = compare(y)
                for name,units in values.items():
                    out = cards.setdefault(name,Counter())
                    if units[-1]>0:
                        members.setdefault(name,set()).add(group)
                        support[name]+=1
                    for k,v in zip(("level","gain","loss","J"),units,strict=True):
                        out[k] += v*weight*100/total
                for label in ("D-O","U-O","Z-U","Z-D"):
                    a,b = label.split("-")
                    diff = values[a][0]-values[b][0]
                    rec = diffs.setdefault(label,Counter())
                    rec["gain"] += max(diff,0)*weight*100/total
                    rec["loss"] += max(-diff,0)*weight*100/total
                    rec["up"] += int(diff>0)
                    rec["down"] += int(diff<0)
            for name, stats in cards.items():
                assert panel["arms"][name]["shared"]==len(members.get(name,set()))
                assert panel["arms"][name]["shared_refs"]==support[name]
                for key, x in stats.items():
                    assert F(panel["arms"][name][key]) == x
                    recovered += 1
                assert F(panel["arms"][name]["share"]) == stats["J"]/cards["Hard"]["gain"]
            for label, stats in diffs.items():
                stats["net"] = stats["gain"] - stats["loss"]
                assert {k:F(v) for k,v in panel["steps"][label].items()}==stats
            base = cards["A11"]["J"]
            assert F(panel["extra_D"]) == cards["A12"]["J"] - base
            assert F(panel["extra_DU"]) == cards["A13"]["J"] - base
            assert F(panel["extra_U_given_D"]) == cards["A13"]["J"] - cards["A12"]["J"]
            assert F(panel["needed"]) == cards["Hard"]["gain"]/2 - base
        assert set(data["panels"])=={"all","agreement","unique","exact"} and recovered==128
        tests=data["panels"]["all"]["tests"]
        assert len(tests)==8 and set(tests)==set(low)==set(high)==set(data["family"])
        for key,t in tests.items():
            v=[block[key] for block in by_group]
            point=sum(v)/173
            assert F(t["value"])==point and t["active"]==sum(int(y!=0) for y in v)
            radius=F(t["radius"])
            assert radius>=0 and 0<=t["below"]<119251<=t["through"]<=120000
            assert [point-radius,point+radius]==list(map(F,t["band"]))
            assert t["sign"]==int(point>radius and low[key]>0)-int(point < -radius and high[key]<0)
        return True
    if root is None:root=DATA
    if supplied is None:supplied=read("decomposed-page")
    if photo is None:photo=read("ordinary-suffix")
    check(verify(root,supplied),"physical grades")
    expected=decomposed_tables(supplied,photo)
    if tables:
        if source is None:
            source="\n".join((ROOT/("checks/inline/"+n+".tex")).read_text() for n in ("4_recovery","decomposition"))
        for k,v in expected.items():check(embedded_rows(k,source)==v,k)
    tags="tab:cache-actions sec:existing-cache sec:page-decomposition tab:decomposed-levels sec:extended-menu tab:decomposed-tests"
    loc="data/decomposed_page/dceval7.json.gz. Check the preview slot and all shared grade columns against the two quota_page grids. "
    rows=expected["decomposed-levels"]
    add("Separate suffix controls","Shared improvement on the two-page records",
        "Percent of Hard improvement over O by intervention. "+", ".join(r[0]+" "+r[5] for r in rows)+".",
        tags,loc+"Use equal weights for the components, retaining preview errors. Only the three maxima can use the answers.")
    add("Separate suffix controls","Eight component contrasts",
        "Directions after resampling and independent regrading. "+", ".join(r[0]+" "+r[-1] for r in expected["decomposed-tests"])+".",
        tags,loc+"This check reconstructs signs from the recorded radii and their rank counts. For the resampling run analysis.decomposed_page.")
    return expected


def strength_tables(out, signs):
    """Derive appendix cells from integers before any display rounding."""
    from fractions import Fraction as F
    from decimal import Decimal, localcontext
    def show(value, n=2):
        value=F(value)
        if value.denominator==1:return str(value.numerator)
        with localcontext() as ctx:
            ctx.prec=80
            v=Decimal(value.numerator)/Decimal(value.denominator)
            return format(v,"."+str(n)+"f")
    def pct(n,d):
        return show(F(100*n,d)) if d else r"\text{--}"
    def hits(value):
        return show(F(value,w))
    def span(v):
        return "["+",".join(map(hits,v))+"]"
    panel=out["panels"]["evaluation"]
    s=panel["all_shifts"]
    a=panel["readings"]
    w=out["unit"]
    den=panel["n"]*out["tv_unit"]
    names={"O":"O","Hard":"Hard","D":"Mask","U":"Boost","S4":"S4","U4":"U4",
           "S36":"S36","U36":"U36","D*":"Mask*","U*":"Boost*"}
    levels=[]
    for name,code in zip(out["arms"],["(1,1)",r"(1,\text{--})","(1,0)","(8/7,1)",
                         "(1,1/4)","(4,1)","(1,1/36)","(36,1)",r"\text{mix}",r"\text{mix}"],strict=True):
        if name=="Hard":tv=r"\text{--}"
        elif name=="O":tv="0"
        elif name.endswith("*"):
            tv=show(F(100*s["weighted_sums"][int(name=="U*")],den*w),3)
        else:tv=show(F(100*s["tv"][name]["total"],den),3)
        g=a[name]
        cells=[hits(g[v]) for v in ("hits","gain","loss","shared")]
        cells.extend([pct(g["shared"],panel["E"]*w),pct(g["shared"],g["gain"]),hits(g["flags"])])
        levels.append([names[name],code,tv,*cells])
    tests=[]
    for k in out["names"]:
        t=out["tests"][k]
        split=signs["panels"]["evaluation"][k]
        left,right=k.split(".")
        if left=="majority":
            label,scope=names[right],"Half"
        else:
            label,scope=" vs ".join(names[z] for z in left.split("-")),right.capitalize()
        tests.append([label,scope,hits(split["positive"]),hits(split["negative"]),hits(t["point"]),
                      span(t["band"]),span(t["grades"]),
                      {"positive":"Above","negative":"Below","open":"Open"}[t["status"]]])
    return {"dose-levels":levels,"dose-tests":tests}


def strength_evidence(add,source=None,root=None,supplied=None,signs=None,first=None,tables=True):
    """Independent rational replay of each choice and the two sensitivity endpoints."""
    from fractions import Fraction as F
    from itertools import product
    import base64
    import struct

    if not __debug__:raise RuntimeError("enable assertions")
    if root is None:root=DATA
    if supplied is None:supplied=read("matched-dose")
    if signs is None:signs=read("matched-dose-signs")
    if first is None:first=read("matched-dose-first")
    w=2**24
    unit=10**12
    def data(f):
        return json.loads(gzip.decompress((root/"matched_dose"/f).read_bytes()))
    src=data("dseval7.json.gz")
    levels=data("first.json.gz")
    replies=src["examples"]
    links=json.loads((root/"matched_dose/links.json").read_bytes())["cross_run"]
    assert links["totals"]["rows"]==42200 and links["totals"]["selected_rows"]==16880
    assert links["equivalent"] is (not bool(links["disagreements"]))
    assert len(replies)==len(levels["records"])==4220 and levels["version"]=="first-28x3-v2"
    assert (src["name"],src["blocks"],src["panel"],src["exchange"])==("dseval7",693,"menu","dev")
    names=("O","Hard","D","U","S4","U4","S36","U36","D*","U*")
    assert supplied["arms"]==list(names)
    pairs=((8,9),(4,5),(6,7),(2,5),(2,7))
    major=(8,9,4,5,6,7)
    keys=[names[l]+"-"+names[r]+"."+scope for l,r in pairs for scope in ("all","E")]
    keys.extend("majority."+names[i] for i in major)
    assert supplied["names"]==keys and len(keys)==16
    assert [supplied[k] for k in ("seed","draws","chunk","rank","unit","tv_unit")]==[26122061,120000,1000,119626,w,unit]
    assert signs["unit"]==w

    def choose(dose):
        d,u,s4,u4,s36,u36=dose
        assert 0<=u<=u4<=u36<=unit and 0<=s4<=s36<=d<=unit
        target=min(d,u36)
        down=[w,0]
        boost=[w,0,0,0]
        if target:
            down[1]=round(F(w*target,d))
            down[0]=w-down[1]
            knots=(0,u,u4,u36)
            boost=[0]*4
            for i,(a,b) in enumerate(zip(knots,knots[1:])):
                if a<target<=b:
                    boost[i]=round(F(w*(b-target),b-a))
                    boost[i+1]=w-boost[i]
                    break
        assert sum(down)==sum(boost)==w
        lhs,rhs=d*down[1],sum(x*y for x,y in zip(boost,(0,u,u4,u36),strict=True))
        errs=[abs(lhs-target*w),abs(rhs-target*w),abs(lhs-rhs)]
        assert max(errs)*10**7<=w*unit
        return down,boost,errs,lhs,rhs

    def mix(y,down,boost):
        a=down[0]*y[0]+down[1]*y[2]
        b=sum(y[k]*weight for k,weight in zip((0,3,5,7),boost,strict=True))
        return [w*v for v in y]+[a,b]

    def contribution(y,down,boost):
        values=mix(y,down,boost)
        e=(1-y[0])*y[1]
        v=[(values[a]-values[b])*scope for a,b in pairs for scope in (1,e)]
        return v+[(2*values[i]-w)*e for i in major]

    main=supplied["panels"]["evaluation"]
    total=[Counter() for _ in names]
    plus,minus,low,high=[[0]*16 for _ in range(4)]
    requests=pairs_seen=errors=eligible=bad=heterogeneous=0
    peaks=[0,0,0]
    weighted=[0,0]
    sum_d,sum_u=[0,0],[0,0,0,0]
    offset=0
    for group in range(693):
        length=8 if group<136 or 293<=group<519 else 4
        for j in range(length):
            x=replies[offset]
            token,encoded=levels["records"][offset]
            offset+=1
            assert (x["group"],x["display"],x["iteration"])==(group,j//(length//2),j%(length//2))
            assert x["patch"]==token
            logs=list(struct.iter_unpack("<3d",base64.b64decode(encoded,validate=True)))
            assert len(logs)==28 and all(math.isfinite(x) for h in logs for x in h)
            left,right=x["preview"]
            slot=int(right>left if j%2==0 else right<left)
            assert slot==x["slot"]
            down,boost,errs,a,b=choose(x["dose"][slot])
            if group<136:continue
            heterogeneous+=int(len({p-q for p,q,_ in logs})>1)
            requests+=1
            pairs_seen+=int(j==0)
            miss=int(x["annotated"]!=slot)
            errors+=miss
            # Read scores only after locking the two probability vectors.
            order=((17,16,14,7,5,6,13,15),(9,10,12,1,3,2,4,11))[slot]
            p=x["primary"]
            assert all(r[0]==r[9] and r[8]==r[17] for r in p.values())
            y=[p["score"][k] for k in order]
            flags=[p["tie"][k]|p["cap"][k] for k in order]
            assert set(y+flags)<={0,1}
            e=(1-y[0])*y[1]
            eligible+=e
            bad+=miss*e
            values=mix(y,down,boost)
            frees=mix(flags,down,boost)
            for card,u,v in zip(total,values,frees,strict=True):
                card.update(hits=u,gain=max(0,u-values[0]),loss=max(0,values[0]-u),
                            shared=e*u,flags=v,net=u-values[0])
            vector=contribution(y,down,boost)
            candidates=[contribution(z,down,boost)
                        for z in product(*[(0,1) if f else (q,) for q,f in zip(y,flags,strict=True)])]
            for i,column in enumerate(zip(*candidates,strict=True)):
                plus[i]+=max(0,vector[i])
                minus[i]+=max(0,-vector[i])
                low[i]+=min(column)
                high[i]+=max(column)
            weighted[0]+=a
            weighted[1]+=b
            peaks=[max(n,m) for n,m in zip(peaks,errs,strict=True)]
            for dst,src_row in ((sum_d,down),(sum_u,boost)):
                for j0,v in enumerate(src_row):dst[j0]+=v
    assert offset==4220 and (requests,pairs_seen)==(3132,557)
    assert [requests,pairs_seen,errors,eligible,bad]==[main[k] for k in ("n","pairs","misses","E","E_misses")]
    assert first["evaluation"]["all"]["distinct_head_ratios"]==heterogeneous
    assert first["evaluation"]["all"]["first_head"]["n"]==requests*28
    assert first["evaluation"]["E"]["first_head"]["n"]==eligible*28
    for name,card in zip(names,total,strict=True):
        assert all(main["readings"][name][k]==v for k,v in card.items())
    info=main["all_shifts"]
    assert weighted==info["weighted_sums"] and info["max_abs_errors"]==peaks
    assert info["D_weights"]==sum_d and info["U_weights"]==sum_u
    for i,name in enumerate(keys):
        x=supplied["tests"][name]
        row=signs["panels"]["evaluation"][name]
        assert row["positive"]==plus[i] and row["negative"]==minus[i]
        point=plus[i]-minus[i]
        assert point==x["point"]==row["net"] and [low[i],high[i]]==x["grades"]
        r=x["radius"]
        assert r>=0 and x["below"]<119626<=x["through"]<=120000
        assert [point-r,point+r]==x["band"]
        verdict="positive" if point>r and low[i]>0 else "negative" if point < -r and high[i]<0 else "open"
        assert x["status"]==verdict
    cells=strength_tables(supplied,signs)
    if tables:
        if source is None:source=(ROOT/"checks/inline/strength.tex").read_text()
        for k,v in cells.items():check(embedded_rows(k,source)==v,k)
    tags="sec:matched-dose tab:dose-levels sec:dose-tests tab:dose-tests"
    loc="data/matched_dose/dseval7.json.gz and first.json.gz. "
    add("Strength comparison","Corrections under matched interventions",
        "Shared with Hard out of "+str(eligible)+". "+", ".join(row[0]+" "+row[6] for row in cells["dose-levels"])+".",
        tags,loc+"Fix the slot and probabilities before using grades. Count positive overlap from O.")
    add("Strength comparison","Expected difference on O errors repaired by Hard",
        "Mask* minus Boost* is "+cells["dose-tests"][1][4]+" expected hits. Band "+cells["dose-tests"][1][5]+
        ", regrading "+cells["dose-tests"][1][6]+".",
        tags,loc+"Check all sixteen paired differences and both grade endpoints. Entire readings enter the expectation.")
    add("Strength comparison","What the matching operation fixes",
        "The expected mean shift matches within one ten-millionth on each of "+str(requests)+" evaluation prompts. "+
        str(heterogeneous)+" have different first-query image odds across heads.",
        tags,loc+"Check all mass ratios at the first suffix query. Only the full prefill average is used for matching.")


def ordinary_tables(out,counts):
    """Rows in the two final tables. All signs are checked before formatting."""
    cells=[]
    contrasts=[]
    arms=["B","O","D","U","Z","Hard","101","X"]
    def signed(k):return f"{k:+d}" if k else "0"
    def step(x,y):return f"[{x},{y}]"
    for key,label in [("familiar","Familiar"),("single","Single"),("two","Two cues"),("U","U panel"),("evaluation","Evaluation")]:
        panel=out["evaluation"] if key=="evaluation" else out["panels"][key]
        for which in ("all","E"):
            p=panel[which]
            cells.append([label,("All" if which=="all" else "E"),str(p["n"]),str(p["preview_errors"])]+
                         [str(p["hits"][u]) for u in arms])
    def append(section,name,term,p,m):
        t=out["tests"][term]
        v,a,b=t["net"]
        r=t["radius"]
        check(p-m==v,"unbalanced " + term)
        contrasts.append([section,name,str(p),str(m),signed(v),str(r),step(v-r,v+r),step(a,b),
                          {-1:"Below",0:"Open",1:"Above"}[t["sign"]]])
    for subset in ("all","E"):
        for g in ("D-O","Z-U","U-O","Z-D","interaction"):
            if g=="interaction":
                h=counts[subset]
                p=h[3]+2*h[4]
                m=h[1]+2*h[0]
                name="Interaction"
            else:
                q=out["evaluation"][subset]["effects"][g]
                p,m=q["gain"],q["loss"]
                name=g
            append("All" if subset=="all" else "E",name,g+"."+subset,p,m)
    e=out["evaluation"]["E"]
    for u in ("D","U","Z","101","X"):
        p=e["hits"][u]
        append("Half",u,"majority."+u,p,e["n"]-p)
    for g in ("Z-101","X-Z","X-101","D-101","D-U"):
        q=e["effects"][g]
        append("E",g,g+".E",q["gain"],q["loss"])
    check(len(cells)==10 and len(contrasts)==20,"ordinary tables")
    return {"ordinary-levels":cells,"ordinary-tests":contrasts}


def ordinary_evidence(add,source=None,root=None,supplied=None,tables=True):
    """Rebuild both paths and all flag limits from the selection-free 18-column data."""
    from itertools import product
    from functools import lru_cache
    from fractions import Fraction
    if root is None:root=DATA
    out=supplied if supplied is not None else read("ordinary-suffix")
    def load(folder,name):
        raw=json.loads(gzip.decompress((root/folder/(name+".json.gz")).read_bytes()))
        check((raw["name"],raw["panel"],raw["blocks"],raw["exchange"])==(name,"menu",693,"dev"),name)
        check(len(raw["examples"])==4220,name+" complete")
        return raw["examples"]
    records=load("ordinary_suffix","oseval7")
    panels={"familiar":(0,136,8),"single":(136,293,4),"two":(293,519,8),"U":(519,693,4)}
    parts={k:[] for k in [*panels,"evaluation","full"]}
    names=("O","D","U","Z","Hard","101","X","B")
    check(len(out["arms"])==8 and set(out["arms"])==set(names),"ordinary arms")
    def evaluate(v):
        o,d,u,z,h,balance,x,_=v
        e=int(h>o)
        step={"D-O":d-o,"Z-U":z-u,"U-O":u-o,"Z-D":z-d,"interaction":o+z-u-d}
        ans={k+".all":a for k,a in step.items()}
        ans.update({k+".E":e*a for k,a in step.items()})
        ans.update({"majority."+k:e*(2*q-1) for k,q in zip(("D","U","Z","101","X"),(d,u,z,balance,x))})
        ans.update({"Z-101.E":e*(z-balance),"X-Z.E":e*(x-z),"X-101.E":e*(x-balance),
                    "D-101.E":e*(d-balance),"D-U.E":e*(d-u)})
        return ans
    @lru_cache(None)
    def choices(v,marks):
        rows=[evaluate(x) for x in product(*[(0,1) if flag else (y,) for y,flag in zip(v,marks)])]
        return {k:(min(t[k] for t in rows),max(t[k] for t in rows)) for k in rows[0]}
    lower=Counter()
    upper=Counter()
    by_pair=[Counter() for _ in range(693)]
    previous=load("hard_photo","hfeval7")
    balanced=load("split_weights","tweval7")
    check(set(out["panels"])==set(panels),"ordinary panels")
    post_ties=Counter()
    added_rows=[]
    support=set()
    ties_among_equal=0
    j=0
    drift={"hard":Counter(),"balanced":Counter()}
    for tag,(left,right,width) in panels.items():
        for i in range(left,right):
            for display,step in product(range(2),range(width//2)):
                row=records[j]
                check([row[k] for k in ("group","display","iteration")]==[i,display,step],"request order")
                a,b=row["preview"]
                q=int(a<b) if step%2==0 else int(a>b)
                check(q==row["slot"] and row["annotated"] in [0,1],"ordinary route")
                ind=(0,12,1,3,10,11,2,4) if q else (8,14,7,5,16,15,6,4)
                s=row["primary"]
                check(set(s)=={"score","cap","tie","first","length","votes"} and all(len(x)==18 for x in s.values()),"ordinary format")
                check(all(g in (0,1) for k in ("score","cap","tie","first") for g in s[k]),"bits")
                for kind,old,skip in (("hard",previous[j],{1,7,12,14}),("balanced",balanced[j],{1,3,5,7,12,14})):
                    check({k:u for k,u in row.items() if k!="primary"}=={k:u for k,u in old.items() if k!="primary"},"linked request "+kind)
                    for key in s:
                        check(len(old["primary"][key])==18,"linked columns")
                        for t in set(range(18))-skip:
                            drift[kind][key]+=int(s[key][t]!=old["primary"][key][t])
                v=tuple(s["score"][k] for k in ind)
                marks=tuple(int(s["cap"][k] or s["tie"][k]) for k in ind)
                entry=v,marks,int(q!=row["annotated"])
                parts[tag].append(entry)
                parts["full"].append(entry)
                if i>=136:
                    parts["evaluation"].append(entry)
                    by_pair[i].update(evaluate(v))
                    if v[4]>v[0]:
                        support.add(i)
                    if v[1]==v[3]:
                        ties_among_equal+=max(s["tie"][ind[k]] for k in (1,3))
                    if v[1]!=v[3]:
                        d,z=(s["tie"][ind[k]] for k in (1,3))
                        check(not any(s["cap"][ind[k]] for k in (1,3)),"no capped D or Z discrepancy")
                        post_ties[(v[3]-v[1],max(d,z))]+=1
                        if v[4]>v[0]:
                            check(not marks[0] and not marks[4] and d+z==1,"fixed eligibility and one marked reading")
                            check(v[3]==1 and not v[2],"six hits on E require both changes among these readings")
                            check((s["first"][ind[1]],s["first"][ind[3]])==(d,z),"first token tie")
                            added_rows.append((i,d,z))
                    for k,(lo,hi) in choices(v,marks).items():
                        lower[k]+=lo
                        upper[k]+=hi
                j+=1
    check(j==4220 and len(parts["evaluation"])==3132,"ordinary count")
    check(not any(n for z in drift.values() for n in z.values()),"ordinary shared physical readings")
    for label,group in parts.items():
        pane=out[label] if label in ("full","evaluation") else out["panels"][label]
        def levels(g):return {a:sum(v[0][i] for v in g) for i,a in enumerate(names)}
        old=[r for r in group if r[0][0] and not r[0][7]]
        check(pane["old"]==dict(n=len(old),hits=levels(old)),label+" ordinary gain")
        for match,rows in [("all",group),("E",[r for r in group if r[0][4]>r[0][0]])]:
            p=pane[match]
            check((p["n"],p["hits"],p["preview_errors"])==(len(rows),levels(rows),sum(r[2] for r in rows)),label+match)
            check(p["flags"]=={a:sum(r[1][i] for r in rows) for i,a in enumerate(names)},label+" flags")
            for k,t in p["effects"].items():
                a,b=[names.index(x) for x in k.split("-")]
                d=Counter(r[0][a]-r[0][b] for r in rows)
                both=sum(r[0][a]*r[0][b] for r in rows)
                check(t==dict(gain=d[1],loss=d[-1],both=both,neither=d[0]-both,net=d[1]-d[-1]),label+match+k)
            if match=="E":
                for k in ("D-U-101-Z","D-U-Z-X","101-Z-X"):
                    ids=[names.index(x) for x in k.split("-")]
                    patterns=Counter("".join(str(r[0][i]) for i in ids) for r in rows)
                    check(p[k]=={"".join(b):patterns["".join(b)] for b in product("01",repeat=len(ids))},label+k)
    a=out["evaluation"]
    e=a["E"]
    check(e["n"]==389 and e["hits"]["Z"]==328 and a["old"]["n"]==391,"linked E")
    checks=out["tests"]
    check(len(checks)==20 and set(checks)==set(lower)==set(upper),"ordinary family")
    for k,t in checks.items():
        h=[]
        variance=Fraction(0)
        for left,right in ((136,293),(293,519),(519,693)):
            values=[z[k] for z in by_pair[left:right]]
            h.append([list(x) for x in sorted(Counter(values).items())])
            variance+=sum(x*x for x in values)-Fraction(sum(values)**2,len(values))
        net=sum(z[k] for z in by_pair)
        check(h==t["histograms"] and str(variance)==t["variance"],"pair inputs "+k)
        check(t["net"]==[net,lower[k],upper[k]] and lower[k]<=net<=upper[k],"regrade "+k)
        check(t["total"]==math.prod(n**n for n in (157,226,174)) and t["denominator"]==400,"law "+k)
        r=t["radius"]
        check(400*t["below"]<399*t["total"]<=400*t["through"],"radius "+k)
        check(t["sign"]==int(net>r and lower[k]>0)-int(net < -r and upper[k]<0),"sign "+k)
    freq={}
    for key in ("all","E"):
        h=Counter(v[0]-v[1]-v[2]+v[3] for v,flags,wrong in parts["evaluation"] if key=="all" or v[4]>v[0])
        freq[key]=[h[i] for i in range(-2,3)]
        check(sum(freq[key])==a[key]["n"],"interaction counts")
    expected=ordinary_tables(out,freq)
    if tables:
        if source is None:source=(ROOT/"checks/inline/ordinary.tex").read_text()
        for k,v in expected.items():check(embedded_rows(k,source)==v,k)
    tags="sec:ordinary tab:ordinary-levels tab:ordinary-tests"
    where="data/ordinary_suffix/oseval7.json.gz. Select using only each preview. Compare the fourteen and twelve shared columns with the earlier Hard and split-weight runs. "
    add("Ordinary photo prefix","Same corrections on sites allocated by O",
        "Of these 389, "+" and ".join(k+" recovers "+str(e["hits"][k]) for k in ("D","U","Z"))+
        ". After masking, boosting adds "+str(e["effects"]["Z-D"]["gain"])+" and loses "+str(e["effects"]["Z-D"]["loss"])+".",
        tags,where+"The gains of O over B are excluded by definition.")
    add("Ordinary photo prefix","Twenty simultaneous comparisons",
        "Above / below / unresolved = "+" / ".join(str(sum(t["sign"]==s for t in checks.values())) for s in (1,-1,0))+
        ". Signed interaction frequencies from -2 through +2, overall and among the 389, are "+str(freq["all"])+" and "+str(freq["E"])+".",
        tags,where+"Recompute all whole-pair histograms and joint flag bounds on these readings. Check the exact radii separately with analysis.ordinary_distribution.")
    check(len(support)==235 and len({i for i,d,z in added_rows})==len(added_rows)==6,"distinct pairs")
    check(sum(d for i,d,z in added_rows)==4 and sum(z for i,d,z in added_rows)==2,"which arm ties")
    check(post_ties==Counter({(1,1):10,(-1,1):7,(1,0):1,(-1,0):1}),"D and Z changes")
    check(ties_among_equal==49 and sum(post_ties.values())==19,"ties among the 3113 agreements")
    check(e["hits"]["D"]+sum(d for i,d,z in added_rows)==e["hits"]["Z"]-sum(z for i,d,z in added_rows)==326,
          "coherent regrading")
    add("Ordinary photo prefix","Ties on the extra corrections",
        "The 389 gains span 235 pairs. All six extra hits on distinct pairs have a first-token tie, four under D and two under Z. Matching the untied grade gives 326 each. Any tie appears on 17 of 19 D versus Z disagreements and 49 of 3113 agreements. The two tie-free disagreements split one each.",
        tags,where+"Post hoc. Compare D and Z grades within evaluation. Filter the differences on E. Inspect the two tie indicators and check that O and Hard are unmarked for all six.")
    return expected


def quota_evidence(add,source=None):
    """Recompute the page menu on raw anonymous rows, including all grade envelopes."""
    from fractions import Fraction as F
    from itertools import product
    p=read("page-suffix")
    cat="Two-page allocation"
    loc="data/quota_page/qaeval7.json.gz and qbeval7.json.gz, data/preview.json.gz. "
    tags="sec:page-suffix tab:quota-levels tab:quota-tests"
    columns="Hard 0 12 24 48 96 192 288 336 360 372 384".split()
    candidates=columns[1:]+["Any"]
    def get(key):
        folder="hard_page" if key=="hpeval7" else "quota_page"
        src=json.loads(gzip.decompress((DATA/folder/(key+".json.gz")).read_bytes()))
        check(src["name"]==key and src["groups"]==173,key)
        return src["examples"]
    previews=json.loads(gzip.decompress((DATA/"preview.json.gz").read_bytes()))
    A,B,prior=map(get,("qaeval7","qbeval7","hpeval7"))
    check(len(A)==len(B)==len(prior)==len(previews)==834,"linked page inputs")
    sizes=Counter(row["input_group"] for row in A)
    check(Counter(sizes.values())=={1:828,2:3},"shared inputs")
    names=("O","Hard","gain","loss","J","C","level","G","hard_loss","low","high")
    indices=[(16,10),(7,2),(13,4),(14,11),(15,12),(6,1),(7,2),(13,4),(8,0),(14,11),(15,12),(5,3)]
    variants={"all":[], "agreement":[], "unique":[], "exact":[]}
    flags={k:Counter() for k in columns+["Any"]}
    def fraction(v):
        z=F(v).limit_denominator(100000)
        check(abs(float(z)-v)<2.e-13 and (z==0 or F(1,2)<=z<=1),"grade")
        return z
    def point(y,name):
        o=y["336"]; h=y["Hard"]
        x=max(y[k] for k in columns[1:]) if name=="Any" else y[name]
        g=max(h-o,0)
        j=min(g,max(x-o,0))
        return (o,h,max(x-o,0),max(o-x,0),j,2*j-g,x,g,max(o-h,0))
    def bounds(y,free,name):
        # Monotonicity in each non-anchor alternative. The remaining two variables
        # have extrema at order-partition vertices with ties and interval endpoints.
        possible=[]
        for choice in [0,1]:
            r={k:(choice if free[k] else y[k]) for k in columns}
            knots={0,1,*r.values()}
            alternatives=[knots if free[k] else [r[k]] for k in ["336","Hard"]]
            for r["336"],r["Hard"] in product(*alternatives):
                possible.append(point(r,name)[5])
        return min(possible),max(possible)
    old=Counter()
    for a,b,c,(l,r) in zip(A,B,prior,previews,strict=True):
        for k in ("group","display","iteration","input_group","slot","annotated"):
            check(a[k]==b[k]==c[k],k)
        s=int(r>l)
        check(a["slot"]==s,"preview recovery")
        for k in ("first","tie","length","cap","score","exact"):
            check(all(a[k][i]==b[k][i] for i in (0,1,3,5,6,8,9,10,16,17)),"grid links")
            old[k]+=sum(a[k][i]!=c[k][i] for i in (0,3,5,8,9,10,16,17))
        def select(key):
            return {arm:(b if i in (1,2,3,4) else a)[key][j[s]]
                    for i,(arm,j) in enumerate(zip(columns,indices,strict=True))}
        y={k:fraction(v) for k,v in select("score").items()}
        binary=select("exact")
        check({k:int(v==1) for k,v in y.items()}==binary,"exact")
        t,u,m=(select(k) for k in ("tie","first","cap"))
        marked={k:bool(t[k] or m[k]) for k in columns}
        for k in columns:
            flags[k].update(tie=t[k],first=u[k],cap=m[k],marked=int(marked[k]),
                            involved=int(marked[k] or marked["Hard"] or marked["336"]))
        flags["Any"]["involved"]+=int(any(marked.values()))
        g=a["group"]
        base={j:point(y,j) for j in candidates}
        variants["all"].append((g,{j:(*v,*bounds(y,marked,j)) for j,v in base.items()}))
        if s==a["annotated"]:variants["agreement"].append((g,base))
        if sizes[a["input_group"]]==1:variants["unique"].append((g,base))
        variants["exact"].append((g,{j:point(binary,j) for j in candidates}))
    check({k:dict(v) for k,v in flags.items()}==p["flags"] and dict(old)==p["execution"]["history_differences"],"flags and past")
    check([len(v) for v in variants.values()]==[834,708,828,834],"variants")
    family=p["family"]
    check((family["draws"],family["seed"],family["rank"])==(120000,26122054,119501),"rank")
    size=Counter(g for g,_ in variants["all"])
    for kind,records in variants.items():
        panel=p["panels"][kind]
        counts=Counter(g for g,_ in records)
        check((len(records),len(counts))==(panel["records"],panel["components"]),kind)
        denom=size if kind=="agreement" else counts
        weights=[F(1) if kind=="exact" else F(1,denom[g]) for g,_ in records]
        value={}
        for j in candidates:
            row=panel["rows"][j]
            totals=Counter()
            net=Counter()
            gains=set()
            overlap=set()
            changed=set()
            for (g,arms),w in zip(records,weights,strict=True):
                v=arms[j]
                for i,a in enumerate(v):totals[names[i]]+=w*a
                net[g]+=v[5]
                if v[4]:overlap.add(g)
                if v[7]:gains.add(g)
                if v[5]:changed.add(g)
            for k,a in totals.items():check(F(row[k])==100*a/sum(weights),(j,k))
            check(F(row["share"])==totals["J"]/totals["G"],j)
            value[j]=totals["J"]
            if kind=="all":
                active=sum(n!=0 for n in net.values())
                check([row[k] for k in ("active","has_gains","has_shared","has_changes")]==
                      [active,len(gains),len(overlap),len(changed)],"component supports")
                c,rad,lo,hi=[F(row[k]) for k in ("C","radius","low","high")]
                check(rad>=0 and row["below"]<119501<=row["through"]<=120000,"ordered radius")
                check(list(map(F,row["band"]))==[c-rad,c+rad] and lo<=c<=hi,"page band")
                check(int(c>rad and lo>0)-int(c< -rad and hi<0)==row["sign"],"direction")
        oracle=value.pop("Any")
        best=max(value.values())
        check(oracle>=best and [s for s,v in value.items() if v==best]==panel["best"],"best")
        fixed=" and ".join(panel["best"])
        fmt=lambda j:f'{float(F(panel["rows"][j]["share"]))*100:.2f}%'
        add(cat,"Share of the Hard gain on "+kind+" records",
            f'{len(records)} records in {len(counts)} components. Maximizing fixed setting {fixed}, '
            f'{fmt(panel["best"][0])}. All weight on the prediction {fmt("384")}. Any {fmt("Any")}.',
            tags+" tab:quota-other",loc+"Take A for shared rows. Aggregate matched positive increments before dividing. "
            "Any takes a separate maximum for each reference, including unit weights and excluding Hard.")
    rows=p["panels"]["all"]["rows"]
    oracle=rows["Any"]
    value=lambda key:F(oracle[key])
    missing=value("G")-value("J")
    extra=value("gain")-value("J")
    loss=value("hard_loss")
    lead=value("level")-value("Hard")
    check(extra+loss-missing==lead and value("loss")==0,"oracle accounting")
    check([round(float(q),3) for q in (missing,extra,loss,lead)]==[3.654,2.958,2.461,1.765],"gross gaps")
    add(cat,"Can a higher total still miss most of the improvement?",
        "Any gains an extra 2.958 points and avoids 2.461 lost by Hard, missing 3.654 of its gains. "
        "Net +1.765 despite just 25.68% coverage.","sec:conclusion "+tags,
        loc+"Subtract unrounded totals. The upper bound can take the old grade of O separately on each reference.")
    codes=[rows[j]["sign"] for j in columns[1:]]
    check(family["fixed"]==int(1 in codes)-int(set(codes)=={-1}) and family["any"]==rows["Any"]["sign"],"family")
    for key,expected in quota_tables(p).items():
        check(embedded_rows(key,source)==expected,key)
    add(cat,"Majority tests on all records",
        f'{codes.count(1)} above, {codes.count(-1)} below and {codes.count(0)} open among eleven fixed settings. '
        f'Any sign {family["any"]} with 1 above, −1 below and 0 open.',tags,
        loc+"page-suffix.json, panels.all.rows. Test the signs of the bands and separate grade ranges for twice overlap minus reference gain. "
        "The full simulation can be repeated with python -B -m analysis.page_suffix. Use the 119,501st of 120,000 absolute deviations.")


def protected_evidence(add,requests,scores):
    """Independently check the two inline tables from the physical Hard rows."""
    from itertools import product
    from fractions import Fraction
    source=(ROOT/"checks/inline/Z_credit.tex").read_text()
    def printed(which):
        # Each of the two tables is short enough to include in the section itself.
        b=source.split(r"\label{tab:protected-"+which+"}",1)[1]
        lines=b.split(r"\midrule",1)[1].split(r"\bottomrule",1)[0].splitlines()
        return [q.removesuffix(r"\\").strip().replace("$","").split(" & ")
                for q in lines if " & " in q]
    cells=Counter()
    kept=Counter()
    per={}
    support=[Counter() for _ in range(3)]
    keys=("000","111","X","Keep","101")
    def counts(y):
        b,o,x,k,r=y
        diff=k-r
        return (int(b<o)*diff,int(b<x)*diff,((b<x)-(b<o))*diff)
    for pair,y,free in requests:
        if y["000"]==0:
            at=(y["111"],y["X"])
            cells[at]+=1
            for a in ["Keep","101"]:kept[at,a]+=y[a]
        path=per.setdefault(pair,[0,0,0])
        options=[(0,1) if free[a] else (y[a],) for a in keys]
        possible=[counts(v) for v in product(*options)]
        for j,v in enumerate(counts([y[a] for a in keys])):
            path[j]+=v
            support[j].update(lo=min(z[j] for z in possible),hi=max(z[j] for z in possible))
    def signed(n):
        return format(n,"+d") if n else "0"
    cert=[]
    for left,right in [(1,1),(1,0),(0,1),(0,0),(1,None),(None,1)]:
        ids=[z for z in cells if left in (None,z[0]) and right in (None,z[1])]
        n=sum(cells[z] for z in ids)
        k,r=(sum(kept[z,v] for z in ids) for v in ("Keep","101"))
        label={0:"Wrong",1:"Right",None:"Either"}
        cert.append([label[left],label[right],str(n),str(k),str(r),signed(k-r)])
    check(sum(cells.values())==1213 and cert==printed("cells"),"protected cells")
    check(len(per)==557 and len(requests)==3132,"reference set")
    labels="sec:protected tab:protected-cells tab:protected-tests sec:intro sec:conclusion"
    loc="data/hard_photo/hfeval7.json.gz. Exclude Familiar. Keep all preview errors and split the errors of 000 by the 111 and X grades."
    add("Protecting previous corrections","Change O to X without replacing either candidate",
        "On 357 common corrections Keep loses by 58. There is a tie on 34 departing corrections. "
        "The 319 entering corrections add 68. The other 503 errors contribute +18 on neither set. "
        "Totals go from 295 versus 353 on 391 gains to 578 versus 568 on 676.",labels,loc)
    checked=[]
    for j,label in enumerate(["O","X","Change"]):
        # Convolve the finite draw masses one whole-pair draw at a time.
        mass={0:1}
        for a,b in [(136,293),(293,519),(519,693)]:
            h=Counter(per[p][j] for p in range(a,b))
            for _ in range(b-a):
                nxt={}
                for v,m in h.items():
                    for k,n in mass.items():
                        nxt[k+v]=nxt.get(k+v,0)+n*m
                mass=nxt
        weight=sum(mass.values())
        net=sum(v[j] for v in per.values())
        check(weight==157**157*226**226*174**174 and sum(k*v for k,v in mass.items())==weight*net,"independent law")
        radius=0
        covered=mass.get(net,0)
        while 60*covered<59*weight:
            radius+=1
            covered+=mass.get(net-radius,0)+mass.get(net+radius,0)
        lo,hi=support[j]["lo"],support[j]["hi"]
        sign="Positive" if lo>0 and net>radius else "Negative" if hi<0 and net< -radius else "Open"
        band=f"[{net-radius},{net+radius}]"
        rg=f"[{lo},{hi}]"
        checked.append([label,signed(net),str(radius),band,rg,sign])
        add("Reference choice",label+" in the separate family of three",
            f"{net:+d}, radius {radius}, band {band} and regrading {rg}. {sign}.",labels,
            loc+" Exact convolution over Single, Two cues and U separately. Cover 59/60 per interval. Assign each flagged grade once per request.")
    check(checked==printed("tests"),"protected tests")
    check(len(scores)==8,"all policies")
    for w,tied in [(1,{"Hard"}),(Fraction(34,3),{"Hard","111"})]:
        means={v:t["all"]+(w-1)*t["gain"] for v,t in scores.items()}
        check({v for v,z in means.items() if z==max(means.values())}==tied,"upper envelope")
    check({v for v,z in scores.items() if z["gain"]==max(t["gain"] for t in scores.values())}=={"111"},"last slope")
    delta=scores["Keep"]["all"]-scores["101"]["all"]
    check([delta+2*int(v[1]) for v in checked[:2]]==[-102,34],"candidate pair")
    add("Reference choice","Observed hits plus (w minus one) times protected hits",
        "At w = 3 Keep minus 101 is −102 with O and +34 with X. In the full eight-policy menu protecting O, "
        "Hard wins up to the tie at w = 34/3, then O wins. The ordering refers to the reported grades.",
        "sec:protected tab:hard-photo-counts tab:hard-photo-family",
        loc+" Check both endpoints of the finite segment and the unique greatest slope.")


def paired_policy_evidence(add,hard=False):
    """Reconstruct the fixed evaluation contrasts directly from the physical readings."""
    from itertools import product
    path="hard_photo/hfeval7" if hard else "matched_s/mseval7"
    key="hard-photo" if hard else "aligned-policy"
    result=read(key)
    batch=json.loads(gzip.decompress((DATA/(path+".json.gz")).read_bytes()))
    labels=json.loads((DATA/"visibility/observations.json").read_bytes())["panels"] if not hard else {}
    contrast=("X-Hard","Z-Hard","Hard-111") if hard else ("101-Keep","X-Keep","X-101")
    primary=[(s,u) for s in contrast for u in ("all","gain","both_wrong")
             if not hard or (u=="all" or u=="gain" and s!="Hard-111")]
    names=("000","001","Keep","Hard" if hard else "100","101","X","111","Z")
    check(len(primary)==(5 if hard else 9) and len(batch["examples"])==4220,key+" size")
    index={"single":(136,157,4),"two":(293,226,8),"U":(519,174,4)}
    by_pair={(g,t):Counter() for t,(first,n,_) in index.items() for g in range(first,first+n)}
    tally={s:Counter() for s in ("full","aligned","remaining")}
    arms={(s,arm):Counter() for s in tally for arm in names}
    marked={s:Counter() for s in tally}
    shifts={term+"."+m:Counter() for term,m in primary}
    panels={s:set() for s in tally}
    seen=set()
    protected=[]
    for sample in batch["examples"][1088:]:
        g,d,i=[sample[k] for k in ("group","display","iteration")]
        t="single" if g<293 else "two" if g<519 else "U"
        first,n,size=index[t]
        check(first<=g<first+n and d in (0,1) and 0<=i<size//2 and (g,d,i) not in seen,"one vote")
        seen.add((g,d,i))
        a,b=sample["preview"]
        s=int(a>b if i%2 else a<b)
        check(sample["slot"]==s and math.isfinite(a) and math.isfinite(b),"prediction without labels")
        physical=(4,12,1,10,11,2,0,3) if s else (4,14,7,16,15,6,8,5)
        primary_row=sample["primary"]
        for field,z in primary_row.items():
            check(len(z)==18 and z[:9:4]==z[9::4],"anchors "+field)
        y={name:primary_row["score"][k] for name,k in zip(names,physical,strict=True)}
        free={name:primary_row["tie"][k] or primary_row["cap"][k] for name,k in zip(names,physical,strict=True)}
        if hard:protected.append((g,y,free))
        use=True
        if not hard:
            owner,votes=labels[t][g-first][i//2]
            check(sample["annotated"]==owner^d^(i%2),"four requests per cue")
            use=votes==["YN","YN"]
        def eligible(m,z):
            if m=="all":return 1
            if m=="correct":return z["000"]
            if m=="errors":return 1-z["000"]
            return int(z["000"]==0 and z["111"]==int(m=="gain"))
        for part in (("full",) if hard else ("full","aligned" if use else "remaining")):
            panels[part].add(g)
            marked[part]["errors"]+=int(s!=sample["annotated"])
            marked[part]["marked"]+=int(any(free.values()))
            for m in ("gain","both_wrong","correct","all","errors"):
                keep=eligible(m,y)
                tally[part][m]+=keep
                for name,v in y.items():
                    arms[part,name][m]+=v*keep
        if not use:continue
        for term,m in primary:
            tag=term+"."+m
            l,r=term.split("-")
            keys=sorted({l,r,"000","111"})
            lo=1
            hi=-1
            for bits in product(*[((0,1) if free[k] else (y[k],)) for k in keys]):
                opt=dict(zip(keys,bits,strict=True))
                a=eligible(m,opt)*(opt[l]-opt[r])
                lo,hi=min(lo,a),max(hi,a)
            v=eligible(m,y)*(y[l]-y[r])
            by_pair[g,t][tag]+=v
            shifts[tag].update(dict(low=lo,high=hi,net=v,win=int(v==1),loss=int(v==-1)))
    check(len(seen)==3132 and len(by_pair)==557,"evaluation sample")
    blocks={"full":result["panels"]["evaluation"]} if hard else {
        k:x["evaluation"] for k,x in result["panels"].items()}
    for part,w in blocks.items():
        check(w["n"]==dict(tally[part]) and len(panels[part])==w["pairs"],"members "+part)
        check(marked[part]==Counter(errors=w["preview_errors"],marked=w["marked"]),"signals "+part)
        for arm in names:
            u=arms[part,arm]
            u["lost"]=tally[part]["correct"]-u["correct"]
            check(dict(u)==w["hits"][arm],"hits "+arm)
    if not hard:
        check(len(panels["aligned"]&panels["remaining"])==68,"shared pairs")
    part="full" if hard else "aligned"
    w=blocks[part]
    tests=result["family"]
    check(set(tests)==set(shifts),"all terms")
    d=20*len(primary)
    for term,m in primary:
        tag=term+"."+m
        e=shifts[tag]
        q=tests[tag]
        net,lo,hi=q["net"]
        r=q["radius"]
        check(dict(e)==w["contrasts"][term][m] and [net,lo,hi]==[e[k] for k in ("net","low","high")],tag)
        hist=[Counter(v[tag] for (_,z),v in by_pair.items() if z==t) for t in index]
        check([dict(a) for a in q["histograms"]]==hist and q["denominator"]==d and
              q["total"]==157**157*226**226*174**174 and d*q["below"]<(d-1)*q["total"]<=d*q["through"],tag+" law")
        check(q["sign"]==int(net>r and lo>0)-int(net< -r and hi<0),tag+" direction")
    from fractions import Fraction
    display=read(key+"-tables")
    def shown(part):
        return [v for v in display[key+"-"+part]["rows"] if type(v) is list]
    def pct(a,n):
        if a in (0,n):return str(100*a//n)
        if 10000*min(a,n-a)<n:return "$<0.01$" if a*2<n else "$>99.99$"
        y=round(Fraction(10000*a,n))
        return f"{y//100}.{y%100:02d}"
    def span(l,h):return f"$[{l},{h}]$"
    level_names={"all":"Hits","gain":"Kept","both_wrong":"Shared"}
    rows=[]
    for term,m in primary:
        t=tests[term+"."+m]
        e=w["contrasts"][term][m]
        v,lo,hi=t["net"]
        r=t["radius"]
        rows.append([term.replace("-"," minus "),level_names[m],e["win"],e["loss"],f"${v:+d}$" if v else "0",
            r,span(v-r,v+r),span(lo,hi),pct(t["below"],t["total"]),pct(t["through"],t["total"]),
            {-1:"$-$",1:"$+$",0:"--"}[t["sign"]]])
    check(rows==shown("family"),key+" intervals")
    if hard:
        panels=result["panels"]
        sets=[]
        rows=[]
        codes=((4,4,4),(4,4,7),(4,4,8),(8,8,8),(7,4,7),(7,4,8),(7,7,7),(7,7,8))
        for trio in (("single","two","U"),("familiar","evaluation","pool")):
            for arm,code in zip(names,codes):
                row=[arm,*code]
                for tag in trio:
                    a=panels[tag]["hits"][arm]
                    row+=[format(a["all"],","),a["gain"],a["both_wrong"],a["lost"],panels[tag]["flags"][arm]]
                rows.append(row)
            for tag in trio:
                p=panels[tag]
                n=p["n"]
                label={"single":"Single","two":"Two cues","U":"U","familiar":"Familiar",
                       "evaluation":"Eval.","pool":"All"}[tag]
                row=[label,p["pairs"],format(n["all"],","),p["preview_errors"],p["marked"],
                     format(n["correct"],","),n["gain"],n["both_wrong"]]
                for k in ("Hard","Z"):
                    c=p["contrasts"][k+"-111"]["gain"]
                    check(c["high"]<=0 and c["win"]==0 and c["loss"]==n["gain"]-p["hits"][k]["gain"],"forfeits")
                    row+=[c["loss"],span(-c["high"],-c["low"])]
                sets.append(row)
        check(rows==shown("counts") and sets==shown("sets"),key+" full counts")
        protected_evidence(add,protected,w["hits"])
        price_evidence(add,protected)
        quota_evidence(add)
        ordinary_evidence(add)
        decomposed_evidence(add)
        strength_evidence(add)
        add("Hard allocation on photos","Every retained site goes to the predicted image",
            str(w["n"]["gain"])+" gains in this batch. Total hits and retained gains are "+
            ", ".join(name+" "+str(w["hits"][name]["all"])+"/"+str(w["hits"][name]["gain"]) for name in names)+".",
            "sec:hard-photo tab:hard-photo-counts tab:hard-photo-sets",
            "hard-photo.json, panels.evaluation.hits. Check the preview scores before reading the annotation.")
    if not hard:
        rows=[]
        for part,head in (("aligned","Both"),("remaining","Rest"),("full","All")):
            for k,tag in (("single","Single"),("two","Two cues"),("U","U"),("evaluation","Eval.")):
                p=result["panels"][part][k]
                n=p["n"]
                check(p["cues"]*4==n["all"] and p["pairs"]<=p["cues"],k)
                row=[head,tag,p["pairs"],p["cues"],n["all"],p["preview_errors"],n["gain"],n["both_wrong"]]
                for arm in ("Keep","101","X","Z"):
                    a=p["hits"][arm]
                    row+=[a["gain"],a["both_wrong"],a["all"]]
                rows.append(row)
        check(rows==shown("counts"),key+" aligned counts")
        check((w["cues"],w["pairs"],w["n"]["all"],w["n"]["gain"])==(591,449,2364,297),"aligned subset")
        check([w["hits"][k]["gain"] for k in ("Keep","101","X")]==[219,269,271],"aligned counts")
        check(blocks["remaining"]["cues"]==192 and blocks["remaining"]["pairs"]==176,"other cues")
        add("Matched photos","Two recorded inspections support the original cue assignment",
            "591 of 783 evaluation cues give 2,364 requests and 297 gains. Keep, 101 and X keep 219, 269 and 271 gains. "
            "449 pairs supply these cues, 176 supply the other 192 cues, with 68 in common.",
            "sec:factor-main sec:aligned-policy tab:aligned-policy-counts",
            "aligned-policy.json, panels.aligned.evaluation. Join data/visibility/observations.json to "
            "data/matched_s/mseval7.json.gz by pair, cue position, display and polarity. Keep both YN votes.")
    for term in contrast:
        items=[]
        for k,m in primary:
            if k==term:
                q=tests[term+"."+m]
                net,lo,hi=q["net"]
                r=q["radius"]
                items.append(f"{m.replace('_',' ')} {net:+d} [{net-r}, {net+r}], regrading [{lo}, {hi}]")
        if hard:
            dest="sec:hard-photo tab:hard-photo-counts tab:hard-photo-family"
        else:
            dest="sec:factor-main sec:aligned-policy tab:aligned-policy-counts tab:aligned-policy-family"
        add("Hard allocation on photos" if hard else "Aligned cues",term.replace("-"," minus "),
            ". ".join(items)+".",dest,key+".json, family. Use data/"+path+
            ".json.gz and regroup all 557 pairs in their three panels, including zeros. Recalculate membership for each allowed grading.")


def matched_site_evidence(add,packets,old,earlier,marks,menu):
    """Orient the new grades by measured scores, then rebuild all sixteen contrasts."""
    from itertools import product
    from collections import defaultdict
    src=json.loads(gzip.decompress((DATA/"matched_s/mseval7.json.gz").read_bytes()))
    check((src["name"],src["panel"],src["blocks"],src["exchange"],len(src["examples"]))==
          ("mseval7","menu",693,"dev",4220),"new paired batch")
    artifact=read("matched-s")
    evidence=read("matched-s-tables")
    cross=read("matched-s-links")
    check(cross==json.loads((DATA/"matched_s/links.json").read_bytes()),"record links")
    check(artifact["hindsight_status"]=="matched" and not any(artifact["link"].values()),
          "only pool grades for identical shared records")
    names=("000","001","Keep","100","101","X","111","Z")
    # Each descriptor gives sites, nominal prefix sum and nominal suffix sum for the first image.
    physical=((36,36,36),(144,144,0),(36,144,0),(36,36,0),(144,144,144),
              (252,252,288),(252,144,288),(144,144,288),(252,252,252),
              (36,36,36),(36,144,144),(36,144,36),(144,144,36),(144,144,144),
              (144,144,252),(252,144,252),(252,144,144),(252,252,252))
    target=list(product((144,252),(144,),(144,252,288)))+[(252,252,252),(252,252,288)]
    terms=("sites252","sites288","change","suffix")
    masks=("gain","both_wrong","errors","all")
    def subset(y):
        if y[0]:return ("all","correct")
        return ("all","errors",("gain" if y[6] else "both_wrong"))
    def effect(y):
        a,b,c=y[4]-y[1],y[5]-y[2],y[5]-y[4]
        check(b-a==c-(y[2]-y[1]),"interaction identity")
        return dict(zip(terms,(a,b,b-a,c),strict=True))
    tally=defaultdict(Counter)
    bins=defaultdict(Counter)
    subset_size=Counter()
    extreme=defaultdict(Counter)
    by_pair=defaultdict(Counter)
    extra=defaultdict(Counter)
    cursor=0
    for panel in ("familiar","single","two","U"):
        count=len(packets[panel])
        for ref in ("eight","menu"):
            result=cross[ref][panel]
            check((result["requests"],result["rows"],result["previews"],result["selected_rows"])==
                  (count,12*count,count//2,5*count),(panel,ref,"link dimensions"))
            check(all(x==0 for k,x in result.items() if k not in
                      ("images","displays","previews","requests","rows","layout_rows","selected_rows")),
                  (panel,ref,"identical shared rows"))
        for j,(pair,negative,w,f,e) in enumerate(packets[panel]):
            z=src["examples"][cursor]
            previous=old["examples"][cursor]
            cursor+=1
            check({k:v for k,v in z.items() if k!="primary"}==
                  {k:v for k,v in previous.items() if k!="primary"},"matched identifiers")
            x1,x2=z["preview"]
            slot=int(x1>x2 if negative else x1<x2)
            check((pair,negative,slot,e)==(z["group"],z["iteration"]%2,z["slot"],int(z["annotated"]!=slot)),
                  (panel,pair,"same direction"))
            idx=[physical.index(tuple(288-x if slot else x for x in p)) for p in target]
            a=z["primary"]
            for key,column in a.items():
                check(len(column)==18 and column[:9:4]==column[9::4],"paired anchors")
                check(all(column[i]==previous["primary"][key][i] for i in (0,1,4,7,8,9,11,12,13,14,15,17)),
                      (panel,j,key,"previous menu"))
            y=tuple(a["score"][i] for i in idx)
            flag=tuple(a["cap"][i]|a["tie"][i] for i in idx)
            for k,i in ((144,0),(252,1),(288,2),("R",4),("O",6)):
                check((w[k],f[k])==(y[i],flag[i]),"selected menu grades")
            for t,k in ((0,0),(1,1),(3,4),(4,5),(6,7)):
                check((y[t],flag[t])==(earlier[panel][j][k],marks[panel][j][k]),"linked eight")
            if panel=="familiar":continue
            active=subset(y)
            subset_size.update(active)
            for key,v,marked in zip(names,y,flag,strict=True):
                tally[key].update({m:v for m in active})
                tally[key]["lost"]+=int(y[0] and not v)
                tally[key]["flags"]+=marked
            # Jointly vary one grade per flagged physical call before forming either difference.
            variants=[(subset(b),effect(b)) for b in product(*[(0,1) if m else (v,)
                      for v,m in zip(y,flag,strict=True)])]
            for term,delta in effect(y).items():
                for m in masks:
                    key=term+"."+m
                    by_pair[panel,pair][key]+=delta*(m in active)
                    if m in active:bins[key][delta]+=1
                    possible=[v[term]*(m in use) for use,v in variants]
                    extreme[key]["low"]+=min(possible)
                    extreme[key]["high"]+=max(possible)
            observed=max(w[weight] for weight in menu)
            for m in active:
                extra[m]["win" if y[5]>observed else "lose" if y[5]<observed
                         else "both" if y[5] else "neither"]+=1
    check(cursor==4220 and len(by_pair)==557,"all requests")
    summary=artifact["panels"]["evaluation"]
    check(dict(subset_size)==summary["n"],"matched denominators")
    for k,s in tally.items():
        check(s["flags"]==summary["flags"][k] and
              all(s[m]==v for m,v in summary["hits"][k].items()),k+" totals")
    for m,h in extra.items():
        counts=artifact["hindsight"]["evaluation"][m]
        check(all(h[k]==counts[k] for k in ("win","lose","both","neither")) and
              h["win"]-h["lose"]==counts["net"],m+" hindsight successes")
    tested=artifact["family"]
    check(set(tested)==set(extreme) and len(tested)==16,"matched comparisons")
    for key,r in tested.items():
        term,m=key.split(".")
        a=summary["contrasts"][term][m]
        check(a["counts"]==[bins[key][v] for v in range(-2,3)] and
              sum(a["counts"])==subset_size[m],key+" changes")
        total=sum(v*n for v,n in bins[key].items())
        lo,hi=extreme[key]["low"],extreme[key]["high"]
        check(r["net"]==[total,lo,hi]==[a[k] for k in ("net","low","high")],key+" joint recount")
        hist=[Counter(s[key] for (g,_),s in by_pair.items() if g==tag) for tag in ("single","two","U")]
        check([dict(h) for h in r["histograms"]]==hist and
              r["total"]==157**157*226**226*174**174 and
              320*r["below"]<319*r["total"]<=320*r["through"],key+" radius")
        radius=r["radius"]
        check(r["sign"]==int(total-radius>0 and lo>0)-int(total+radius<0 and hi<0),key+" direction")
    def signed(x):
        return "$"+format(x,"+d")+"$" if x else "0"
    rows=[]
    for label,u,v in (("144/144","001","Keep"),("252/36","101","X")):
        rows.append([label]+[value for k in (u,v) for value in
                              (tally[k]["gain"],tally[k]["both_wrong"],format(tally[k]["all"],","))])
    points=[tested[term+"."+m] for term in terms[:2] for m in ("gain","both_wrong","all")]
    rows.extend([["Change",*[signed(t["net"][0]) for t in points]],["Radius",*[t["radius"] for t in points]]])
    check(rows==[r for r in evidence["matched-s-main"]["rows"] if isinstance(r,list)],"matched sites table")
    from fractions import Fraction
    params=read("display-one")["policies"]
    order=("B","M (Q)","C (Q)","O","Keep","101","X","Z","Hard")
    check(tuple(z["arm"] for z in params)==order,"opening policy order")
    descriptions=[]
    for z,(k,u,s) in zip(params,((4,4,4),(4,4,7),(7,7,4),(7,7,7),(4,4,8),
                                (7,4,7),(7,4,8),(7,7,8),(8,8,8)),strict=True):
        check([z[key] for key in ("counts","prefix","sums")]==[[i,8-i] for i in (k,u,s)],
              "nominal sums and sites in illustration")
        check(z["per_key"]==[str(Fraction(s,k)),str(Fraction(8-s,8-k)) if k<8 else "–"],
              "suffix coefficients in illustration")
        descriptions.append(f"{z['arm']} ({k},{u},{s})")
    add("Opening figure","How do the nine examples differ?",
        "Predicted sites, prefix and suffix out of eight. "+", ".join(descriptions)+".",
        "fig:control eq:arms eq:offset tab:hard-photo-counts",
        "display-one.json, policies. Take the remainders for the partner. Divide each suffix sum by "
        "that image's site count, omitting the empty span. M and C start weighting at Q. "
        "At 288 total positions one eighth is 36.")
    values=[tally["X"][m] for m in ("gain","both_wrong","correct","all")]
    check(values==read("display-one")["combined"] and sum(values[:3])==values[3],"combined policy column")
    add("Opening and conclusion","How many answers does combining both changes keep?",
        f"X gets {values[0]} on gains, {values[1]} on shared errors, {values[2]:,} on other requests "
        f"and {values[3]:,} overall. It leads Keep by {tested['sites288.all']['net'][0]} and "
        f"101 by {tested['suffix.all']['net'][0]} in total. See the matched comparisons for both intervals.",
        "fig:control sec:intro tab:matched-s-main tab:matched-s-counts tab:matched-s-family sec:conclusion",
        "display-one.json, combined. Read matched-s.json, panels.evaluation.hits.X. "
        "Orient data/matched_s/mseval7.json.gz by the preview in each request, excluding Familiar.")
    for term,phrase in zip(terms,("Change sites at 252 and 36","Change sites at 288 and zero",
                                 "Difference between the two site changes","Change both suffix multipliers on reallocated sites"),
                           strict=True):
        pieces=[]
        for m in masks:
            q=tested[term+"."+m]
            n,l,h=q["net"]
            r=q["radius"]
            outcome="resolved" if q["sign"] else "unresolved"
            pieces.append(f"{m.replace('_',' ')} {n:+d} [{n-r}, {n+r}], grades [{l}, {h}] ({outcome})")
        add("Photo controls and Appendix Z",phrase,
            "On 3,132 requests. "+". ".join(pieces)+".",
            "sec:factor-main tab:matched-s-main sec:matched-s tab:matched-s-counts tab:matched-s-sets tab:matched-s-family",
            "matched-s.json, family."+term+". Use the same 557 pairs in data/matched_s/mseval7.json.gz. "
            "Rebuild the four sets at each allowed grading. Empirical radii cover the sixteen comparisons together by the union bound.")
    add("Appendix Z","Reallocation with suppression versus the equal-site menu",
        "X minus Any on evaluation requests. "+". ".join(
            f"{m.replace('_',' ')} {extra[m]['win']} won and {extra[m]['lose']} lost" for m in masks)+".",
        "sec:matched-s tab:matched-s-other tab:matched-s-any",
        "matched-s.json, hindsight.evaluation. Join the repeated measurements to data/mass11/sweval7.json.gz "
        "only after checking the raw comparisons in data/matched_s/links.json. The answer key selects Any.")


def suffix_evidence(add,source,earlier,marks):
    """Independently reconstruct the eleven responses, anchors and calibration."""
    from collections import defaultdict
    from fractions import Fraction
    data=read("mass11")
    doc=json.loads(gzip.decompress((DATA/"mass11/sweval7.json.gz").read_bytes()))
    check((doc["name"],doc["panel"],doc["blocks"],doc["exchange"],len(doc["examples"]))==
          ("sweval7","menu",693,"dev",4220),"eleven weights")
    links=read("mass11-links")
    check(links==json.loads((DATA/"mass11/links.json").read_bytes()),"same comparisons")
    # Physical coordinates in each half batch. A second 144 is checked
    # independently and removed before forming the maximum.
    first=(None,0,9,72,144,216,279,288,None,None,18,None,36,144,252,None,270,None)
    menu=sorted({w for w in first if w is not None})
    check(len(menu)==11 and all(a+b==288 for a,b in zip(menu,menu[::-1])),"closed under exchange")
    packets=defaultdict(list)
    offset=cursor=0
    for panel,block in source.items():
        group_size=8 if panel in ("familiar","two") else 4
        packet=links[panel]
        n=len(block)
        check((packet["requests"],packet["rows"],packet["selected_rows"],packet["previews"])==
              (n,10*n,4*n,n//2),"shared calls")
        for j,prior in enumerate(block):
            item=doc["examples"][cursor]
            cursor+=1
            group=offset+j//group_size
            p=j%2
            x,y=item["preview"]
            side=int((x>y) if p else (x<y))
            check(item["group"]==group and item["iteration"]%2==p and item["slot"]==side,
                  "polarity and order")
            check(all(item[k]==prior[k] for k in
                      ("iteration","display","preview","slot","annotated","swapped","consensus","minimum")),
                  "same identifiers")
            a=item["primary"]
            check(all(len(col)==18 and col[0:9:4]==col[9::4] for col in a.values()),"anchor duplicates")
            ii={m:first.index(288-m if side else m) for m in menu}
            ii["O"]=0 if side else 8
            ii["R"]=11 if side else 15
            w={m:a["score"][j] for m,j in ii.items()}
            f={m:int(a["tie"][j] or a["cap"][j]) for m,j in ii.items()}
            check(set(w.values())<={0,1} and set(f.values())<={0,1},"binary")
            for k,t in ((144,0),(252,1),("R",5),("O",7)):
                check((w[k],f[k])==(earlier[panel][j][t],marks[panel][j][t]),"frozen actions and flags")
            packets[panel].append((group,p,w,f,int(item["annotated"]!=side)))
        offset+=n//group_size
    check((offset,cursor)==(693,4220),"four photo sets")

    def ranks(block,clause=None,by_hits=False):
        part=[w for i,p,w,f,e in block if clause is None or clause==p]
        table=[[m,sum(w[m]*(w["O"]>w[144]) for w in part),sum(w[m] for w in part)] for m in menu]
        return sorted(table,key=lambda r:(-r[2 if by_hits else 1],-r[1 if by_hits else 2],abs(144-r[0]),r[0]))

    def calibrate(block):
        return dict(keep=ranks(block),total=ranks(block,by_hits=True),
                    with_cue=ranks(block,0),without_cue=ranks(block,1))

    def winners(order):
        return tuple(t[0][0] for t in order.values())

    train=packets["familiar"]
    order=calibrate(train)
    choice=winners(order)
    deleted=Counter(winners(calibrate([r for r in train if r[0]!=p])) for p in range(136))
    check(data["selection"]==dict(selected=list(choice),ranking=order,
          leave_one_pair_out=[[*t,n] for t,n in sorted(deleted.items())]),"calibration and deletion")
    bypair=defaultdict(Counter)
    fields=["remaining","101-maximum.kept"]+[k+"-252.hits" for k in ("keep","total","polarity")]+[
            k+"-101.kept" for k in ("keep","total","polarity")]
    check(set(fields)==set(data["family"]),"weight family")
    names={**{str(m):m for m in menu},"111":"O","101":"R","keep":choice[0],"total":choice[1]}
    panels=tuple(packets)
    packets["evaluation"]=[r for k in panels[1:] for r in packets[k]]
    packets["pool"]=train+packets["evaluation"]
    for label,block in packets.items():
        z=data["panels"][label]
        c=Counter()
        for i,p,w,f,e in block:
            # No ties between physical calls are broken by the labels.
            g=int(w["O"]>w[144])
            a={m for m in menu if w[m]}
            c["gain"]+=g
            c["remaining"]+=g*(not a)
            obs={k:w[m] for k,m in names.items()}
            obs["polarity"]=w[choice[2+p]]
            obs["maximum"]=int(bool(a))
            for k,u in obs.items():
                c[k+".hits"]+=u
                c[k+".kept"]+=u*g
                c[k+".miss"]+=(1-u)*g
                c[k+".outside"]+=(1-g)*w["O"]*(1-u)
                c[k+".lost"]+=w["O"]*(1-u)
                c[k+".extra"]+=(1-w["O"])*u
                if k in ("maximum","keep","total","polarity"):
                    c[k+".rescued"]+=g*u*(1-w[252])
                    c[k+".forfeit"]+=g*(1-u)*w[252]
                    c[k+".outgain"]+=g*u*(1-w["R"])
                    c[k+".outmiss"]+=g*(1-u)*w["R"]
            if g and a and not w[252]:
                c["same_direction"]+=max(a)>144
                c["reverse_only"]+=max(a)<144
                c["either_direction"]+=min(a)<144<max(a)
                c["need_stronger"]+=min(a)>252
                c["need_weaker"]+=144<min(a) and max(a)<252
                c["end_only"]+=a<={0,288}
                c["suppress_pred_only"]+=a=={0}
                c["suppress_other_only"]+=a=={288}
                c["both_ends_only"]+=a=={0,288}
            if label in panels[1:]:
                u=bypair[(label,i)]
                u["remaining"]+=g*(not a)
                u["101-maximum.kept"]+=g*(w["R"]-bool(a))
                for k in ("keep","total","polarity"):
                    u[k+"-252.hits"]+=obs[k]-w[252]
                    u[k+"-101.kept"]+=g*(obs[k]-w["R"])
        check(z["meta"]==dict(requests=len(block),pairs=len({x[0] for x in block}),
              errors=sum(r[4] for r in block),gains_after_error=sum(e*(w["O"]>w[144]) for i,p,w,f,e in block),
              marked=sum(sum(r[3].values()) for r in block),marked_requests=sum(any(r[3].values()) for r in block)),
              label+" marks")
        check(z["ranks"]==dict(keep=ranks(block),total=ranks(block,by_hits=True)),label+" ranks")
        check(all(z["frozen"][k][0]==n==z["recount"][k][0] for k,n in c.items()),label+" eleven scores")
        check(c["252.miss"]==c["same_direction"]+c["reverse_only"]+c["remaining"],"direction partition")
        cells=Counter()
        ladder=[0]*7
        four_min=four_max=again_min=again_max=0
        live=0
        for i,p,w,f,e in block:
            g=int(w["O"]>w[144])
            if g:cells[(w[252],w[36])]+=1
            order=[252,36,144,72,216,18,270,9,279,0,288]
            for j,end in enumerate((1,2,3,5,7,9,11)):
                ladder[j]+=int(g and not any(w[k] for k in order[:end]))
            eligible_min=g and not f[144] and not f["O"]
            eligible_max=(w["O"] or f["O"]) and (not w[144] or f[144])
            which=[v for v in menu if 144<v<288]
            definite=all(not w[v] and not f[v] for v in which)
            possible=all(not w[v] or f[v] for v in which)
            live+=int(g and not any(w[v] for v in which))
            four_min+=int(g and definite)
            four_max+=int(g and possible)
            again_min+=int(eligible_min and definite)
            again_max+=int(eligible_max and possible)
        q=read("suffix-sets")["panels"][label]
        check(q==dict(both=cells[1,1],forward_only=cells[1,0],reverse_only=cells[0,1],
                      neither=cells[0,0],gains=sum(cells.values()),miss=ladder,
                      positive=[live,four_min,four_max,again_min,again_max]),"nested weight sets")
    check(len(bypair)==557,"held pairs")
    for k,r in data["family"].items():
        h=[Counter(v[k] for (p,i),v in bypair.items() if t==p) for t in panels[1:]]
        check(r["histograms"]==[sorted([a,n] for a,n in v.items()) for v in h],"request clusters")
        net,low,high=r["net"]
        check(r["net"]==data["panels"]["evaluation"]["frozen"][k] and net==sum(x[k] for x in bypair.values()),k)
        var=sum(sum(n*t*t for t,n in s.items())-Fraction(sum(n*t for t,n in s.items())**2,sum(s.values())) for s in h)
        check(var==Fraction(r["variance"]) and 160*r["below"]<159*r["total"]<=160*r["through"]
              and r["total"]==math.prod(sum(s.values())**sum(s.values()) for s in h),"law")
        check(r["sign"]==int(net>r["radius"] and low>0)-int(net< -r["radius"] and high<0),"strict sign")
    def get(k,p="evaluation"):return data["panels"][p]["frozen"][k][0]
    add("Suffix weights","One fixed prefix, eleven choices",
        "On 3,132 requests from 557 evaluation pairs, 111 corrects 391 errors of 000. "
        f"001 keeps {get('252.kept')}, 101 keeps {get('101.kept')}. Even choosing by grade leaves "
        f"{get('remaining')} of the 391 uncovered in the finite menu.",
        "sec:suffix-menu fig:suffix-menu tab:mass-panels tab:mass-pool",
        "data/mass11/sweval7.json.gz, data/mass11/links.json and mass11.json. Match the shared calls to the eight settings. Reorient the eleven physical columns by preview scores.")
    add("Suffix weights","Distinguish calibration from choosing by answer",
        f"Familiar chooses {choice[0]} by corrections and {choice[1]} by all hits. The separate choices are "
        f"{choice[2]} for presence and {choice[3]} for absence. The transferred rules keep "
        f"{get('keep.kept')}, {get('total.kept')} and {get('polarity.kept')} of 391.",
        "sec:suffix-calibration tab:mass-calibrate tab:mass-leave tab:mass-overlap tab:mass-family",
        "mass11.json, selection and family. Rank the weights again on Familiar. Aggregate the exact signed outcomes on each disjoint evaluation pair. Check the eight signs using flags and the simultaneous radii.")
    full=data["panels"]["pool"]["frozen"]
    selected=data["panels"]["evaluation"]["frozen"]
    lead,lo,hi=selected["101-maximum.kept"]
    radius=data["family"]["101-maximum.kept"]["radius"]
    wins=get("maximum.outmiss")
    losses=get("maximum.outgain")
    check(lead==wins-losses==get("101.kept")-get("maximum.kept"),"keep more than union")
    check(get("keep-252.hits")==get("keep.hits")-get("252.hits") and
          get("keep-101.kept")==get("keep.kept")-get("101.kept"),"transfer comparisons")
    check(full["remaining"][0]==full["gain"][0]-full["maximum.kept"][0] and
          full["101.kept"][0]-full["maximum.kept"][0]==full["101-maximum.kept"][0],"complete menu")
    add("Abstract and introduction","Fixed photo prefix, all four panels",
        f"With 288 of 768 sites, 001 has {full['252.hits'][0]-full['111.hits'][0]:+d} hits versus 111 "
        f"and misses {full['252.miss'][0]} of the {full['gain'][0]} gains. "
        f"Even with grades, eleven settings miss {full['remaining'][0]}. "
        f"On the same gains 101 misses {full['101.miss'][0]} and beats the union by {full['101-maximum.kept'][0]}.",
        "sec:intro sec:conclusion tab:eight-neutral tab:mass-pool",
        "mass11.json, panels.pool.frozen, and data/mass11/sweval7.json.gz. Compare hits on all requests, then intersect hits with the original corrections of 111 over 000. Count positions after the preview.")
    add("Abstract and introduction","Tuning a single setting",
        f"On {data['panels']['familiar']['meta']['requests']:,} calibration requests, Keep and Total both select "
        f"{choice[0]} versus {288-choice[0]}. On {data['panels']['evaluation']['meta']['requests']:,} evaluation requests, "
        f"Keep adds {get('keep-252.hits')} hits over 001. Against 101 the changes are {get('keep-101.hits'):+d} hits "
        f"with flag bounds {selected['keep-101.hits'][1:]} and {get('keep-101.kept'):+d} retained gains.",
        "sec:factor-main tab:mass-calibrate tab:mass-pool tab:mass-family tab:mass-changes",
        "mass11.json, selection.selected and panels.evaluation.frozen. Use the choices from Familiar. The overall comparison to 101 is outside the simultaneous family.")
    add("Abstract and introduction","Prediction-specific prefix versus all eleven weights",
        f"On {get('gain')} evaluation gains, 101 keeps {get('101.kept')} versus {get('maximum.kept')} for Any. "
        f"The net is {wins} minus {losses} = {lead}. Empirical band [{lead-radius}, {lead+radius}], "
        f"flag bounds [{lo}, {hi}] with fixed membership.",
        "sec:factor-main tab:mass-family tab:mass-overlap fig:suffix-menu",
        "mass11.json, panels.evaluation.frozen and family.101-maximum.kept. Use the two discordant counts on corrections, subtract the count for Any from that for 101 and apply the exact radius.")
    errors=read("baseline-errors")
    labels={"000":"000","111":"111","001":"001","keep":"Keep","101":"101","maximum":"Any"}
    check(errors["selected"]==choice[0],"same chosen weight")
    evidence=read("error-tables")
    rows=[]
    for panel,block in packets.items():
        split=errors["panels"][panel]
        stats={k:Counter() for k in labels}
        counts=Counter()
        for i,p,w,f,e in block:
            b,o=w[144],w["O"]
            m=dict(all=1,correct=b,gain=(1-b)*o,both_wrong=(1-b)*(1-o),errors=1-b)
            counts.update(m)
            grade={"000":b,"111":o,"001":w[252],"keep":w[choice[0]],"101":w["R"],
                   "maximum":max(w[v] for v in menu)}
            for k,y in grade.items():
                stats[k].update({key:y*v for key,v in m.items()})
                stats[k]["lost"]+=b*(1-y)
        check(dict(counts)==split["n"],panel+" baseline outcomes")
        for k,label in labels.items():
            v=stats[k]
            check(dict(v)==split["hits"][k],(panel,k,"correction totals"))
            check(v["all"]==counts["correct"]+v["gain"]+v["both_wrong"]-v["lost"],label)
            if panel=="evaluation":
                rows.append([label,format(v["all"],","),v["gain"],v["both_wrong"],v["errors"],v["lost"]])
        for k in ("keep","maximum"):
            contrast=split["contrasts"][k]
            for m in counts:
                t=contrast[m]
                check(t["low"]<=t["net"]<=t["high"] and
                      t["net"]==t["win"]-t["lose"]==stats[k][m]-stats["101"][m],(panel,k,m))
    check(rows==[r for r in evidence["error-main"]["rows"] if isinstance(r,list)],"Table of baseline errors")
    panel=errors["panels"]["evaluation"]
    tally=panel["hits"]
    g=panel["n"]
    fixed=panel["contrasts"]["keep"]
    union=panel["contrasts"]["maximum"]
    graph=read("display-one")["partition"]
    chart=[]
    from itertools import product
    for name,area in (("Gains","gain"),("Both miss","both_wrong"),("B right","correct"),("All","all")):
        # An independent check of the whiskers, varying the same baseline once per request.
        low=high=0
        for _,_,y,flags,_ in packets["evaluation"]:
            assignments=product(*[(0,1) if flags[k] else (y[k],) for k in (144,"O",choice[0],"R")])
            possibilities=[]
            for b,o,keep,r in assignments:
                include={"gain":o>b,"both_wrong":b+o==0,"correct":b,"all":1}[area]
                possibilities.append(include*(keep-r))
            low+=min(possibilities)
            high+=max(possibilities)
        check((low,high)==(fixed[area]["low"],fixed[area]["high"]),"joint flag range "+area)
        chart.append([name,g[area],tally["keep"][area],tally["101"][area],fixed[area]["net"],low,high])
    check(chart==graph,"all plotted counts and regraded endpoints")
    value=read("gain-value")
    v=value["evaluation"]
    check((value["weight_on_prediction"],v["requests"],v["pairs"])==(288,3132,557),"decision records")
    check([v[k] for k in ("observed","low","high")]==[[chart[-1][i],chart[0][i]] for i in (4,5,6)],
          "decision uses the opening contrasts")
    # Check each joint endpoint against the actual simultaneous assignments on each request.
    possible=Counter()
    for _,_,y,flags,_ in packets["evaluation"]:
        arms=(144,"O",288,"R")
        changes={(c-r,(c-r)*int(b<o)) for b,o,c,r in
                 product(*[(0,1) if flags[k] else (y[k],) for k in arms])}
        for op in (min,max):
            check(tuple(map(op,zip(*changes))) in changes,"jointly attainable per request")
        for weight in (1,2,3):
            scores=[d+(weight-1)*j for d,j in changes]
            possible[weight,"low"]+=min(scores)
            possible[weight,"high"]+=max(scores)
    for w in (1,2,3):
        h=value["examples"][str(w)]
        for k in ("observed","low","high"):
            score=v[k][0]+(w-1)*v[k][1]
            check(int(h[k])==score and (k=="observed" or possible[w,k]==score),"weight check")
    check(all(1-Fraction(*v[k])==Fraction(value["tie"][k]) for k in ("observed","high")),"value threshold")
    ex=value["examples"]["3"]
    add("Abstract and conclusion","Valuing prior corrections on all evaluation requests",
        f"Keep minus 101 is {ex['observed']} at triple value, ranging from {ex['low']} to {ex['high']}. "
        f"At value {value['tie']['observed']} the measured difference vanishes. At {value['tie']['high']} "
        "the largest possible difference under regrading vanishes.",
        "fig:control tab:error-main sec:error-sets sec:conclusion",
        "gain-value.json, evaluation and examples. Count all later requests once. A gain gets w−1 extra credit. "
        "Check common extrema from data/mass11/sweval7.json.gz before adding lower or upper bounds.")
    add("Opening figure","Where does Keep gain or lose hits compared with 101?",
        ". ".join(f"{k} ({n:,}) {a:,} minus {b:,} is {d:+d}, grades [{l}, {h}]"
                  for k,n,a,b,d,l,h in chart)+".",
        "fig:control tab:error-main tab:error-contrasts sec:error-sets",
        "display-one.json, partition. Take all four grades and flags from data/mass11/sweval7.json.gz. "
        "Rebuild each subset while varying the marked grades. The three observed differences add to the total. "
        "The endpoints use different assignments and need not add.")
    law=errors["resampling"]
    n=law["total"]
    check(n==157**157*226**226*174**174,"evaluation resampling denominator")
    for k in ("keep","maximum"):
        contrast=panel["contrasts"][k]
        check(Fraction(contrast["both_wrong"]["net"],-contrast["gain"]["net"])==
              Fraction(contrast["break_even"]),"weighted corrections")
        for kind,s in law["comparisons"][k].items():
            a,b=s["gain"]["strict"],s["both_wrong"]["strict"]
            check(s["joint"]==[max(0,a+b-n),min(a,b)],"joint signs")
            for key,sign in (("gain",-1),("both_wrong",1),("errors",1)):
                bounds=contrast[key]
                orient=(sign*bounds["net"] if kind=="observed" else
                        min(sign*bounds[u] for u in ("low","high")))
                check(orient==s[key]["oriented"],"oriented difference")
    check(law["comparisons"]["keep"]["universal"]["joint"][0]*10000>9998*n and
          law["comparisons"]["maximum"]["universal"]["joint"][1]*10000<5457*n,"strict frequencies")
    add("Abstract and conclusion","Comparison on the same baseline errors",
        f"Of {g['errors']:,} errors, 111 corrects {g['gain']} and misses {g['both_wrong']}. "
        f"Keep, 101 and Any correct {tally['keep']['errors']}, {tally['101']['errors']} and {tally['maximum']['errors']}, "
        f"retaining {tally['keep']['gain']}, {tally['101']['gain']} and {tally['maximum']['gain']} of the first set. "
        f"Keep loses {tally['keep']['lost']} of the {g['correct']:,} successes of 000. "
        f"101 loses {tally['101']['lost']}. Total hits are {tally['keep']['all']:,} and {tally['101']['all']:,}.",
        "sec:factor-main sec:conclusion tab:error-main tab:error-contrasts",
        "baseline-errors.json, panels.evaluation. Count correct answers separately on each subset from data/mass11/sweval7.json.gz. Subtract discarded baseline successes when computing overall hits.")
    add("Results and Appendix Y","Post hoc split with fixed calibration",
        f"Keep minus 101 gives {fixed['gain']['net']} on gains and {fixed['both_wrong']['net']:+d} on shared errors. "
        f"Both signs hold under all regradings in more than 99.98% of empirical pair resamples. "
        f"Any minus 101 gives {union['gain']['net']} on gains but {union['errors']['net']:+d} on all errors "
        f"with regrading range [{union['errors']['low']}, {union['errors']['high']}]. "
        f"Observed break-even weights for Keep and Any are {fixed['break_even']} and {union['break_even']}.",
        "sec:error-sets tab:error-contrasts tab:error-signs",
        "baseline-errors.json, panels.evaluation.contrasts and resampling. Use the same grade for each call including the equal split in Any. Sum opposing signed differences on the two subsets. Joint bounds use the exact marginal counts, with fixed calibration and within-panel resampling.")
    matched_site_evidence(add,packets,doc,earlier,marks,menu)
    paired_policy_evidence(add)
    paired_policy_evidence(add,hard=True)
    hard_page_evidence(add)
    separate_multiplier_evidence(add)
    site_credit_evidence(add)
    credit_scale_evidence(add)
    q=read("suffix-sets")["panels"]["pool"]
    add("Suffix weights","Coverage with both directions",
        f"Of 522 ordinary corrections, {q['both']} are kept in both directions at seven to one, "
        f"{q['forward_only']} only in the preview direction and {q['reverse_only']} only in reverse. "
        f"Misses for the seven nested sets are {', '.join(map(str,q['miss']))}. "
        f"The four interior settings favoring the predicted photo miss {q['positive'][0]}.",
        "sec:suffix-odds tab:mass-nested",
        "suffix-sets.json and mass11.json. Add weights on the same balanced prefix, retaining all prior options. Count uncovered original corrections and check the four interior actions separately.")
    add("Suffix weights","Direction of rescues on all four panels",
        f"Of 161 corrections missed by 001, {get('same_direction','pool')} can be recovered with the predicted side still favored, "
        f"{get('reverse_only','pool')} require reversal and {get('remaining','pool')} are missed throughout. "
        f"Only suppression succeeds on {get('end_only','pool')} of the 161.",
        "tab:mass-direction tab:mass-limits tab:mass-delete tab:mass-flag tab:mass-changes",
        "mass11.json, panels.pool.frozen. Form the set of successful weights per missed correction. Partition by its largest member. Count endpoint-only subsets separately. Flags vary physical grades, deletion changes the request set.")


def visibility_evidence(add,source,rows,marks):
    from collections import defaultdict
    from fractions import Fraction as F
    from itertools import product
    # Rebuild the selection directly from the anonymous letters and physical calls.
    obs=json.loads((DATA/"visibility/observations.json").read_bytes())["panels"]
    v=read("visibility")
    mix=read("visibility-mixture")
    check(set(source)==set(obs)==set(rows)==set(marks),"panel identifiers")
    pairs=Counter()
    classes=Counter()
    signs=Counter()
    counts=defaultdict(Counter)
    used=defaultdict(set)
    group=defaultdict(Counter)
    menus=defaultdict(list)
    for tag,packet in source.items():
        n=len(obs[tag])
        m=8 if tag in ("familiar","two") else 4
        check(n*m==len(packet),tag+" cues")
        for i,items in enumerate(obs[tag]):
            check(len(items)==m//4,"terms in pair")
            for j,(side,codes) in enumerate(items):
                a,b=codes
                check(side in (0,1) and len(a)==len(b)==2 and set(a+b)<=set("YNU"),"observations")
                pairs.update(u+w for u,w in zip(a,b,strict=True))
                cell="uncertain" if "U" in a+b else a+b
                classes[cell]+=1
                kept=a==b=="YN"
                sets=["all","both" if kept else "removed"]+(["first"] if a=="YN" else [])+(["second"] if b=="YN" else [])
                for sn in sets:
                    for name in (tag,"pool"):
                        used[name,sn].add((tag,i))
                for p,word in enumerate(("with","without")):
                    orders=[]
                    for display in (0,1):
                        z=i*m+display*(m//2)+2*j+p
                        r=packet[z]
                        check((r["display"],r["iteration"],r["annotated"])==(display,2*j+p,side^p^display),"assignment")
                        y=rows[tag][z]
                        g=int(y[0]<y[7])
                        err=int(r["slot"]!=r["annotated"])
                        terms=dict(n=1,gain=g,miss=err,wrong_gain=err*g,
                            PP=g*(y[3]-y[4]),QQ=g*(y[1]-y[6]),MC=y[1]-y[4],MCk=g*(y[1]-y[4]),
                            MR=y[1]-y[5],MRk=g*(y[1]-y[5]),RO=y[5]-y[7])
                        orders.append((y,marks[tag][z]))
                        signs[cell]+=g
                        for name in (tag,"pool"):
                            for sn in sets:
                                for polarity in (word,"both"):
                                    counts[name,sn,polarity].update(terms)
                        if kept:group[tag,i].update(terms)
                    # Keep the two display grades distinct and the admission choice common.
                    for candidate in (4,5):
                        outcomes=[]
                        for y,f in orders:
                            options=[(0,1) if f[t] else (y[t],) for t in (0,7,1,candidate)]
                            q=set()
                            for base,alloc,control,other in product(*options):
                                eligible=int(alloc>base)
                                win=other-control
                                q.add((eligible,win,win*eligible))
                            outcomes.append(q)
                        support={(u+x,w+y,h+z) for (u,w,h),(x,y,z) in product(*outcomes)}
                        if not kept:support.add((0,0,0))
                        menus[tag,word,format(candidate,"03b")].append(support)
    check(sum(pairs.values())==2110 and sum(n for k,n in pairs.items() if k[0]==k[1])==2051,"agreement")
    check(pairs["NY"]==pairs["YN"]==0 and classes==dict(YNYN=790,NYNY=1,YYYY=12,NNNN=44,uncertain=208),"classes")
    check([signs[s] for s in ("YNYN","NYNY","YYYY","NNNN","uncertain")]==[388,1,7,20,106],"ambiguous gains")
    for (t,s,p),r in counts.items():
        line=v["panels"][t]["samples"][s]
        check(all(r[k]==line[p][k] for k in r) and len(used[t,s])==line["pairs"] and r["n"]==line["cues"]*(4 if p=="both" else 2),(t,s,p))
    check([len(used["pool",s]) for s in ("all","both","removed")]==[693,574,238]
          and len(used["pool","both"] & used["pool","removed"])==119,"overlap")
    check([counts["pool",s,"both"]["n"]//4 for s in ("all","first","second","both","removed")]==[1055,806,818,790,265],"masks")
    letter_source="data/visibility/observations.json and the same three compressed grade files as the eight-reading comparison. Use both inspections and verify the assigned slot by exclusive OR of the side, display and polarity."
    add("Cue visibility","Agreement without access to the paired image",
        "2,051 of 2,110 individual letters match. Both passes agree with the designation for 790 of 1,055 cues. Passes alone keep 806 and 818. The remaining 265 include 208 with some uncertainty, one shared reversal, 12 shared double positives and 44 shared double negatives.",
        "sec:visibility tab:visibility-letters tab:visibility-matrix",letter_source)
    add("Cue visibility","A credited answer can survive a disputed designation",
        "The common NY, YY and NN classifications account for 1, 7 and 20 gains. A further 106 involve at least one uncertain judgment.",
        "tab:visibility-pieces",letter_source+" Sum 000 failing with 111 passing in each joint class.")
    add("Cue visibility","Coverage and selection",
        "574 of 693 pairs contribute to the intersection. Of 238 contributing to its complement, 119 occur on both sides. Each retained cue contributes four requests. These machine judgments do not prove absence.",
        "tab:visibility-sets",letter_source)
    for s,expected in (("all",(4220,166,522,4,-216,160,11,149)),("both",(3160,52,388,0,-169,111,3,108)),
                       ("removed",(1060,114,134,4,-47,49,8,41))):
        r=counts["pool",s,"both"]
        zz=tuple(r[k] for k in ("n","miss","gain","wrong_gain","PP","QQ"))+tuple(counts["pool",s,w]["QQ"] for w in ("with","without"))
        check(zz==expected,("coverage",s))
        n,e,g,b,pp,qq,w,absent=zz
        add("Cue visibility","Assigned recoveries, "+s,
            f"{n:,} requests, {e} preview misses, {g} gains, {b} after a miss. PP {pp:+d}, QQ {qq:+d} on gains. The latter splits into {w:+d} with and {absent:+d} without.",
            "tab:visibility-sets tab:visibility-break",letter_source+" PP is 011 minus 100. QQ is 001 minus 110. Sum on gains separately.")
    tests=v["tests"]
    check(tests["primary"] and tests["active"]==15 and tests["joint_counts"]["joint"]==[99761,97054],"joint")
    check(tests["reversals"]==dict(familiar=True,single=True,two=True,U=False,pool=True),"strict decisions")
    for tag,expected in (("familiar",(-46,24)),("single",(-30,22)),("two",(-71,52)),("U",(-22,13))):
        r=counts[tag,"both","both"]
        check((r["PP"],r["QQ"])==expected and [tests["terms"][tag+"_"+s]["value"] for s in ("PP","QQ")]==list(expected),tag)
    add("Cue visibility","Panel and joint comparisons on retained cues",
        "Familiar −46 to +24, Single −30 to +22, Two cues −71 to +52, U −22 to +13. The last QQ interval spans zero. In 99,761 of 100,000 resamples both signs hold on both Familiar and Single, in 97,054 under every regrading in the draw.",
        "tab:visibility-tests tab:visibility-joint sec:visibility-limits","visibility.json, tests. Keep each original pair, assigning zeros to pairs without retained cues. Distinguish the joint empirical counts from separate limits.")
    totals=counts["pool","both","both"]
    names=("MC","MCk","MR","MRk","RO")
    check([totals[k] for k in names]==[128,-48,-108,-97,176],"other controls")
    q=v["panels"]["pool"]["sensitivity"]
    check([q[k]["free"] for k in ("PP","QQ","MCk","MR","MRk")]==[[-269,-120],[59,221],[-97,12],[-228,-5],[-144,-72]],"restoration")
    check(q["MCk"]["readmit"]==[-69,-27] and q["QQ"]["both"]==dict(recorded=90,adverse=61,net=111),"deletions")
    add("Cue visibility","What does restoring disputed cues change?",
        "The intersection gives +128 and −48 for 001 minus 100 overall and on gains, −108 and −97 against 101. Reading 101 beats 111 by 176 overall. With both restoration and flags, PP and QQ stay in [−269,−120] and [59,221]. The −48 net can reach +12.",
        "tab:visibility-tests","visibility.json, panels.pool.sensitivity. Restore a whole cue at a time. Ranges have individual witnesses.")
    visibility_precision(add,tests,group,obs)
    mixture_evidence(add,menus,counts)


def complete_evidence(add):
    from fractions import Fraction as F
    z=read("eight-choices")
    change=read("eight-anchors")
    def load_rows(name):
        return json.loads(gzip.decompress((DATA/(name+".json.gz")).read_bytes()))["examples"]
    r=load_rows("complete/fppair7")
    other=load_rows("hint/hteval7")
    check(len(r)==1716 and len(other)==2784,"completed readers")
    source={"familiar":r[:1088],"single":r[1088:],"two":load_rows("factor/fxtext7"),"U":other[::4]}
    cases=[(136,8),(157,4),(226,8),(174,4)]
    a=tuple(format(k,"03b") for k in range(8))
    cuts={"completed":("familiar","single"),"previous":("two","U"),"all":tuple(source)}
    rows={}
    tagged={}
    stable_prefix=[]
    for (label,packet),(size,m) in zip(source.items(),cases,strict=True):
        dataset=[]
        flags=[]
        check(size*m==len(packet),label+" size")
        for i,t in enumerate(packet):
            x,y=t["preview"]
            slot=int(y<x if i%2 else y>x)
            check(t["slot"]==slot and t["primary"]==t["exchange"],label+" choice")
            check(t["group"]==i//m+(136 if label=="single" else 0),label+" order")
            check(label!="U" or t["word"]==0,"word")
            # Derive canonical positions from the physical P and Q rows.
            grid=[(i,j if d else i,j) for d in (1,0) for i in (36,144,252) for j in (36,144,252)]
            grid[2],grid[6],grid[11],grid[15]=(144,252,144),(144,36,144),(36,144,36),(252,144,252)
            ids=[grid.index(tuple((252,36)[slot] if b=="1" else 144 for b in v)) for v in a]
            dataset.append(tuple(t["primary"]["score"][j] for j in ids))
            flags.append(tuple(t["primary"]["cap"][j] or t["primary"]["tie"][j] for j in ids))
        for j in (0,1,4,5):
            other_j=j+2
            net=sum(x[j]-x[other_j] for x in dataset)
            low=sum((0 if f[j] else x[j])-(1 if f[other_j] else x[other_j])
                    for x,f in zip(dataset,flags,strict=True))
            high=sum((1 if f[j] else x[j])-(0 if f[other_j] else x[other_j])
                     for x,f in zip(dataset,flags,strict=True))
            check(z["panels"][label]["prefix"][a[j]]==[net,low,high] and low>0,
                  (label,"regrade fixed counts and suffix",j))
            stable_prefix.append((net,low,high))
        rows[label]=dataset
        tagged[label]=flags
    visibility_evidence(add,source,rows,tagged)
    suffix_evidence(add,source,rows,tagged)
    check(len(stable_prefix)==16,"four by four")
    add("Photographs","Balance only the nominal prefix sums",
        "All sixteen comparisons across four photo panels favor balanced prefix sums at fixed counts and suffix. "
        f"Observed gains in total successes range from {min(x[0] for x in stable_prefix)} to {max(x[0] for x in stable_prefix)}. "
        f"The smallest lower bound after freeing all marked grades is {min(x[1] for x in stable_prefix)}. These are fixed-record signs.",
        "tab:eight-prefix sec:factor-main sec:complete",
        "eight-choices.json, panels.*.prefix. For each prefix-zero code subtract the code with only the middle bit changed. Reconstruct all endpoints from score, cap and tie in the four complete grids.")
    for tag,keys in cuts.items():rows[tag]=[v for k in keys for v in rows[k]]
    blocks={**z["panels"],**z["pools"]}
    for tag,grid in rows.items():
        t=blocks[tag]
        n=len(grid)
        gain=[v for v in grid if v[7]>v[0]]
        check(t["meta"]["requests"]==n and len(gain)==t["gains"][0],(tag,"gains"))
        for j,k in enumerate(a):
            col=t["arms"][k]
            parts=[sum(v[j] for v in grid),sum(v[j] for v in gain),
                   sum(v[j]>v[7] for v in grid),sum(not v[j] for v in gain),
                   sum(v[0] and v[7] and not v[j] for v in grid)]
            check([col[u][0] for u in ("hits","kept","add","miss","other")]==parts,(tag,k,"policy"))
            check(col["value3"]==parts[0]+2*parts[1],(tag,k,"triple"))
            check(parts[0]==t["arms"]["111"]["hits"][0]+parts[2]-parts[3]-parts[4],"account")
        for mode,b,o,m,c in (("QP",0,5,1,4),("PQ",2,7,3,6)):
            s=change[tag][mode]
            old=sum(v[m]-v[c] for v in gain)
            matched=sum(v[m]-v[c] for v in grid if v[o]>v[b])
            check([s["terms"][field]["net"][0] for field in ("ordinary","matched","shift")]==
                  [old,matched,matched-old],(tag,mode))
            check(s["read"]==sum(v[m]!=v[c] and (v[7] if b else 1-v[0]) for v in grid),"additional grades")
        for k,values in z["sensitivity"][tag]["lower_lines"].items():
            for j,(x,y) in values.items():
                if k=="101":
                    check([x,y,x+2*y]==[t["arms"][j][key][1] for key in ("all","gains","triple")],"minimum")
                if j=="101":
                    check([-x,-y,-x-2*y]==[t["arms"][k][key][2] for key in ("all","gains","triple")],"maximum")
    for obj in [z["primary"],*({m+t:u for m in ("QP","PQ") for t,u in group[m]["terms"].items()}
                                  for group in change.values())]:
        check(len(obj)==6,"separate families")
        for r in obj.values():
            check(120*r["below"]<119*r["total"]<=120*r["through"],"radius")
        check(sum(F(v["through"],v["total"]) for v in obj.values())>=F(119,20),"coverage")
    link=json.loads((DATA/"complete/links.json").read_bytes())
    for key,n in [("familiar",1088),("single",628)]:
        obj=link[key]
        check(obj["counts"]["rows"]==n*28 and obj["counts"]["selected"]==12*n,(key,"both orders"))
        for k in ("primary","exchange"):check(sum(obj[k].values())==n,(key,k))
    subset=blocks["completed"]
    full=blocks["all"]
    def policy(t,k):
        return [t["arms"][k][field][0] for field in ("hits","kept","add","miss","other")]
    def cells(u):return ", ".join(str(n) for n in u)
    wanted={"U":[514,69,67,9,9],"familiar":[811,124,78,7,11],"single":[463,82,50,5,8],"two":[1412,202,153,24,12],"all":[3200,477,348,45,40],"completed":[1274,206,128,12,19],"previous":[1926,271,220,33,21]}
    check({k:policy(r,"101") for k,r in blocks.items()}==wanted,"101 counts")
    check({k:[s["net"],s["radius"]] for k,s in z["primary"].items()}=={"001.all":[[35,16,62],39],"001.gains":[[51,44,57],24],"100.all":[[126,98,150],43],"100.gains":[[29,19,44],17],"111.all":[[97,71,119],35],"111.triple":[[73,25,99],46]},"six differences")
    check(full["envelope"]=={"101":["1","308/45"],"111":["308/45",None]} and z["sensitivity"]["all"]["universal"]=={"101":["1","277/77"],"111":["366/31",None]},
          "observed and universal leaders")
    q=change["all"]["QP"]
    check([q["terms"][k]["net"][0] for k in ("ordinary","matched","shift")]==[-48,136,184],"recounting QP")
    table=read("eight-tables")["eight-neutral"]["rows"]
    cells_now=[]
    for code in ("000","001","100","101","111"):
        weights=[7 if q=="1" else 1 for q in code]
        scores=policy(full,code)[:2]
        cells_now.append([code,weights[0],weights[-1],"$"+str(F(weights[2],weights[0]))+"$",
                          *scores,full["gains"][0]-scores[1]])
    check(table==cells_now,"site and multiplier ratios")
    vs=[]
    for rival in ("100","101"):
        vs.append([v-w for v,w in zip(policy(full,"001")[:2],policy(full,rival)[:2])])
    check(vs==[[222,-48],[-122,-116]],"different suffix rules")
    check(full["arms"]["001"]["all"]==[122,56,198],"regrade 101 against 001")
    check(full["arms"]["001"]["gains"]==[116,93,141],"retention 101 against 001")
    check(q["split"]==dict(kept=[477,61,97],left=[45,4,16],joined=[289,177,5]),"source change")
    add("Photographs","Equal image sums or equal per-key coefficients",
        "Predicted-to-partner suffix multiplier ratio 7 in 001 and 1/7 in 100, a factor of 49. At the same sites and prefix as 100, 101 uses units. On 4,220 requests the lead of 001 changes from +222 to −122 overall and from −48 to −116 on 522 fixed gains. The 101 advantage over 001 is 56 to 198 overall and 93 to 141 on gains after regrading.",
        "sec:controls tab:eight-neutral tab:eight-choices",
        "eight-choices.json, pools.all.arms. Divide each suffix ratio by the count ratio. Recount the two active responses in each grid. Match 101 minus 001 to the marked ranges.")
    add("Photographs","Fixed candidates on two sets of corrections",
        "On 477 shared gains 61−97=−36. On 45 departing gains 4−16=−12. On 289 entering gains 177−5=+172. Thus −48 on 522 becomes +136 on 766 while holding both candidates fixed.",
        "sec:factor-main sec:complete-anchor tab:eight-mix tab:eight-shift",
        "eight-anchors.json, all.QP.split. One unit per request, including all preview errors. The comparison is retrospective.")
    for k,n in [("completed","Familiar and Single"),("previous","Two cues and U"),("all","All four panels")]:
        grid=blocks[k]
        a,b=policy(grid,"101"),policy(grid,"111")
        add("Photographs",n+", preserving O's sites and balancing its prefix",
            f"{grid['meta']['requests']:,} requests. 101 vs 111 has {a[0]:,} vs {b[0]:,} successes, retains {a[1]} of {b[1]} gains, adds {a[2]}, misses {a[3]} gains and loses {a[4]} other hits. Net {a[0]-b[0]:+d}, at triple value {a[0]-b[0]-2*a[3]:+d}.",
            "sec:complete tab:eight-choices tab:eight-prefix",
            "eight-choices.json, pools."+k+".arms. Take the selected direction in each complete grade grid, one order, one unprefixed wording.")
    add("Photographs","Six comparisons fixed before completing the first two grids",
        "Order 111, 100 and 001 overall, then 100 and 001 on ordinary gains, then 111 at triple value. Net, marked bounds and empirical radius for each are "+
        " / ".join(cells([*z["primary"][s]["net"],z["primary"][s]["radius"]]) for s in
                   ("111.all","100.all","001.all","100.gains","001.gains","111.triple"))+".",
        "sec:complete tab:eight-family",
        "eight-choices.json, primary. Pair histograms within the two panels. The lower and upper grade values use the fixed sample.")
    add("Photographs","What is an original correction worth?",
        "Over all four panels the recorded winning intervals are "+str(full["envelope"])+
        ". The respective guarantees under every allowed regrading are "+str(z["sensitivity"]["all"]["universal"])+
        ". None denotes an unbounded upper end.",
        "sec:complete-value tab:eight-frontier",
        "eight-choices.json, pools.all.envelope and sensitivity.all. Intersect the weak half-lines for every candidate and rival. Ties count.")
    for k in ("completed","all"):
        for m in ("QP","PQ"):
            s=change[k][m]
            d=s["split"]
            add("Photographs",k+", fixed "+m+" answers and changed anchors",
                "Ordinary, matched and shift counts are "+cells([s["terms"][j]["net"][0] for j in ("ordinary","matched","shift")])+
                ". Retained, departing and entering gains, each as size and exclusive M, C successes, are "+
                " / ".join(cells(d[j]) for j in ("kept","left","joined"))+
                f". Additional lookups {s['read']} of {s['eligible']}.",
                "sec:complete-anchor tab:eight-mix tab:eight-shift",
                "eight-anchors.json, "+k+"."+m+". Same answers within the completed grids. Change only the endpoint that differs in nominal prefix weights. Resolution requires both checks.")


def pool_evidence(add):
    d=read("photo-pool")
    panel=d["panels"]
    obs=lambda v,t:v[t]["recorded"]["observed"]
    check(sum(v["pairs"] for v in panel.values())==693 and sum(v["misses"] for v in panel.values())==166,
          "pool totals")
    check([(obs(panel[k],"all"),obs(panel[k],"gain")) for k in ["familiar","single","two","U"]]
          ==[(68,-8),(23,-14),(83,-22),(48,-4)],"opposite panel orderings")
    z=d["joint"]["requests"]
    check(z["cells"]==dict(all=[948,416,194,2662],gain=[48,65,113,296]),"all vs gain")
    for k,wanted in [("requests",[(222,139,290,59),(-48,-81,-8,33)]),
                     ("pairs",[(293,177,383,79),(-66,-112,-11,43)])]:
        obj=d["joint"][k]
        for goal,want in zip(("all","gain"),wanted,strict=True):
            r=obj[goal]
            check(tuple(r[j]["observed"] for j in ("recorded","low","high"))+
                  (r["recorded"]["radius"],)==want,"whole pairs")
        for t,mode in (("all","low"),("gain","high")):
            for j in ("recorded",mode):
                a=obj[t][j]
                n=a["total"]
                check(20*a["below"]<19*n<=20*a["through"],"empirical radius")
        for v,(a,b) in zip(("observed","forced"),
                           [(9984,9985),(6655,6656)] if k=="requests" else [(9989,9990),(6766,6767)],
                           strict=True):
            x=obj["opposite"][v]
            check(a*x["total"] < 10000*x["lower"] <= 10000*x["upper"] < b*x["total"],"joint signs")
    trade=d["replacement"]
    check([v[1]-v[2] for v in trade["requests"]["by_anchor"]]==[211,-48,48,11],"anchors")
    for k,w in [("familiar",[95,33,10]),("two",[141,73,21]),("requests",[347,161,45])]:
        a=trade[k]["changes"]
        check([a["S "+field][0] for field in ("adds","misses","loses other")]==w,"replacement")
    mix=trade["requests"]
    check(mix["crossing"]=={"S":["302/161","262/193","89/36"]},"value of a gain")
    m=mix["changes"]
    check(m["S"]==[141,69,212] and m["K"]==[-81,-146,-2] and m["S misses"]==[161,144,193],
          "replacement sensitivity")
    check(m["S-K on 00"]==[211,145,261] and m["S-K elsewhere"]==[11,-43,73],"double misses")
    add("Photographs","One 7B reading per request across four panels",
        "693 pairs, 4,220 requests, 166 preview errors. Suffix alone gets 3,078 right versus 2,856 with counts alone. On 522 gains the same grades give 361 versus 409. Each panel shows the same split in the recorded counts.",
        "sec:pool tab:pool-order",
        "photo-pool.json, panels and joint.requests.cells. Use one 18-row saliency batch per request at 288 sites, no added field on U. Take K,S in the table as numbers of successes.")
    add("Photographs","Changing individual grades and resampling",
        "Regrading leaves 001 minus 100 at 139 to 290 and −81 to −8. Recorded pair resampling radii 59 and 33. Both signs occur on 99.84 to 99.85 percent of draws, on 66.55 to 66.56 under every regrading. Doubling Single and U gives nets 293 and −66.",
        "sec:pool tab:pool-order",
        "photo-pool.json, joint.requests and joint.pairs. Convolve within-panel sums, bracket the intersection by marginal success and failure bounds. A retrospective finite distribution.")
    add("Photographs","Losses and additions",
        "001 versus O adds 95 and loses 43 on Familiar. Two cues adds 141 and loses 94, including 73 gains. Across all panels 211 of 222 net successes of 001 over 100 come from double misses. By anchor grade the four contributions are 211, −48, 48 and 11.",
        "sec:pool tab:pool-losses",
        "photo-pool.json, replacement. Cross the two anchor grades with both replacement grades and separate O successes by B grade.")
    add("Photographs","When previous corrections are more valuable",
        "001 versus O adds 347 and misses 161 gains plus 45 other successes. The example crosses at 302/161. Extreme attainable ratios over marked grades are 262/193 and 89/36. Counts alone trail O even at unit value.",
        "sec:pool tab:pool-losses",
        "photo-pool.json, replacement.requests. Extremize the raw net and missed gains jointly for 001. The three-option example uses fixed records only.")


def transfer_evidence(add):
    data=read("hint-transfer")
    x=data["primary"]
    check(x==data["exchange"],"word choices and layouts")
    base=x["frozen"]["N"]
    a=base["answers"]["A"]
    neutral=base["answers"]["N"]
    check((base["size"],base["miss"])==(84,0),"frozen N")
    check([a[k][0] for k in ("000","011","001","100","110","111")]==[38,56,65,70,51,80],
          "six named scores on N")
    check([a[k][0] for k in ("PP","QQ","QP","shift")]==[-14,14,-5,28],"frozen comparisons")
    check([neutral[k][0] for k in ("001","110","QQ")]==[57,34,23],"paired neutral")
    p=x["partitions"]
    at_A=x["frozen"]["A"]["answers"]["A"]
    check([p[k]["answers"]["A"]["QQ"][0] for k in ("retained","departures","arrivals")]==[5,9,6]
          and at_A["QQ"][0]==11,"replacement versus turnover")
    check([p[k]["answers"]["N"]["QQ"][0] for k in ("depart_pass","depart_fail")]==[17,-1],
          "departures by balanced grade")
    z=x["MQ_against_named_B"]
    check(z=={"N":[22,5,24,33],"A":[19,0,27,38]},"joint successes")
    check(x["N_MQ_CQ_A_B"]["all"]==[15,0,7,5,13,22,11,11],"triple overlap")
    fixed=x["named"]["frozen"]
    free=x["named"]["reselect"]
    check(free["size"]==[84,76,100] and free["preview_misses"]==[0]*3,"variable eligibility")
    for name,want in (("added",[27,22,32]),("lost",[0,0,3]),("net",[27,19,32])):
        check(free["outcomes"][name]==want,name)
    check(fixed["outcomes"]["net"]==[27,23,31],"fixed net")
    for k,r in (("PP",13),("QQ",12),("QP",10),("shift",12),("A_MQ_vs_A_B",11),("N_MQ_vs_A_B",11)):
        t=x["empirical"][k]["recorded"]
        check(t["radius"]==r and t["below"]*20<19*174**174<=t["through"]*20,k)
    add("Shared preview","Same original corrections across texts",
        "On all 84 N gains (zero preview errors), the six named scores B, MP, MQ, CP, CQ, O are 38, 56, 65, 70, 51, 80. Named PP −14, QQ +14 and QP −5. QQ is 5+9 on N but 5+6 on A.",
        "sec:hint-fixed tab:transfer-all tab:hint-turnover",
        "hint-transfer.json, primary.frozen.N.answers.A and partitions. Select the original neutral gains before reading the prediction word. Keep the selected direction across texts.")
    add("Shared preview","What does one word already recover?",
        "N at MQ and A at B share 33, with 24 for MQ alone and five for the word. Of the 38 solved by A at B, neutral MQ solves 33 and neutral CQ 16. That subset contributes 17 of the neutral net 23.",
        "sec:hint-fixed tab:transfer-all",
        "hint-transfer.json, primary.MQ_against_named_B.N and N_MQ_CQ_A_B.all in ascending binary order.")
    add("Shared preview","Does weighting add anything when both have the word?",
        "With the prediction named, MQ retains all 38 B hits and adds 27. Recorded gain mask net range 23 to 31. Recomputing eligibility with flags gives 76 to 100 gains and net 19 to 32, adding 22 to 32 and losing up to three. All retain correct choices.",
        "sec:hint-fixed tab:transfer-limits",
        "hint-transfer.json, primary.named.frozen and reselect. Optimize eligibility times the signed result independently per request. Resample all 174 groups for the fixed-mask empirical checks.")


def erasure_evidence(add):
    data=read("erasure")
    expected={"mheval7":(134,-62,45,-45,42,0,740,193,24,20,8),
              "mheval3":(259,-28,76,-28,63,19,731,176,18,16,7),
              "mceval7":(47,-13,-1,-6,7,-3,250,104,2,2,1),
              "mceval3":(102,-24,-3,-28,-3,-20,211,67,2,2,1)}
    check(data.keys()==expected.keys(),"deletion panels")
    for key, nums in expected.items():
        t=data[key]
        n=t["requests"]
        g=t["gains"]
        check(n==8*t["groups"]==2*t["cue_orders"],"bare groups")
        original=t["levels"]["gains"]["original"]
        check(original["B"][0]==0 and original["O"][0]==g,"original eligible")
        for u in ("all","gains"):
            for w in ("original","bare"):
                v=t["levels"][u][w]
                contrast=t["contrasts"][u][w]
                for start in ("PP","QQ","QP"):
                    m,c=v["M"+start[0]],v["C"+start[1]]
                    check(contrast[start]==[m[0]-c[0],m[1]-c[2],m[2]-c[1]],"M minus C")
                check(contrast["shift"][0]==contrast["QQ"][0]-contrast["PP"][0],"paired shift")
        for arm,v in t["opposite"].items():
            check(t["levels"]["all"]["bare"][arm]==[x+n//2 for x in v["excess"]],"ceiling")
            check(v["both"][0]+v["one"]+v["neither"]==n//2,"opposite pairs")
            check(v["excess"][0]==v["both"][0]-v["neither"],"choice accounting")
            check(v["same_cue_both_orders"]<=v["pairs"]<=v["orders"]<=v["both"][0],"covered pairs")
        m=t["opposite"]["MQ"]
        s=t["links"]["swap"]
        c=t["contrasts"]["gains"]
        a,b=c["original"],c["bare"]
        right=t["levels"]["all"]["bare"]["MQ"][0]
        check((g,a["PP"][0],a["QQ"][0],b["PP"][0],b["QQ"][0],b["QP"][0],
               right,m["excess"][1],s["original"]+s["both"],s["bare"]+s["both"],s["both"])==nums,
              "frozen choices and opposite targets")
        add("Selection clause",key+" on the original nine-row gains, M less C",
            f"{g} gains. PP, QQ give {nums[1]}, {nums[2]} originally and {nums[3]}, {nums[4]} after deletion. QP after deletion {nums[5]}. Direct switches {nums[8]} and {nums[9]}, with {nums[10]} in common.",
            "sec:erasure tab:erasure-levels tab:erasure-nets",
            "erasure.json, "+key+".contrasts.gains and links.swap. Keep B wrong and O right on the original text and replay the same signed predictions in both.")
        add("Selection clause",key+" with opposite targets at fixed sites",
            f"M at Q gets {right} of {n} on bare text versus a common-answer ceiling of {n//2}, minimum {n//2+nums[7]} under marked-grade changes. Both correct on {m['both'][0]} units covering {m['orders']} orders and {m['pairs']} pairs. Both orders for one cue on {m['same_cue_both_orders']} pairs.",
            "sec:erasure-opposite tab:erasure-opposite",
            "erasure.json, "+key+".opposite.MQ and levels.all.bare.MQ. Use one physical answer for each ordered display and row. Subtract the number of opposite-polarity units. Includes batch row effects.")


def resampling_evidence(add):
    """Verify exact frequencies from integer group polynomials by coefficient packing."""
    from fractions import Fraction
    obj=read("target-resampling")
    paired=read("target-pairs")
    linked=read("target-crossing")
    exact=Counter()
    counts=0
    ktotal=0
    for tag,panel in obj["panels"].items():
        n=panel["pairs"]
        expected={"two":226,"single":157,"familiar":136}[tag]
        check(n==expected and panel["total"]==n**n,"draws")
        mass=n**n
        # Encoding in base 2**bits works since every coefficient is bounded by mass.
        bits=mass.bit_length()
        mask=(1<<bits)-1
        def validate(row,radius=False):
            hist=row["hist"]
            check(sum(t for k,t in hist)==n and min(t for k,t in hist)>0,"pair histogram")
            low=min(k for k,t in hist)
            offset=n*low
            check(sum(k*t for k,t in hist)==row["observed"],"observed sum")
            polynomial=sum(t << ((k-low)*bits) for k,t in hist)
            value=polynomial**n
            positive=negative=through=below=total=0
            x=offset
            while value:
                c=value & mask
                total+=c
                if x>0:positive+=c
                if x<0:negative+=c
                if radius:
                    gap=abs(x-row["observed"])
                    if gap<row["radius"]:below+=c
                    if gap<=row["radius"]:through+=c
                x+=1
                value>>=bits
            check(total==mass and row["negative"]==negative and row["positive"]==positive,"integer tails")
            if radius:
                check(below*20<mass*19<=through*20 and (below,through)==(row["below"],row["through"]),"radius")
        for m in ("word","order","linked"):
            if m not in panel:continue
            for term,t in panel[m].items():
                name,p=term.split(".")
                if m=="linked":
                    check(p=="Q","linked scope")
                    def net(k):
                        return paired[tag][k]["policies"]["own"]["rows"][name]["Q"]
                    v=net("order")-net("word")
                    if name!="extra":
                        check([t[a]["observed"] for a in ("lower","upper")]==
                              linked[tag]["own"]["free"]["bounds"][name],"common choices")
                else:
                    data=paired[tag][m]["policies"]["own"]
                    v=data["rows"][name][p]
                    check([t[a]["observed"] for a in ("lower","upper")]==data["free"]["bounds"][term],"marked choices")
                    if p in ("P","Q"):
                        count=t["upper"]["negative"] if p=="P" else t["lower"]["positive"]
                        exact[name,tag,m,p]=Fraction(count,mass)
                check(t["recorded"]["observed"]==v,"resampled scalar")
                for k in ("recorded","lower","upper"):
                    validate(t[k],k=="recorded")
                    counts+=1
                ktotal+=n
    check(counts==153 and ktotal==9015,"empirical laws")
    w=obj["panels"]["two"]["word"]["repeated.Q"]
    check(w["recorded"]["hist"]==[[-1,11],[0,208],[1,7]] and w["recorded"]["radius"]==8,"negative example")
    add("Repeated errors","Does regrading stability imply resampling stability?",
        "Two cues W under QQ, 11 photo pairs contribute −1, seven contribute +1 and 208 zero. Signed count −4 with single-term symmetric 95% resampling radius 8. The empirical interval [−12,4] includes zero.",
        "sec:target-main sec:target-resampling tab:target-resampling",
        "target-resampling.json, panels.two.word.repeated.Q.recorded. Raise the histogram polynomial to power 226 and sum coefficients in order of absolute deviation from −4.")
    for name in ("repeated","extra","joint","extra_and_joint"):
        entries=[p for k,p in exact.items() if k[0] in name.split("_and_")]
        a=obj["simultaneous"][name]
        check(len(entries)==a["terms"] and sum(entries)>0,"marginals")
        lo=max(Fraction(0),1-sum(1-p for p in entries))
        hi=min(entries)
        check(lo==Fraction(a["lower"]) and hi==Fraction(a["upper"]),"union bound")
        required={"joint":9950,"extra":9923,"extra_and_joint":9873}
        check(lo*10000>required[name] if name in required else hi*10000<104,"sign persistence")
        add("Whole-pair resampling",f"{name.replace('_',' ')}. PP strictly negative and QQ strictly positive in all five matched comparisons under every flagged grading.",
            f"{len(entries)} required signs. Lower and upper probability bounds in percent, rounded to six decimals, {float(100*lo):.6f} and {float(100*hi):.6f}. These concern empirical resamples only.",
            "sec:target-main tab:target-criteria tab:target-resampling sec:target-resampling",
            "target-resampling.json, simultaneous."+name+". For each panel and matching use upper.negative at PP and lower.positive at QQ divided by the number of ordered draws. Subtract the sum of failure rates from one, clip at zero. Take the smallest success rate as an upper bound.")


def target_evidence(add):
    """Rejoin requests by annotated target. Only the logits choose the intervention."""
    from itertools import product
    from collections import defaultdict
    from fractions import Fraction
    from functools import lru_cache

    data,cross=read("target-pairs"),read("target-crossing")
    cohorts=(("familiar","photo_match/fmseen7",136,4,58),
             ("single","photo_match/fmnew7",157,2,42),
             ("two","factor/fxtext7",226,4,50))
    total_ties=0
    selected={}
    for tag,file,groups,width,mistakes in cohorts:
        records=json.loads(gzip.decompress((DATA/(file+".json.gz")).read_bytes()))["examples"]
        check(len(records)==2*width*groups,(tag,"panel"))
        physical=[]
        targets=defaultdict(dict)
        for i,r in enumerate(records):
            p,q=r["preview"]
            display,j=r["display"],r["iteration"]
            check(i==width*(2*r["group"]+display)+j and j in range(width),(tag,i))
            slot=int((p-q)*(1 if j%2 else -1)>0)
            check(r["slot"]==slot,(tag,"prediction"))
            physical.append(slot^display)
            key=(r["group"],r["annotated"]^display)
            check((display,j%2) not in targets[key],"duplicate reply")
            targets[key][display,j%2]=i
            for k in ("score","tie","cap"):
                v=r["primary"][k]
                check(v==r["exchange"][k] and v[0:9:4]==v[9:18:4],"matched layout")
        check(len(targets)==2*groups and sum(r["slot"]!=r["annotated"] for r in records)==mistakes,"targets")

        @lru_cache(None)
        def options(i,photo,free):
            r=records[i]
            side=photo^r["display"]
            # First photo is high on rows 5,7,8. Reflect those rows for second.
            m,c,o=(3,1,0) if side else (5,7,8)
            s=r["primary"]
            return tuple(product(*[(0,1) if free and (s["tie"][z] or s["cap"][z])
                                    else (s["score"][z],) for z in (4,o,m,c,m+9,c+9)]))

        for i,a in enumerate(physical):
            cols=(4,8,5,7,14,16) if records[i]["slot"]==0 else (4,0,3,1,12,10)
            check(not any(records[i]["primary"]["cap"][k] for k in cols),"selected cap")
            total_ties+=len(options(i,a,True)).bit_length()-1

        # Use independent edge tests rather than the product identity of Appendix T.
        def grade(x,y):
            n=(1-x[0])+(1-y[0])
            good=x[1]*y[1]
            m,c,s,t=[x[k]*y[k] for k in range(2,6)]
            return (int(good and n==2),int(good and n==1),int(good and n>0)),(1,m,c,s,t,m-c,s-t,s-c)

        for mode,out in data[tag].items():
            if mode=="cross":continue
            word=mode=="word"
            pairs=[]
            for block in targets.values():
                if word:
                    pairs.extend((block[d,0],block[d,1]) for d in range(2))
                else:
                    pairs.extend((block[0,v],block[1,v]) for d,v in block if d==0)
            check(sorted(i for p in pairs for i in p)==list(range(len(records))),"partition")
            check(out["layouts_agree"] and len(pairs)==out["policies"]["own"]["matches"],"edge count")
            names=("repeated","extra","joint")
            cols=("G","MP","CP","MQ","CQ","P","Q","X")
            preview=Counter()
            partner=Counter()
            for a,b in pairs:
                mark="".join(str(int(records[i]["slot"]==records[i]["annotated"])) for i in (a,b))
                preview[mark]+=1
                first,second=(options(i,physical[i],False)[0] for i in (a,b))
                if grade(first,second)[0][0]:partner[mark]+=1
            check(out["previews"]==dict(choices=preview,both_gain_choices=partner)
                  and set(partner)=={"11"},"two preview decisions")
            for policy,panel in out["policies"].items():
                nums=Counter()
                sets=defaultdict(set)
                bounds=defaultdict(Counter)
                rows=panel.get("rows")
                for i,j in pairs:
                    a,b=physical[i],physical[j]
                    routes={"own":((a,b),),"first":((a,a),),"second":((b,b),),
                            "either":{(a,a),(b,b)}}[policy]
                    if rows:
                        (u,v),=routes
                        x,y=options(i,u,False)[0],options(j,v,False)[0]
                        on,scores=grade(x,y)

                        def addrow(label,s):
                            sets[label].add(records[i]["group"])
                            for name,num in zip(cols,s):nums[label,name]+=num
                        for label,onoff in zip(names,on):
                            if onoff:addrow(label,scores)
                        for side,r,z in (("A",x,y),("B",y,x)):
                            if r[:2]!=(0,1):continue
                            labels=["all","other_right" if z[0] else "other_wrong"]
                            labels+=(["shared"] if z[:2]==(0,1) else ["only",f"other{z[0]}{z[1]}"])
                            for name in labels:
                                for prefix in ("pooled",side):
                                    addrow(prefix+"_"+name,grade(r,r)[1])
                    for free in (False,True):
                        choices={grade(x,y) for u,v in routes for x in options(i,u,free) for y in options(j,v,free)}
                        for w,label in enumerate(names):
                            for f in (0,5,6,7):
                                values=[z[w]*v[f] for z,v in choices]
                                bounds[free,"lo"][label+"."+cols[f]]+=min(values)
                                bounds[free,"hi"][label+"."+cols[f]]+=max(values)
                if rows:
                    for row,d in rows.items():
                        check(len(sets[row])==d["groups"] and all(nums[row,k]==d[k] for k in cols),(tag,mode,policy,row))
                for free,g in enumerate(("fixed","free")):
                    for key,lo in bounds[free,"lo"].items():
                        check(panel[g]["bounds"][key]==[lo,bounds[free,"hi"][key]],(tag,mode,policy,g,key))
            selected[tag,mode]=out["policies"]["own"]["rows"]
        check((set(data[tag]) - {"cross"}==({"order","word"} if width==4 else {"order"})),"matching domain")
        if width!=4:continue

        for mode,q in cross[tag].items():
            for stress in ("fixed","free"):
                counts=Counter()
                local=Counter()
                totals=defaultdict(lambda:[0,0,0,0])
                for (group,photo),v in targets.items():
                    ids=[v[k] for k in ((0,0),(0,1),(1,0),(1,1))]
                    original=tuple(physical[i] for i in ids)
                    if mode=="own":
                        choices={original}
                    elif mode=="photo":
                        choices={(u,)*4 for u in original}
                    else:
                        check(mode=="display","route policy")
                        choices={(u,u,v,v) for u in original[:2] for v in original[2:]}
                    counts[str(len(choices))]+=1
                    feasible=set()
                    for choice in choices:
                        axes=[options(i,z,stress=="free") for i,z in zip(ids,choice)]
                        for answers in product(*axes):
                            delta=[0,0]
                            for a,b,sign in ((0,2,1),(1,3,1),(0,1,-1),(2,3,-1)):
                                on,scores=grade(answers[a],answers[b])
                                for k in (0,1):delta[k]+=sign*on[2*k]*scores[6]
                            feasible.add(tuple(delta))
                    local[tuple(sorted(feasible))]+=1
                    for k in (0,1):
                        values=[p[k] for p in feasible]
                        totals[group][2*k]+=min(values)
                        totals[group][2*k+1]+=max(values)
                check(q["choices"]==counts and q["squares"]==sum(counts.values())==2*groups,"linked choices")
                reachable={(0,0)}
                for points,n in local.items():
                    for _ in range(n):
                        reachable={(a+u,b+v) for a,b in reachable for u,v in points}
                test=q[stress]
                for k,name in enumerate(("repeated","joint")):
                    lo=min(r[k] for r in reachable)
                    hi=max(r[k] for r in reachable)
                    check([lo,hi]==test["bounds"][name],(tag,mode,stress,name))
                    margins=sorted((t[2*k] if lo>0 else -t[2*k+1] for t in totals.values()),reverse=True)
                    erase=next((i for i in range(len(margins)) if sum(margins[i:])<=0),None)
                    check(erase==test["delete"][name],("whole pairs",mode,name))
                if tag=="two":
                    check(all(a>0>b for a,b in reachable),"crossing direction")
                    roots=[Fraction(a,a-b) for a,b in reachable]
                    check(len(test["roots"])==2,"two roots")
                    for value,cert in zip((min(roots),max(roots)),test["roots"]):
                        used=Counter()
                        a,b=0,0
                        for e in cert["witness"]:
                            points=tuple(sorted(map(tuple,e["choices"])))
                            check(tuple(e["take"]) in points and e["count"]>0,"attaining choice")
                            used[points]+=e["count"]
                            a+=e["count"]*e["take"][0]
                            b+=e["count"]*e["take"][1]
                        check(used==local and [a,b]==cert["endpoints"] and
                              value==Fraction(a,a-b)==Fraction(cert["root"]),"attained sharp root")
                else:
                    check(test["roots"] is None and any(a*b>=0 for a,b in reachable),"unforced crossing")

    check(total_ties==401,"selected ties")
    check(len(selected)==5,"available matches")
    for (tag,mode),rows in selected.items():
        label="descriptions" if mode=="word" else "display orders"
        names=("repeated","extra","joint")
        counts=[rows[k] for k in names]
        out=data[tag][mode]["policies"]
        detail=", ".join(f"{k} {r['G']} ({r['MQ']} − {r['CQ']} = {r['Q']:+d}, QP {r['X']:+d})"
                         for k,r in zip(names,counts))
        frees=[out["either"]["free"]["bounds"][k+".X"] for k in names]
        check(counts[0]["G"]+counts[1]["G"]==counts[2]["G"],"matches")
        if mode=="order":check(frees[0][1]<0,"counts-only lead")
        add("Same target",f"{tag.capitalize()} by {label}. Read QQ, then QP.",
            f"{out['own']['matches']} matches. {detail}. QP with either shared prediction and free marks gives {frees}.",
            "tab:target-criteria tab:target-ranges",
            f"target-pairs.json, {tag}.{mode}.policies. Rejoin data/{next(f for key,f,*_ in cohorts if key==tag)}.json.gz by group and target, use preview, display and cue. Both control replies must pass.")
    w=data["two"]["word"]["policies"]["own"]
    r=w["rows"]
    for name,n,qq,qp in (("right",109,72,12),("wrong",117,2,-34)):
        t=r["pooled_other_"+name]
        check((t["G"],t["Q"],t["X"])==(n,qq,qp),"partner results")
    check([r[k]["G"] for k in ("pooled_shared","pooled_only","pooled_other10","pooled_other11")]==[76,150,5,104],"other O")
    check([r[k]["Q"] for k in ("A_shared","B_shared","A_only","B_only")]==[-9,-3,12,74],"with and without")
    add("Same target","Where does the question-start lead arise on Two cues?",
        "B correct under the other description on 109 of 226 gains, QQ +72 and QP +12. The other 117 give +2 and −34. The 76 gains with a second gain give −9 and −3 at QQ. The other 150 give +12 and +74. Five of 109 fail O under the other description.",
        "sec:target-main tab:target-versions",
        "target-pairs.json, two.word.policies.own.rows. Count each original request separately and partition by the other B and O grades.")
    for which,roots,drops in (("fixed",["4/69","4/69"],4),("free",["9/61","1/73"],1)):
        check([z["root"] for z in w[which]["curves"]["Q"]]==roots and
              w[which]["drops"]["repeated.Q"]==drops,"paired zeros")
    check([w["free"]["bounds"][k+".Q"] for k in ("repeated","joint")]==[[-9,-1],[52,72]],"wording signs")
    add("Same target","Require two correct replies at Q. What changes when one equal-split error suffices?",
        "Two cues, 38 matches on 28 pairs yield 11 − 15 = −4. Adding 104 yields −4 + 95 − 26 = +65. Free marks give [−9,−1] and [52,72]. Removing four whole pairs, or one with free marks, can erase the first guarantee. Weighted zeros at 4/69, earliest 1/73 and latest 9/61.",
        "sec:target-main tab:target-criteria sec:target",
        "target-pairs.json, two.word.policies.own. Read repeated, extra and joint from rows. Recompute eligibility in each completion. The five possible contributions stay ordered.")
    for tag in ("familiar","two"):
        lines=[]
        for policy,panel in cross[tag].items():
            q=panel["free"]
            s=q["bounds"]
            values=[v["root"] for v in (q["roots"] or [])]
            lines.append(f"{policy} {s['repeated']} to {s['joint']}, roots {values or 'not forced'}")
        observed=[selected[tag,"order"][k]["Q"]-selected[tag,"word"][k]["Q"] for k in ("repeated","joint")]
        check(observed==([16,-12] if tag=="two" else [-2,-1]),"paired endpoints")
        add("Same four replies",f"{tag.capitalize()} at Q, order minus wording. R then J.",
            f"Recorded {observed}. "+". ".join(lines)+".",
            "fig:target-pairs tab:target-crossing sec:target-cross",
            f"target-crossing.json, {tag}. All reachable aggregate endpoint pairs by disjoint squares, keeping each answer shared. Verify every stored assignment and both extremal zeros.")


def agreement_evidence(add):
    """Reconstruct the two signed components without evaluating new model inputs."""
    from fractions import Fraction as F
    from itertools import product
    reports=read("agreement")
    def raw(key):
        return json.loads(gzip.decompress((DATA/(key+".json.gz")).read_bytes()))
    def selected(row,slot,layout,key):
        grades=row[layout][key] if layout else row[key]
        check(len(grades)==18,"two starts")
        u=1-2*slot
        check(grades[4]==grades[13] and grades[4+4*u]==grades[13+4*u],"ordinary anchors")
        return tuple(grades[j] for j in (4,4+4*u,4+u,4+3*u,13+u,13+3*u))
    def parts(z):
        b,o,v,k,s,w=z
        if b>=o:return [0]*6
        p,q=v-k,s-w
        if k==s:return [q-p,0,q-p,q-p,0,0]
        return [0,q-p,q-p,p-q,p,q]
    def interval(z,free):
        values=[parts(row) for row in product(*[(0,1) if mark else (x,)
                                                 for x,mark in zip(z,free,strict=True)])]
        return [(min(k),max(k)) for k in zip(*values,strict=True)]
    totals=["agree","differ","total","excess","P_differ","Q_differ"]
    rows={"familiar":"photo_match/fmseen7","single":"photo_match/fmnew7","two":"factor/fxtext7"}
    seen=[]
    identified=[0,0,0]
    minima=[]
    for key,title in (("familiar","Familiar"),("single","Single"),("two","Two cues"),
                      ("U","Original"),("N","Unknown"),("A","Predicted"),("X","Opposite")):
        now=reports["photos"][key]
        prefix=rows.get(key,"hint/hteval7")
        score=now["counts"]
        observed=[]
        for layout in ("primary","exchange"):
            records=[]
            bounds=[[0,0] for _ in totals]
            for row in raw(prefix)["examples"]:
                a,b=row["preview"]
                slot=int(a>b if row["iteration"]%2 else b>a)
                check(slot==row["slot"],"preserve preview")
                if key not in rows and row["word"]!={"U":0,"N":1,"A":2+slot,"X":3-slot}[key]:
                    continue
                z,t,c=[selected(row,slot,layout,field) for field in ("score","tie","cap")]
                free=tuple(max(u,v) for u,v in zip(t,c))
                records.append((z,free))
                for pair,(lo,hi) in zip(bounds,interval(z,free),strict=True):
                    pair[0]+=lo
                    pair[1]+=hi
            check(len(records)==now["requests"],key)
            if layout=="primary":observed=records
            check(observed==records and now["same_marks"],"two layouts")
            check(dict(zip(totals,bounds,strict=True))==now["flags"][layout]["bounds"],"joint envelopes")
            check(min(bounds[2][0],bounds[3][0])>0 and now["robust"],"retained majority")
        cells=Counter()
        for (b,o,v,k,s,w),_ in observed:
            if b>=o:continue
            for name in ("all","agree" if k==s else "differ",str(k)+str(s)):
                for term,val in (("mass",1),("P",v-k),("Q",s-w),("shift",s+k-v-w),
                                 ("forward",k*s*(1-v)*(1-w)),("reverse",v*w*(1-k)*(1-s))):
                    cells[name,term]+=val
        for name,bucket in (score["cells"]|{k:score[k] for k in ("all","agree","differ")}).items():
            check(all(cells[name,t]==n for t,n in bucket.items()),(key,name))
        e,l,d=score["agree"],score["differ"],score["all"]
        net=score["cells"]["01"]["mass"]-score["cells"]["10"]["mass"]
        check(net==score["S"]-score["K"] and d["Q"]-d["P"]==e["shift"]+l["shift"],key)
        seen.append(l["Q"])
        minima.append(bounds[3][0])
        for j,name in enumerate(("marginal_bounds","bounds","pair_bounds")):
            lo,hi=score[name]["shift_agree"]
            check(lo<=e["shift"]<=hi,"observed agreement inside envelope")
            identified[j]+=int(2*lo>d["shift"])
        pointer=f"data/{prefix}.json.gz and agreement.json, photos.{key}. Keep B wrong, O right. C at P and M at Q define equality. Sum M minus C per start."
        add("Agreement on gains",title+" at 288 sites. Counts have the original panel denominator.",
            f"{d['mass']} of {len(observed)} are gains. PP and QQ give {e['P']:+} and {e['Q']:+} on {e['mass']} agreements, "
            f"{l['P']:+} and {l['Q']:+} on {l['mass']} disagreements. The shift is {e['shift']:+} plus {l['shift']:+}. QP gives {net:+}.",
            "sec:agreement tab:agreement-levels tab:agreement-margins",pointer)
    check(seen==[-3,0,-6,2,5,-2,5],"late comparison with disagreement")
    check(minima==[54,19,75,15,8,11,17],"flagged majority floors")
    check(identified==[0,3,7],"majorities guaranteed by each disclosure")
    sample=reports["photos"]["familiar"]["counts"]
    check([sample["cells"][k]["mass"] for k in ("11","00","10","01")]==[81,8,25,17],"Familiar row")
    add("Opening example","Does the lead at Q come from cases where isolated changes disagree?",
        "On Familiar the 89 agreements are 81 joint passes and eight joint failures. The other 42 give 17 isolated suffix passes against 25 count passes. The same 42 give 17 versus 20 at Q.",
        "fig:control sec:intro tab:agreement-levels tab:agreement-margins",
        "agreement.json, photos.familiar.counts. The QQ lead is 43 minus three. QP gives 17 minus 25. W on disagreements is 17 minus the disagreement QQ sum.")
    add("Retained summaries","Which observed agreement majorities are logically forced?",
        "Zero of seven with the four totals and gain count, three with the disagreement count too, all seven with every pair intersection.",
        "tab:agreement-margins tab:agreement-bounds sec:agreement-summary",
        "agreement.json, photos.*.counts. Compare twice the lower endpoint of shift_agree against the signed total. For sharper constraints retain unit weights.")
    add("Flag conditions","Do isolated agreements supply more than half of a positive shift under regrading?",
        "All seven do in both layouts. Minima of agreement minus disagreement are 54, 19, 75, 15, 8, 11 and 17 in table order.",
        "tab:agreement-flags sec:agreement",
        "agreement.json, photos.*.flags. Free distinct selected active ties and no-stop calls in every request. Optimize total and excess directly, including entry into the gain set.")
    preview=raw("preview")
    for reader,code in (("7B","poeval7"),("Smol","poevals")):
        data=raw("page_onset/"+code)["examples"]
        sizes=Counter(r["group"] for r in data)
        check(len(data)==834 and len(sizes)==173,"document denominator")
        messages=[]
        for label,field in (("anls","score"),("exact","exact")):
            report=reports["pages"][reader+"_"+label]["points"]
            values=Counter()
            for row,(x,y) in zip(data,preview,strict=True):
                slot=int(y>x)
                check(slot==row["slot"],"page route")
                b,o,v,k,s,w=map(lambda t:F(str(t)),selected(row,slot,None,field))
                if b>=o:continue
                ends=sorted({b,o,*(u for u in (v,k,s,w) if b<u<o)})
                for low,high in zip(ends,ends[1:]):
                    p=int(v>=high)-int(k>=high)
                    q=int(s>=high)-int(w>=high)
                    name="agree" if (k>=high)==(s>=high) else "differ"
                    for term,amount in (("mass",1),("P",p),("Q",q),("shift",q-p)):
                        values[name,term]+=F(100,len(sizes)*sizes[row["group"]])*(high-low)*amount
            for (name,t),val in values.items():
                check(math.isclose(val,report[name][t],abs_tol=1e-12),"common graded thresholds")
            parts_=[float(values[n,"shift"]) for n in ("agree","differ")]
            messages.append(f"{label.upper()} {parts_[0]:+.3f} and {parts_[1]:+.3f}")
        add("Agreement on pages",reader+" over 834 original records, agreement then disagreement.",
            "Contributions to the shift in points. "+", ".join(messages)+".",
            "tab:agreement-levels tab:page-onset-primary",
            "agreement.json, pages."+reader+"_*. Split each gain at all four control grades before averaging within components and across 173 components.")


def role_comparison(add):
    """Rebuild the selection, ten grades, four-mask cells and flag envelopes."""
    from itertools import product
    stats=read("prefix-roles")
    review=read("role-totals")["panels"]
    modes="PVDQ"
    terms=["gain",*modes,"Q-V","D-P","Q-D","V-P"]
    check(stats["terms"]==terms[1:],"query order")
    boot=stats["bootstrap"]
    check((boot["seed"],boot["draws"],boot["order"],boot["contrasts"])==
          (261423,100000,95000,16),"query interval design")
    def raw(p):return json.loads(gzip.decompress(p.read_bytes()))
    previews=raw(DATA/"photo_match"/"preview.json.gz")
    def outcomes(x):
        g=int(x[0]<x[1])
        p,v,d,q=[g*(x[j]-x[j+1]) for j in range(2,10,2)]
        return [g,p,v,d,q,q-v,d-p,q-d,v-p]
    flags=[]
    for name,prior,tag,pairs,stride in (("qrseen7","fmseen7","prior",136,8),
                                       ("qrnew7","fmnew7","single",157,4)):
        obj=stats["panels"][name]
        choices=[]
        for (yl,nl),(yr,nr) in previews[tag]:
            choices.extend((int(yl-nl<yr-nr),int(yl-nl>yr-nr)))
        active=raw(DATA/"prefix_roles"/(name+".json.gz"))["examples"]
        old=raw(DATA/"photo_match"/(prior+".json.gz"))["examples"]
        check(len(active)==len(old)==len(choices)==pairs*stride,"panel sizes")
        ordered=[17,18,0,1,4,5,8,9,12,13]
        alternate=[17,16,2,3,6,7,10,11,14,15]
        same=all(r["primary"]["score"]==r["exchange"]["score"] for r in active)
        check(same==obj["same_grades"],"grade veto")
        for layout in ("primary","exchange"):
            result=obj[layout]
            observed=[];low=[];high=[];summary=Counter();attempts=[]
            flags_seen=affected=0
            all_calls=[]
            for i,(r,before,s) in enumerate(zip(active,old,choices,strict=True)):
                check(r["group"]==i//stride and r["iteration"]%2==i%2 and
                      r["slot"]==before["slot"]==s,"role direction")
                t=r[layout]
                check(t["score"][16:19]==t["score"][19:],"anchors")
                sel=alternate if s else ordered
                bits=[t["score"][k] for k in sel]
                attempts.append(bits)
                plus=outcomes(bits)
                observed.append(plus)
                free=[(0,1) if t["tie"][k] or t["cap"][k] else (t["score"][k],) for k in sel]
                flags_seen+=sum(len(v)==2 for v in free)
                affected+=any(len(v)==2 for v in free)
                def raw_net(x):
                    return [int(x[0]<x[1])]+outcomes([0,1]+list(x[2:]))[1:]
                all_calls.append([raw_net(bits)]+[raw_net(x) for x in product(*free)])
                values=[outcomes(x) for x in product(*free)]
                low.append(list(map(min,zip(*values))))
                high.append(list(map(max,zip(*values))))
                if plus[0]:
                    summary["".join(str(2*u+v) for u,v in zip(bits[2::2],bits[3::2]))]+=1
            net=dict(zip(terms,map(sum,zip(*observed)),strict=True))
            check(net==result["totals"] and result["joint"]==dict(summary),"role estimates")
            check(result["flagged"]["calls"]==flags_seen and result["flagged"]["requests"]==affected,
                  "flag counts")
            for j,k in enumerate(terms):
                lo,hi=[sum(r[j] for r in array) for array in (low,high)]
                check([lo,hi]==result["flagged"]["ranges"][k],"all ten selected grades")
                if j and layout=="primary":
                    check(abs(100*net[k]/len(active)-obj["interval"][k]["value"])<1e-10,"levels")
            arms=["B","O","MP","CP","MV","CV","MD","CD","MQ","CQ"]
            for j,key in enumerate(arms):
                check(result["success"][key]==sum(z[j] for z in attempts),"overall successes")
                check(result["recovered"][key]==sum(z[j] for z in attempts if z[0]<z[1]),"on gains")
            def mass(f):return sum(n for k,n in summary.items() if f(*k))
            stable=mass(lambda p,v,d,q:p==q)
            dv=mass(lambda p,v,d,q:p==q and p!=v)
            dd=mass(lambda p,v,d,q:p==q and p!=d)
            any_=mass(lambda p,v,d,q:p==q and (v!=p or d!=q))
            a=mass(lambda p,v,d,q:p!=q and v==p and d==q)
            b=mass(lambda p,v,d,q:p!=q and v==q and d==p)
            check(result["stable"]==dict(total=stable,V=dv,D=dd,either=any_),"endpoint agreement")
            check(result["changes"]==dict(visual=a,other=b,rest=net["gain"]-stable-a-b),"mixed cells")
            fixed=review[name]
            check(fixed["records"]==len(active) and fixed["panel"]==obj["panel"],"same-query panels")
            scored=fixed[layout]
            for c,subset in (("A",lambda g:True),("H",bool),("E",lambda g:not g)):
                for j,k in enumerate(terms[1:],1):
                    count=lo=hi=0
                    for pts in all_calls:
                        vals=[d[j] if subset(d[0]) else 0 for d in pts]
                        count+=vals[0]
                        lo+=min(vals)
                        hi+=max(vals)
                    check(scored["terms"][k][c]==dict(count=count,range=[lo,hi]),"partition "+k+c)
                    if c=="H":check(count==net[k],"signed recovery")
            x=scored["terms"]
            for p in x.values():
                check(p["A"]["count"]==p["H"]["count"]+p["E"]["count"],"all=gains+remaining")
            signs=[("P","A",-1),("V","A",1),("P","H",-1),("V","H",-1)]
            for flag in ("observed","adverse"):
                def strict(cell,s):
                    v=[cell["count"]] if flag=="observed" else cell["range"]
                    return min(s*r for r in v)>0
                check(scored[flag] and all(strict(x[k][c],s) for k,c,s in signs),"two rankings")
        check(fixed["primary"]==fixed["exchange"],"both partitions")
        gap=obj["interval"]["V-P"]
        check(all(obj["interval"][k]["low"]>0 and
                  all(obj[s]["flagged"]["ranges"][k][0]>0 for s in ("primary","exchange"))
                  for k in terms[5:]),"removal contrasts")
        check(all(obj["interval"][k]["low"]<0<obj["interval"][k]["high"] for k in "VD"),"mixed limits")
        add("Conclusion and query masks",name+" under the same first weighted query",
            f"Of {len(active)} requests the M minus C net goes from {x['P']['A']['count']} to "+
            f"{x['V']['A']['count']:+d} overall and from {x['P']['H']['count']} to {x['V']['H']['count']} on gains. "+
            f"The reversal overall and C lead on gains persist under every allowed regrading. V minus P on gains gives "+
            f"{x['V-P']['H']['count']} signed units or {gap['value']:.2f} points [{gap['low']:.2f}, {gap['high']:.2f}].",
            "sec:roles tab:fixed-query tab:same-query tab:role-contrast tab:role-free",
            f"data/prefix_roles/{name}.json.gz, role-totals.json and prefix-roles.json. P and V differ only in the direct offset at the first closer, second opener and last closer. Enumerate flagged ten-call assignments jointly. The overall comparison is retrospective. The interval is for the prespecified difference on gains only.")
        primary=obj["primary"]
        totals=primary["totals"]
        change=primary["changes"]
        after=primary["stable"]
        add("Direct query masks",name+" at 288 sites",
            f"On {totals['gain']} gains, M minus C in P, V, D, Q order is "+
            ", ".join(str(totals[k]) for k in modes)+f". Of {sum(change.values())} endpoint changes, "+
            f"{change['visual']} have V=P and D=Q, {change['other']} have V=Q and D=P. "+
            f"Among {after['total']} agreements, {after['either']} have at least one mixed departure.",
            "sec:roles tab:role-contrast tab:role-cells tab:role-free",
            f"data/prefix_roles/{name}.json.gz. Use the earlier {tag} preview logits for selection. The two anchors enter once. See prefix-roles.json for simultaneous limits and results of the separate layout checks.")
        flags.append([obj["decision"][kind]["passed"] for kind in ("visual","other")])
    expected=dict(zip(("visual","other"),(all(v) for v in zip(*flags)),strict=True))
    check(expected==stats["common"] and sum(expected.values())<=1,"shared pattern")
    add("Joint criterion","Which pattern passes on both panels?",
        "Passed "+", ".join(k for k,v in expected.items() if v) if any(expected.values()) else "Neither pattern passes all requirements.",
        "sec:roles tab:role-contrast tab:role-drift","prefix-roles.json. Both panels must satisfy all prespecified inequalities in the 16-term family and the fixed-input bounds, with exact grades on exchange. Recompute via checks/estimates.py prefix-roles.")


def order_evidence(add):
    from fractions import Fraction as F
    # Compare the question numerator to the affine threshold. Keep rationals through the test.
    def total(k,s,p):
        return sum(F(s, k+(s if p=="P" else k)*j) for j in range(1,k+1))
    small=read("onset-illustration")
    c,d=F(small["alpha"]),F(small["beta"])
    check(small["K"]==small["T"]==8 and small["k"]==[4,5,6,7],"toy design")
    for s in (4,7):
        theta=(total(4,s,"P")+total(7,s,"P"))/2
        check(theta==c*s+d,"toy threshold")
        for p in ("P","Q"):
            points=[total(k,s,p)-theta for k in small["k"]]
            check(points==list(map(F,small["scores"][str(s)][p])),"toy signs")
            check(all((a<b if p=="P" else a>b) for a,b in zip(points,points[1:])),"toy slope")
    check(small["success"]=={"P":"0011","Q":"0101"},"toy answers")
    add("Two-layer reader","Eight sites, with the first image assigned four or seven units.",
        "At fixed assigned sum the logit increases with the first image’s count for P and decreases for Q. Only C passes among the controls under P, only M under Q.",
        "fig:onset sec:onset-order","onset-illustration.json. Subtract the midpoint threshold for each sum from all eight corresponding rational values. The four endpoints per start specify the four reads.")
    order=read("onset-order")
    check((order["low"],order["high"],order["K"],order["T"])==(144,252,288,288),"quota pair")
    smallest=1
    for p,pattern in (("P","0011"),("Q","0101")):
        scores=[total(k,s,p)-F(s,288)-F(33,8) for k in (144,252) for s in (144,252)]
        check(all(abs(float(x)-y)<1e-12 for x,y in zip(scores,order["scores"][p],strict=True)),"opener score")
        check("".join(str(int(x>0)) for x in scores)==order["answers"][p]==pattern,"opener switch")
        smallest=min(smallest,*map(abs,scores))
    check(smallest>F(1,16) and abs(float(smallest)-order["margin"])<1e-12,"opener margin")
    add("Reader examples","Can identical site features within each image give either control the lead?",
        "At the photo quotas, one two-layer reader gives B,M,C,O = 0011 under P and 0101 under Q. Its smallest absolute score exceeds 1/16.",
        "tab:onset-order sec:onset-order","onset-order.json. Compare the exact opener sum with 33/8 + s/288. A construction for a fixed quota pair, without a frequency or mechanism claim.")
    partial=read("partial-schedule")
    check(partial["order"]=="BMCO" and partial["size"]==288,"partial-row reader")
    def verify_score(s,k,rho,protect):
        a=F(s,k)
        direction=(k>s)-(k<s)
        early=F(0)
        total=F(0)
        for j in range(1,k+1):
            delta=direction*rho*((2*j<=k)-(2*j>k+1))
            early+=a*(1+delta)
            visible_mass=early if j>protect else j*a
            check(abs(visible_mass-a*j)<=rho*a*min(j,k-j),"visible coefficient bound")
            total+=a/(1+visible_mass)
        check(early==s,"nominal sum")
        return total-F(33,8)-F(s,288)
    check(len(partial["cases"])==2,"two perturbation classes")
    for q,test in enumerate(partial["cases"]):
        check(test["protect"]==q and len(test["table"])==4,"first-row choice")
        seq=[]
        for pct,row in zip((0,2,3,4),test["table"]):
            rho=F(pct,100)
            check(rho==F(row["rho"]) and row["protect"]==q and row["Q"]=="0101","class")
            margins=[verify_score(s,k,rho,q) for k in (144,252) for s in (144,252)]
            for code,x in zip("BMCO",margins):
                check(float(x)==row["P_margins"][code],"exact converted margin")
            seq.append("".join(str(int(x>0)) for x in margins))
            check(row["P"]==seq[-1],"perturbed decisions")
        check(seq==["0011","0011","0001","0101"],"rank reversal")
        units=[]
        for code,k,s,d in [("C",252,144,1),("M",144,252,-1)]:
            low,high=test["zero_brackets_millionths"][code]
            check(0<low<high==low+1<10**6,"bracket")
            check(verify_score(s,k,F(low,10**6),q)*d>0>verify_score(s,k,F(high,10**6),q)*d,"strict root endpoints")
            units.append(f"{code} ({low}, {high})")
        add("Partial visibility","Keep the first row fixed." if q else "Allow all partial rows to change.",
            "P in BMCO order at 0%, 2%, 3%, 4% gives "+", ".join(seq)+". Zero brackets in millionths of relative multiplier change, "+" and ".join(units)+". Q stays 0101.",
            "sec:partial-schedule tab:partial-schedule","partial-schedule.json, cases."+str(q)+". Accumulate signed deviations on the first and last halves. Restore uniform division for protected and complete rows. Evaluate F minus 33/8+s/288 as exact fractions. This is the constructed reader only.")
    exact=read("onset-exact")
    seen=Counter()
    for key,case in exact["settings"].items():
        k0,t0,p=key.split(".")
        K,T=int(k0),int(t0)
        zs=[total(k,s,p)/(T+5) for k in (K//2,7*K//8) for s in (T//2,7*T//8)]
        seen.update(zs)
        check([int(z*10000) for z in zs]==case["bins"],"finite table")
        answers="".join(str(int(any(a<10000*z<b for a,b in
                      ((112,122),(130,300),(359,370),(390,500))))) for z in zs)
        check(answers==case["sites"]==("0011" if K==96 else "0101"),"width example")
    check(len(seen)==exact["distinct"]==20 and sum(seen.values())==24 and
          exact["free_binary_patterns"]==2**20,"distinct inputs")
    add("Theory","Can the same forward switch persist with either onset?",
        "A different head switches from 0011 at 96 sites to 0101 at 384 under P and Q with both schedules. There are 20 distinct scalars in the 24 readings.",
        "tab:onset-exact sec:onset-exact","onset-exact.json. Evaluate the rational series. The full interpolation result fixes one head per consistent labeling.")


def paired_evidence(add):
    """Check the roles of labels, margins, sampling and grading separately."""
    from fractions import Fraction as F
    items=read("item-components")
    selected={r["model"]:r for r in items["rows"] if r["grade"]=="score" and r["run"]=="I"}
    seven=selected["7"]
    check([seven[k]["D"] for k in ("full","outside","isolated")]==[-20,-1,3],"item sensitivity")
    check(seven["full"]["pairs"]-seven["outside"]["pairs"]==78 and seven["isolated"]["A"]==75,"item graph")
    check([selected["3"]["isolated"][k] for k in ("pairs","common","forward","reverse")]==[67,55,27,0],"isolated switches")
    add("Shared names","Parsed amounts, run I. Removing connected pairs or retaining isolated pairs.",
        "Removing the largest component (78 pairs) moves the 7B signed gain count from -20 to -1. On 67 isolated pairs the count is +3 against +75 overall. The 3B fixed-total path gives 27 forward and no reverse switches on 55 common gains there.",
        "tab:item-groups","item-components.json, rows with grade score and run I. See ITEMS.md for the graph.")
    x=read("rematching")
    old=read("width-links")
    total=constant=below=above=0
    for grade in ("score","exact"):
        for key,row in x[grade].items():
            if key in old[grade]:
                check(old[grade][key]["signed"]["ranges"]==row["net_limits"],(key,"net"))
            f=row["forward"]
            lo,hi=f["limits"]
            delta=F(f["matched"])-F(f["within"])
            check(lo<=f["matched"]<=hi and delta==F(f["within_residual"]),"within")
            if lo==hi:
                check(delta==0,"invariant")
                constant+=1
            else:
                below+=delta<0
                above+=delta>0
            total+=1
    check((total,constant,below,above)==(32,12,19,1),"rematching counts")
    z=x["score"]["rktrain3.fixed"]
    m=z["matrix"]
    check([sum(t) for t in m]==[11,102,3,33] and
          [sum(t) for t in zip(*m)]==[16,5,89,39],"common histograms")
    check(z["signed_change"]==89-5-(3-102)==183 and z["net"]==55,"contributions")
    check(z["net_limits"]==dict(pooled=[-13,166],group=[7,100],endpoints=[21,83],common=[53,61]),"disclosures")
    check(z["reverse"]["limits"]==[0,0] and z["forward"]["fixed_matches"]==50,"invariant blocks")
    check(F(z["direct_share"])==F(110,183) and list(map(F,z["direct_share_range"]))==
          [F(106,183),F(122,183)],"direct share")
    add("Matched gains","3B fixed total, run I, parsed amounts. Direct switches on common gains.",
        "Both common-gain histograms fix the change at +183 units. Keeping them per pair forces 53 to 61 net switches, or 106 to 122 units (57.9 to 66.7%). Observed switches contribute 110 units (60.1%).",
        "tab:links tab:rematching","rematching.json and width-links.json, score.rktrain3.fixed. Histograms on the common set require linking the gain indicators.")
    check(F(z["full_rematching"]["forward"]["within"])==F(385,8) and F(z["forward"]["within"])==F(859,15),"means")
    check([F(z[k]["rate_gap"]) for k in ("forward","also_C","any_M")]==
          [F(55,102)-F(34,47),F(34,102)-F(5,47),F(89,102)-F(39,47)],"gap")
    check(F(z["any_M"]["within_residual"])==F(-1,2),"within residual")
    add("Rematching","Same panel. Uniform permutations within pairs and high success rates by low outcome.",
        "55 forward against 48.125 when rematching all requests or 57.27 on common gains. The high M gap between low C-only and the rest goes from -18.4 points for M alone to +4.3 including joint success. On 32 overlapping rows, 12 counts are fixed and 19 of 20 variable counts fall below the within-pair common-gain mean.",
        "tab:rematching","rematching.json, score.rktrain3.fixed and both grade grids. See REMATCHING.md. These references are combinatorial means.")
    doc=read("retrieved-controls")
    check((doc["draws"],doc["order"],doc["seed"])==(100000,95000,261396),"retrospective family")
    for panel,name,n,center,interval in [
            ("long","MP",1918,[-3.63,-6.67,3.04],[[-6.34,-.92],[-8.44,-4.91]]),
            ("external","External",475,[2.08,-3.22,5.30],[[-2.26,6.42],[-5.33,-1.11]])]:
        p=doc["panels"][panel]
        row=p["metrics"]["ANLS"]
        keys=("overall","on_gain")
        check(row["inputs"]==n and [round(100*row[k],2) for k in keys+("outside",)]==center,"contrast")
        check(len(p["subsets"])==(1 if panel=="long" else 8) and len(p["metrics"])==4,"filters")
        for r in list(p["metrics"].values())+list(p["subsets"].values()):
            check(abs(r["M"]-r["C"]-r["overall"])<1e-12 and
                  abs(r["only_M"]-r["only_C"]-r["on_gain"])<1e-12 and
                  abs(r["overall"]-r["outside"]-r["on_gain"])<1e-12,"contrast identity")
            check(all(r[k]*row[k]>0 for k in keys),"point sign")
        for family in ("primary","wider"):
            a=doc[family]["interval"][panel]
            check(not a["opposite"] and [a[k]["sign"] for k in keys]==
                  ([-1,-1] if panel=="long" else [0,-1]),"signs")
            for i,k in enumerate(keys):
                check(abs(a[k]["value"]-row[k])<1e-12,"center")
                if family=="primary":
                    check([round(100*a[k][v],2) for v in ("low","high")]==interval[i],"limits")
        for rule in ("first_or_cap","tie_or_cap"):
            for k in keys:
                a,b=p["limits"][rule][k]
                can_cross=panel=="external" or (rule=="tie_or_cap" and k=="overall")
                check(a<=row[k]<=b and (a<0<b)==can_cross,"grade limits")
        add("After retrieval",name+". Retrospective M minus C over all inputs and on gain thresholds.",
            f"{n:,} inputs. Overall {center[0]:+.2f} points {interval[0]}, on gains {center[1]:+.2f} {interval[1]}, elsewhere {center[2]:+.2f}. "+
            ("Both signs survive the first-step rule. The overall sign can change under the wider flag rule." if panel=="long" else
             "All eight filters preserve the point signs. Either sign can change under the first-step rule."),
            "tab:retrieved-scores tab:retrieved-limits","retrieved-controls.json, panels."+panel+" and primary.interval. Separate family of four. C needs 144 additional features.")


def reader_evidence(add):
    """Recover the 16 long-document estimates and check the finite witnesses on CPU."""
    from fractions import Fraction as F
    from hashlib import sha256
    import runpy
    quick=runpy.run_path(str(ROOT/"reproduction"/"extra_example.py"))
    plan=read("fetch-layout")
    grid=[0,1,2,4,8,12,14,15,16]
    check(plan["grid"]==grid,"weight grid")
    for name,(extra,copy,other,shares) in dict(U=(0,0,192,grid),V=(144,0,48,[8,14]),
                                              X=(0,144,48,grid),Hard=(192,0,0,[16])).items():
        r=plan["rows"][name]
        check([r["sources"].get(t,0) for t in ("stored","new","copied","other")]==
              [192,extra,copy,other],"sources in "+name)
        check(r["extra"]==4*extra and r["unique"]==384-copy and r["weights"]==shares,"cost in "+name)
    add("Feature sources","The same 384 sites in V and X can use different vectors.",
        "V needs 144 additional vectors (576 KiB). X copies 144 vectors and uses 240 distinct sources.",
        "fig:fetch-layout sec:fetch-arms",
        "fetch-layout.json, rows. The construction is in rerun/fetch/fetch_design.py. Costs exclude metadata.")
    verifier=runpy.run_path(str(ROOT/"reproduction"/"analysis"/"verify_credit.py"))
    scan=quick["read"]("transfer/physical.json.gz")
    outcomes=quick["read"]("transfer/fetch-answers.json.gz")
    summary=read("fetch-answers")
    batches=read("batch-answers")
    sensitivity=read("missed-credit")
    for file,digest in sensitivity["sha256"].items():
        check(sha256((DATA/"transfer"/file).read_bytes()).hexdigest()==digest,"input "+file)
    check(verifier["audit"](scan,outcomes,sensitivity,summary)==24,"coverage witnesses")
    order=("O-B","O-M","O-X14","O-Hard16","O-Z","2L-G")
    endpoints={"long":[1,1,1,0,-1,0],"external":[0,0,1,0,-1,0]}
    for panel in ("long","external"):
        mp=panel=="long"
        name="MP-DocVQA" if mp else "MMLongBench-Doc"
        p=summary["panels"][panel]
        scores=p["scores"]["ANLS"]
        fixed=summary["primary"]["interval"]
        v=quick["documents"](scan,outcomes,panel)
        target=[scores["primary"][k] for k in order]+[scores["G"],scores["L"]]
        check(max(abs(float(y)-z) for y,z in zip(v,target,strict=True))<4e-13,"document means")
        check(v[5]==2*v[7]-v[6] and 0<=v[7]<=v[6],"uncovered credit")
        for mode in ("primary","wider"):
            info=summary[mode]
            check(info["supported"][panel] is mp and len(info["interval"])==12,"three rules")
            for k,term,sgn in zip(order,v[:6],endpoints[panel],strict=True):
                item=info["interval"][panel+"."+k]
                check(abs(item["value"]-float(term))<1e-12,"paired estimate")
                direction=int(item["low"]>1e-12)-int(item["high"]< -1e-12)
                check(direction==item["sign"]==sgn,"direction "+k)
        def pts(x,d=2):
            return f"{100*float(x):.{d}f}"
        def details(key):
            item=fixed[panel+"."+key]
            return pts(item["value"],3 if key=="2L-G" and mp else 2)+" ["+pts(item["low"])+", "+pts(item["high"])+"]"
        counts=p["counts"]
        n=1918 if mp else 475
        check(counts["inputs"]==n and counts["calls"]==21*n,"reader counts")
        bill=p["cost"]
        scan_share=bill["before"]/bill["total_visual"]
        check(round(100*scan_share)==(83 if mp else 96),"scan accounting")
        check(bill["extra_per_request"]["O"]==144*2048*2==576*1024,"payload")
        check(bill["reader"]==384 and bill["extra_per_request"]["X14"]==0,"slots")
        add("Page scan",name+". Inputs, reads and logical payload for O.",
            f"{n:,} inputs, {counts['calls']:,} readings. The scan accounts for {pts(scan_share)}% of weighted total visual positions. O adds 576 KiB before sharing.",
            "fig:fetch-layout tab:reader-actions","fetch-answers.json, panels."+panel+".counts and cost. See FETCH.md.")
        add("Fixed controls",name+". O relative to balance, reweighting, copying and the winner alone.",
            "Points and simultaneous limits. "+", ".join(k+" "+details(k) for k in order[:4])+".",
            "tab:reader-main tab:reader-effects","fetch-answers.json, primary.interval and wider.interval. Recompute points with extra_example.py.")
        check(abs(scores["reverse"]-scores["L"]-scores["Z"]+scores["O"])<1e-12,"surplus")
        add("Hindsight comparison",name+". Best per-input reuse using references.",
            "O minus Z "+details("O-Z")+". Surplus "+pts(scores["reverse"])+". Uncovered "+pts(v[7])+
            " of "+pts(v[6])+" points ("+pts(v[7]/v[6])+"%). Majority contrast "+details("2L-G")+".",
            "tab:reader-main tab:reader-coverage","fetch-answers.json, panels."+panel+".scores.ANLS and primary.interval. Ratios use unrounded means.")
        any_tie=sensitivity["panels"][panel]["ANLS"]["tie_or_cap"]
        check((any_tie["forced"],any_tie["full"])==((72,27) if mp else (5,2)) and
              any_tie["joint"] is mp,"fixed-panel deficits")
        add("Free regrading",name+". All ties and caps free on fixed records.",
            f"{any_tie['forced']} strict deficits, {any_tie['full']} in full. Minimum mean lead "+
            pts(F(any_tie["lead_min"]))+" points. Covered gain from "+
            " to ".join(pts(F(t)) for t in any_tie["covered"])+" points.",
            "tab:missed-credit sec:missed-credit","missed-credit.json, panels."+panel+".ANLS.tie_or_cap. MISSED_CREDIT.md explains the exact bounds.")
        b=batches[panel]
        check(b["extra_KiB"]["plurality"]==576*b["counts"]["displays"],"one per display")
        check(b["extra_KiB"]["O"]==576*b["counts"]["winner_slots"],"one per winner")
        add("Shared fetch",name+". X14, one plurality winner and all winners, in order.",
            ", ".join(pts(b["means"][k]) for k in ("X14","plurality","O"))+" study ANLS points.",
            "tab:reader-shared","batch-answers.json, "+panel+".means and extra_KiB. See BATCH_WINNERS.md.")


def feature_evidence(labels,add):
    """Check the extra-feature estimates using only Python and the paired grades."""
    import runpy
    quick=runpy.run_path(str(ROOT/"reproduction"/"extra_example.py"))
    new=read("history-primary")
    components=read("item-components")
    check(len(components["rows"])==12 and components["components"]==91,"component size")
    names=("predicted_copy","other_copy","joint_attenuation","physical_core","prefix")
    for size in ("3","7"):
        obj=quick["read"]("receipts/acctrain"+size+".json.gz")
        check(obj["name"]=="acctrain"+size,"history name")
        for grade in ("score","literal"):
            label={"score":"parsed","literal":"literal"}[grade]
            counts,points=quick["receipts"](obj,grade)
            estimates=new["families"][grade]["estimates"]
            terms=[estimates[size+"."+k] for k in names]
            for x,entry in zip(points,terms,strict=True):
                check(x*2976==entry["numerator"] and abs(entry["point"]-float(100*x))<1e-11,
                      "corrected gain estimate")
            desc=", ".join(f"{float(100*x):+.2f}" for x in points)
            signs=", ".join(t["sign"] for t in terms)
            row,=[r for r in components["rows"]
                  if (r["model"],r["grade"],r["run"])==(size,grade,"III")]
            full=row["full"]
            check((full["pairs"],full["gains"],full["common"])==(186,counts[1],counts[2]),"common gains")
            add("New features",size+"B "+label+". Gains at 96, 384 and both. Then five effects in table order.",
                "/".join(map(str,counts))+". Points "+desc+". Directions "+signs+".",
                "tab:history-effects tab:history-repeats",
                "history-primary.json, families."+grade+".estimates. Recompute points from receipts/acctrain"+size+
                ".json.gz with extra_example.py. HISTORIES.md gives the two ten-term families.")
            if "tab:item-groups" in labels:
                signed=[]
                for key,n in (("full",186),("outside",108),("isolated",67)):
                    q=row[key]
                    check(q["pairs"]==n and q["reverse"]+q["forward"]<=q["common"]<=q["gains"]<=8*n,
                          "component counts")
                    signed.append("/".join(str(q[t]) for t in ("A","D","forward","reverse")))
                add("Item overlap",size+"B "+label+" run III. Net, D, forward and reverse switches on 186, 108 and 67 pairs.",
                    ", ".join(signed)+".","tab:item-groups",
                    "item-components.json, rows, full/outside/isolated. ITEMS.md gives the reconstruction.")
        if "tab:equal-stages" in labels:
            source_records(quick,obj,size,add)
        if "tab:history-discrepancy" in labels:
            changed=compare_origins(obj)
            printed=read("history-tables")["history-discrepancy"]["rows"]
            rows=[r[2:] for r in printed if isinstance(r,list)]
            offset=0 if size=="3" else 4
            check(len(rows)==8 and rows[offset:offset+4]==changed,"changed answer table")
            def count(row):
                return str(row[1])+"/"+str(sum(row[3:5]))
            add("Prefix comparisons",size+"B changed strings and changed amount grades per 5,952 comparisons. "
                "Mask vs. gather on U and V, then U vs. V with masking and gathering.",
                ", ".join(count(row) for row in changed)+".",
                "tab:history-discrepancy sec:history",
                "Read within-input equality classes on receipts/acctrain"+size+
                ".json.gz. Compare both widths and weights, holding the prediction fixed.")


def source_records(quick,obj,size,add):
    """Read joint grades before comparison with any display-level aggregate."""
    equal=read("equal-sources")["rows"]
    mirrored=read("copy-orientation")["rows"]
    plot=read("orientations")
    copies=read("feature-copies")["rows"]
    strings=read("history-strings")[size]["predicted"]
    kept=list(range(1,9))
    repeated=[1]*4+[5]*4
    check(plot["example"]==dict(B=[kept,kept],S=[kept,repeated],R=[repeated,kept]),"16-site example")
    for grade in ("score","literal"):
        measured={}
        for k in (96,384):
            for w in range(2):
                a,b=quick["sources"](obj,grade,k,w)
                measured[k,w]=(a,b)
                filtered=[r for r in equal if (r["model"],r["width"],r["weight"],r["grade"],r["reversed"])
                          ==(size,k,w,grade,False)]
                check(len(filtered)==1,"equal sources")
                q=filtered[0]["scopes"]["full"]
                check(all(a[f]==q["levels"][f] for f in "UADF"),"grade totals")
                check(all(a[f]==q["unique"][f] for f in ("lo","hi","net")),"four-way excess")
                check(b=={f:v["n"] for f,v in q["UADF"].items()},"all 16 linked outcomes")
                ad,du=q["changes"]["AD"],q["changes"]["DU"]
                check((a["visible_only"],a["masked_only"],a["clear_changes"],a["text_changes"])==
                      (ad["left"],ad["right"],ad["clear_left"]+ad["clear_right"],ad["text"]),
                      "observed changes on identical prefix")
                check((a["masked_vs_U_only"],a["U_vs_masked_only"])==(du["left"],du["right"]),"D vs U")
                cf,=[r["full"]["levels"][str(k)]["effect"] for r in copies
                     if (r["model"],r["grade"],r["layout"],r["weight"],r["reversed"])==(size,grade,"V",w,False)]
                check((a["intact_only"],a["copies_only"])==(cf["intact_only"],cf["copies_only"]),"copy comparison")
                history=strings[grade]["current"][str(k)]["current"]["all"]
                check(a["M_C_text"]==history["different"],"M C text")
                if w==0:
                    m,=[r["total"] for r in mirrored
                        if (r["model"],r["grade"],r["width"],r["scope"])==(size,grade,k,"full")]
                    check((a["reversed"],a["U"],a["A"])==(m["opposite"],m["baseline"],m["selected"]),
                          "mirror levels")
                    if grade=="score":
                        row,=[q for q in plot["amounts"] if (q["reader"],q["k"])==(size,k)]
                        check((a["reversed"],a["U"],a["A"])==(row["R"],row["B"],row["S"]),"mirror plot")
        a,b=measured[384,0]
        title=size+"B "+("parsed" if grade=="score" else "literal")
        add("Repeated sources",title+". Equal weights at 384. Correct U, A, D and F. Then A-only versus D-only and D-only versus U-only.",
            "/".join(str(a[key]) for key in "UADF")+". " +
            str(a["visible_only"])+"/"+str(a["masked_only"])+", "+
            str(a["masked_vs_U_only"])+"/"+str(a["U_vs_masked_only"])+".",
            "tab:equal-stages sec:equal-sources","equal-sources.json, rows. Recompute all 16 cells with extra_example.sources.")
        add("Unique corrections",title+". Only A succeeds versus only A fails. Signed difference with either grade allowed on flagged calls.",
            str(b["0100"])+"/"+str(b["1011"])+". "+str(a["net"])+" ["+str(a["lo"])+","+str(a["hi"])+"].",
            "tab:equal-stages","equal-sources.json, scopes.full.UADF and unique. EQUAL_SOURCES.md defines the bit order.")
        def levels(k):
            x=measured[k,0][0]
            return "/".join(str(x[t]) for t in ("reversed","U","A"))
        add("Source allocation",title+". Correct on R, B and S at 96 and 384 positions.",
            levels(96)+", "+levels(384)+".","fig:orientations tab:feature-mirror",
            "copy-orientation.json, full. The figure shows parsed amounts. The table includes both grades.")
        def effect(k,w):
            x=measured[k,w][0]
            return str(x["intact_only"]-x["copies_only"])
        add("Extra vectors",title+". Net intact over copied on C and O at 96, then 384.",
            ", ".join(effect(k,0)+"/"+effect(k,1) for k in (96,384))+".","tab:feature-width",
            "feature-copies.json, layout V. These totals include every request.")
        if grade=="score":
            add("Response text",size+"B run III. Different strings for M and C at 96 and 384.",
                str(measured[96,0][0]["M_C_text"])+"/"+str(a["M_C_text"])+".","tab:feature-strings",
                "history-strings.json, predicted.score.current. Compare anonymous text within request.")


def compare_origins(data):
    # The anonymous codes have meaning only within the same physical request.
    pairs=(("hideU","UU"),("hideV","VV"),("hideU","hideV"),("UU","VV"))
    columns={t:i for i,t in enumerate(data["columns"])}
    names=("tokens","text","amount","score","literal")
    fields=[data["fields"].index(k) for k in names]
    out=[]
    for a,b in pairs:
        v=[0]*11
        total=0
        for row in data["examples"]:
            grades=[row["values"][i] for i in fields]
            s=row["slot"]
            for width in (96,384):
                for w in (0,1):
                    i,j=[columns[f"{width}.{s}.{p}{w}"] for p in (a,b)]
                    total+=1
                    for h in range(3):
                        v[h]+=int(grades[h][i]!=grades[h][j])
                    if grades[1][i]==grades[1][j]:
                        check(all(z[i]==z[j] for z in grades[2:]),"grade for equal string")
                        continue
                    for first,z in zip((3,7),grades[3:],strict=True):
                        cell={(1,0):0,(0,1):1,(1,1):2,(0,0):3}[z[i],z[j]]
                        v[first+cell]+=1
        check(total==5952 and v[0]>=v[1]>=v[2],"same-exposure readings")
        check(sum(v[3:7])==sum(v[7:])==v[1],"partition of changed strings")
        out.append(v)
    return out


def release(records,add):
    stats=read("improvement-count")
    for grade,expected in (("score",[4,12,12,15,16]),("exact",[2,12,12,12,14])):
        cols=[]
        for k in "UFKPL":
            t=stats[grade]["tables"]
            signs=Counter(r["releases"][k]["direction_S"] for r in t.values())
            cols.append(signs["+"])
            check(len(t)==16 and signs==Counter(stats[grade]["summary"][k]["S"]),"signs")
            if k in "FKPL":check(all(r["releases"][k]["E"][0]>0 for r in t.values()),"E")
        check(cols==expected,grade)
    ex=stats["score"]["tables"]["rktrain7.fixed"]
    limits=[[round(1488*v) for v in ex["releases"][r]["S"]] for r in "UFKPL"]
    check(limits==[[-24,114],[7,81],[21,75],[21,75],[49,49]] and
          round(1488*ex["delta"])==294,"7B common-gain example")
    add("Reporting recommendation","Additional receipts at fixed total, 7B, 96 to 384 sites",
        "The net change is +294 units. S in units spans [−24,114] unlinked, [7,81] with the bit and [21,75] with the count. The linked value is +49.",
        "tab:release-sign tab:release-sharp","improvement-count.json, score.tables.rktrain7.fixed, delta and releases. Multiply by 1,488. U,F,K and L give the four entries.")
    for k,row in stats["score"]["tables"].items():
        b=row["binary"]
        check(b==(not k.startswith("kdeval")),"score")
        check((row["releases"]["F"]["S"][0]>0)==b,k)
        if b:check(row["releases"]["K"]==row["releases"]["P"],k)
    add("Reporting recommendation","What one extra bit can resolve given per-group grade tables",
        "The bit forces positive S on 12/12 binary and 0/4 fractional default comparisons. The B,O links resolve 15/16 overall.",
        "tab:release-sign tab:release-sharp","improvement-count.json, score.tables, releases F and P. Check K=P for all binary settings. This is a per-group flag in addition to the separate records, with the same measured grades.")
    add("Reporting recommendation","Literal alternative and limits of the per-group tables",
        "Separate records force positive S in 2/16 cases. Any, Count and B and O each give 12/16. Observed S is positive in 14/16.",
        "tab:release-sign tab:release-sharp","improvement-count.json, exact.tables and exact.summary. Signs refer to feasible tables, without sampling coverage.")


def render(rows):
    intro=["# Evidence for the paper’s main claims","",
           "Page numbers refer to the single PDF including its supplement. Display totals and signed units refer to measured answers unless a row specifies compatible records. The two extra reads use the same questions and the prediction used for the joint read.","",
           "Paths ending in JSON are relative to `figures/inputs/`. The data and protocol paths are relative to `reproduction/`. Read the complete dotted term after a dictionary name as one key where a name includes periods. Arithmetic checks run with `python checks/claims.py` from the archive root.","",
           "| Text | Claim | Value or direction | PDF location | Data and calculation |","|---|---|---|---|---|"]
    for row in rows:
        check(all("|" not in s and "\n" not in s for s in row),"markdown")
        intro.append("| "+" | ".join(row)+" |")
    return "\n".join(intro)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aux",type=Path,help="compare exhibit numbers and pages against a rebuilt paper")
    args=parser.parse_args()
    saved=CHECK/"paper-locations.json"
    try:
        labels=json.loads(saved.read_bytes())
        if args.aux:check(labels==auxiliary(args.aux),"PDF labels differ")
        rows=evidence(labels)
        check(render(rows)==(CHECK/"main-claims.md").read_text(),"claim table differs")
        print("Matched",len(rows),"claim rows and",len(labels),"PDF labels")
    except (OSError,KeyError,ValueError,TypeError) as err:parser.error(str(err))


if __name__=="__main__":main()
