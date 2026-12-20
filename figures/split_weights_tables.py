"""Independently varying the two key multipliers at fixed sites."""
from aligned_policy_tables import SETS
from main_tables import emit, LOCATORS
from matched_s_tables import GROUPS, MID, signed, span
from paired_bootstrap_tables import percentage
from series import load, write

# Retained count, prefix sum and each of two independent suffix sums.
ACTIONS=(("000",144,144,144,144),("Keep",144,144,288,0),("Hard",288,288,288,0),
         ("111",252,252,252,36),("101",252,144,252,36),("Mask",252,144,252,0),
         ("Boost",252,144,288,36),("X",252,144,288,0))
TERMS=(("Mask-101","Mask minus 101"),("X-Boost","X minus Boost"),
       ("Boost-101","Boost minus 101"),("X-Mask","X minus Mask"),
       ("interaction","Interaction"))


def counts(packet):
    rows=[]
    for left,right in (("single","two"),("U","familiar"),("evaluation","pool")):
        if rows:rows.append(MID)
        for arm,k,u,s,t in ACTIONS:
            line=[GROUPS[left],arm,k,u,s,t]
            for name in (left,right):
                if name==right:line.append(GROUPS[right])
                p=packet["panels"][name]
                a=p["hits"][arm]
                assert a["all"]==p["n"]["correct"]+a["gain"]+a["both_wrong"]-a["lost"]
                assert a["gain"]+a["forfeited"]==p["n"]["gain"]
                line.extend([format(a["all"],","),a["gain"],a["both_wrong"],a["lost"],p["flags"][arm]])
            rows.append(line)
    emit("split-weights-counts","ll"+"r"*9+"l"+"r"*5,[
        r"Panel & Rule & $k$ & $u$ & $s_1$ & $s_2$ & Hits & Kept & Else & Lost & Flags "
        r"& Panel & Hits & Kept & Else & Lost & Flags \\"],
        rows,["split-weights/panels/*/hits","split-weights/panels/*/flags"],3.0,"small",1.015)


def support(packet):
    rows=[]
    for k in ("single","two","U","familiar","evaluation","pool"):
        p=packet["panels"][k]
        n=p["n"]
        line=[GROUPS[k],p["pairs"],format(n["all"],","),p["preview_errors"],p["marked"],
              format(n["correct"],","),n["gain"],n["both_wrong"]]
        for arm in ("101","Mask","Boost","X"):
            v=p["contrasts"][arm+"-111"]["gain"]
            assert v["win"]==0 and v["high"]<=0 and -v["net"]==p["hits"][arm]["forfeited"]
            line.extend((-v["net"],span(-v["high"],-v["low"])))
        rows.append(line)
    emit("split-weights-sets","l"+"r"*15,[
        r"Panel & Pairs & $n$ & Err. & Marked & Right & Gains & Shared "
        r"& 101 & Range & Mask & Range & Boost & Range & X & Range \\"],
        rows,["split-weights/panels/*/n","split-weights/panels/*/contrasts"],3.1,"small",1.02)


def tests(packet):
    rows=[]
    p=packet["panels"]["evaluation"]
    assert len(packet["family"])==len(TERMS)*len(SETS)==15
    for key,term in TERMS:
        if rows:rows.append(MID)
        for m,metric in SETS.items():
            tag=key+"."+m
            t=packet["family"][tag]
            v=p["contrasts"][key][m]
            n,lo,hi=t["net"]
            assert (n,lo,hi)==(v["net"],v["low"],v["high"])
            assert sum(v["counts"])==p["n"][m]
            assert sum(i*c for i,c in enumerate(v["counts"],-2))==n
            d=t["denominator"]
            assert d==300 and d*t["below"]<(d-1)*t["total"]<=d*t["through"]
            r=t["radius"]
            assert t["sign"]==int(n>r and lo>0)-int(n< -r and hi<0)
            mark={1:"$+$",0:"--",-1:"$-$"}[t["sign"]]
            rows.append([term,metric,*v["counts"],signed(n),r,span(n-r,n+r),span(lo,hi),
                         percentage(t["below"],t["total"]),percentage(t["through"],t["total"]),mark])
    emit("split-weights-family","ll"+"r"*12,[
        r"Contrast & Set & $-2$ & $-1$ & 0 & $+1$ & $+2$ & Net & $r$ & Band "
        r"& Regrade & Below & Through & Sign \\"],
        rows,["split-weights/family","split-weights/panels/evaluation/contrasts"],3.3,"small",1.04)


def key_changes(packet):
    rows=[]
    for key,label in TERMS:
        stats=packet["family"]
        row=[label]
        for m in SETS:
            c=stats[key+"."+m]
            n,lo,hi=c["net"]
            r=c["radius"]
            mark=c["sign"]
            assert mark==int(n>r and lo>0)-int(n< -r and hi<0)
            assert n==packet["panels"]["evaluation"]["contrasts"][key][m]["net"]
            row.append(r"$\mathbf{"+format(n,"+d")+"}$" if mark else signed(n))
            if m=="all":
                row.extend((r,span(lo,hi)))
        rows.append(row)
    emit("split-weights-main","lrrrrr",[
        r"Change & Hits & $r$ & Regrade & Kept & Else \\"],
        rows,["split-weights/family","split-weights/panels/evaluation/contrasts"],3.0,"small",1.02)


def render(packet):
    key_changes(packet)
    counts(packet)
    support(packet)
    tests(packet)
    write("split-weights-tables",LOCATORS)


if __name__=="__main__":
    render(load("split-weights"))
