"""A checkable release of the leading witness and two distinct kinds of bounds."""
from itertools import product
from main_tables import emit,LOCATORS
from series import load,write,FIELDS,READERS,SCHEDULES,SETS
from width_tables import FLAGS,MODES,TAGS,SHORT

def span(v):
    i,j=v
    assert type(i) is type(j) is int and i<=j
    return f"$[{i},{j}]$"


def cert():
    x=load("certificate")
    blocks=[z["codes"] for z in x["rows"]]
    assert list(map(len,blocks))==[186]*3
    rows=[]
    heads=[]
    for i in range(62):
        line=[]
        if i and i%5==0:rows.append(r"\addlinespace[1.5pt]")
        for j in range(3):
            n=62*j+i
            if i==0:heads.extend(["ID","Min.","Obs.","Max."])
            if n<186:
                line+=[n,*[r"\texttt{"+b[n]+"}" for b in blocks]]
            else:
                line+=[""]*4
        rows.append(line)
    def check(vals):
        packets=[[int(k,16) for k in line] for line in vals]
        pooled=sum(packets,[])
        events=[sum((k&mask)==mask for k in pooled) for mask in (12,10,6,9,5,3)]
        assert events==[811,812,843,704,777,688]
        right=[]
        for pair in packets:
            x=sum(k//4==3 for k in pair)
            w=sum(k//4==2 for k in pair)
            z=sum(k//4==0 for k in pair)
            m=sum(bool(k&2) for k in pair)
            c=sum(bool(k&1) for k in pair)
            right.append([min(m,x),min(c,8-z),min(m,w),max(0,c-8+w)])
        assert list(map(sum,zip(*right)))==[790,812,66,0]
        return pooled.count(6)-pooled.count(5)
    assert list(map(check,blocks))==[-55,-20,24]
    emit("witness",r"@{\hskip 15pt}".join(["rrrr"]*3),
         [" & ".join(heads)+r" \\"],rows,["certificate/rows"],4.0,"footnotesize",.903)


def margins():
    v=load("success-margins")
    assert len(v)==24
    rows=[]
    ambiguous=[]
    for r,f in product(READERS,FIELDS):
        if rows:rows.append(r"\addlinespace[2pt]")
        for j,ex in enumerate(("original","repeat_any")):
            for i,(t,disp) in enumerate(TAGS.items()):
                key=".".join((r,f,ex,t))
                a=v[key]
                b=a["observed"]
                hist=a["input"]
                assert [hist[k] for k in (4,5,6,7)]==[b[k] for k in ("neither","only_C","only_M","both")]
                assert b["net"]==hist[6]-hist[5] and sum(hist)==1488
                assert a["combined"]["gap"]==[0,0]
                c=a["combined"]["witness"]
                assert c==a["combined"]["outer"]
                if c[0]<0<c[1]:ambiguous.append(key)
                p,g=[a["ranges"][n]["net"] for n in ("paired","groups")]
                assert p[0]<=c[0]<=g[0]<=b["net"]<=g[1]<=c[1]<=p[1]
                rows.append([r+"B" if not j+i else "", FLAGS[f] if not j+i else "",
                             ("Sweep","Repeat")[j] if not i else "",disp,
                             sum(hist[4:8]),hist[4],hist[5],hist[6],hist[7],"$"+str(b["net"])+"$",
                             span(p),span(c),span(g)])
    assert set(ambiguous)=={"7."+f+"."+ex+".n4" for f,ex in product(FIELDS,("original","repeat_any"))}
    emit("margins","lclcrrrrrrrrr",[
        r"Size & Grade & Layout & Run & Gains & 00 & 01 & 10 & 11 & $D$ & Pooled & Combined & Per pair \\"],
        rows,["success-margins"],7.1,"footnotesize",1.01)


def links():
    data=load("width-links")
    rows=[]
    for panel,r in product((SETS[0],SETS[1],SETS[3]),READERS):
        if rows:rows.append(r"\addlinespace[1pt]")
        for j,(f,mode) in enumerate(product(FIELDS,SCHEDULES)):
            x=data[f][panel+r+"."+mode]
            a,b=[x[n]["totals"] for n in ("forward","reverse")]
            z=x["signed"]
            assert a["k"]==b["k"] and z["observed"]==a["observed"]-b["observed"]
            p,g,e,m=[z["ranges"][n] for n in ("pooled","group","endpoints","common")]
            assert p[0]<=g[0]<=e[0]<=m[0]<=z["observed"]<=m[1]<=e[1]<=g[1]<=p[1]
            rows.append([SHORT[panel] if not j else "",r+"B" if not j else "",
                         FLAGS[f] if j%2==0 else "", MODES[mode],a["k"],a["observed"],b["observed"],
                         "$"+str(z["observed"])+"$",*[span(t) for t in (p,g,e,m)]])
    emit("links","llccrrrrrrrr",[
        r"Panel & Size & Grade & Total & Both & Fwd. & Rev. & Net & Pooled & Per pair & Linked B,O & Common \\"],
        rows,["width-links/{score,exact}/*/{forward,reverse,signed}"],6.75,"footnotesize",1.02)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    cert()
    margins()
    links()
    write("information-tables",LOCATORS)
    print(list(LOCATORS))
