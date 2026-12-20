"""Agreement, conditional contrasts and sharp exclusions for the cue check."""
from main_tables import emit,LOCATORS
from series import load,write
from itertools import product

PANELS=(("familiar","F"),("single","S"),("two","T"),("U","U"),("pool","All"))
SETS=(("all","Full"),("first","1"),("second","2"),("both","Both"),("removed","Out"))
KIND=("YN","NY","YY","NN","U")
NETS=("PP","QQ","MC","MCk","MR","MRk","RO")
LABELS=("PP","QQ",r"$001{-}100$",r"$001{-}100$, kept",r"$001{-}101$",r"$001{-}101$, kept",r"$101{-}111$")
FILES=["visibility/panels/*/cells","visibility/panels/*/samples"]
OBS=["visibility/panels/*/response_pairs"]
TESTS=["visibility/tests/*","visibility/panels/*/sensitivity"]


def val(x):
    return "$"+(f"{x:+d}" if x else "0")+"$"


def band(a,b):
    return f"$[{a},{b}]$"


def interval(ab):
    if ab is None:return "---"
    def fmt(x):
        if not x:return "0.00"
        if abs(x)<.005:return r"0^{+}" if x>0 else r"0^{-}"
        return f"{x:.2f}"
    return band(*map(fmt,ab))


def matrix(d):
    key=[]
    cells=[]
    for name,k in PANELS:
        t=d["panels"][name]
        total=t["samples"]["all"]["cues"]
        agree=t["samples"]["both"]["cues"]
        h=t["response_pairs"]
        key.append([k,total,*[h[a+b] for a,b in product("YNU",repeat=2)],sum(h[a+a] for a in "YNU"),
                    t["samples"]["first"]["cues"],t["samples"]["second"]["cues"],agree])
        cells.append([k,*["/".join(str(t["cells"][a+b]["cues"]) for b in KIND) for a in KIND]])
    emit("visibility-letters","l"+"r"*14,[
        r"& &\multicolumn{3}{c}{Y in 1} &\multicolumn{3}{c}{N in 1} &\multicolumn{3}{c}{U in 1} & &\multicolumn{3}{c}{Cues aligned} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){13-15}",
        r"Set & Cues & Y & N & U & Y & N & U & Y & N & U & Same & 1 & 2 & Both \\"],
        key,FILES+OBS,4.7,"footnotesize",1.015)
    emit("visibility-matrix","lrrrrr",[
        r"Set & YN & NY & YY & NN & Uncertain \\"],cells,FILES,7.8,"footnotesize",1.02)


def subsets(d):
    out=[]
    for name,k in PANELS:
        if out:out.append(r"\midrule")
        for sn,label in SETS:
            t=d["panels"][name]["samples"][sn]
            r=t["both"]
            out.append([k if sn=="all" else "",label,t["pairs"],t["cues"],r.get("n",0),
                         r.get("miss",0),r.get("gain",0),r.get("wrong_gain",0),
                         *[val(r.get(v,0)) for v in ("pp_all","qq_all","PP","QQ")],
                         *[val(t[w].get(a,0)) for w in ("with","without") for a in ("PP","QQ")]])
    emit("visibility-sets","ll"+"r"*14,[
        r"& & & & & & & & \multicolumn{2}{c}{Overall} & \multicolumn{2}{c}{Gains} & \multicolumn{2}{c}{With} & \multicolumn{2}{c}{Without}\\",
        r"\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}\cmidrule(lr){15-16}",
        r"Set & Rule & Pairs & Cues & $n$ & Err. & $g$ & Bad & PP & QQ & PP & QQ & PP & QQ & PP & QQ \\"],
         out,FILES,3.15,"footnotesize",1.015)



def polarity(d):
    out=[]
    for name,k in PANELS:
        if out:out.append(r"\midrule")
        for sn,label in SETS:
            if sn=="removed":continue
            t=d["panels"][name]["samples"][sn]
            out.append([k if sn=="all" else "",label,t["cues"],
                        *[v for term in ("with","without") for v in piece(t[term])]])
    emit("visibility-break","llr"+"r"*14,[
        r"& & &\multicolumn{7}{c}{With} &\multicolumn{7}{c}{Without} \\",
        r"\cmidrule(lr){4-10}\cmidrule(lr){11-17}",
        "Set & Rule & Cues"+2*r" & Err. & $g$ & Bad & All P & All Q & PP & QQ"+r" \\"],
        out,FILES,2.3,"footnotesize",1.02)

def parts(d):
    out=[]
    for a,b in product(KIND,repeat=2):
        r=d["panels"]["pool"]["cells"][a+b]
        if not r["cues"]:continue
        out.append([a.replace("U","?"),b.replace("U","?"),r["cues"],
                    *[v for term in ("with","without") for v in piece(r[term])]])
    emit("visibility-pieces","llr"+"r"*14,[
        r"& & &\multicolumn{7}{c}{With} &\multicolumn{7}{c}{Without} \\",
        r"\cmidrule(lr){4-10}\cmidrule(lr){11-17}",
        "1 & 2 & Cues"+2*r" & Err. & $g$ & Bad & All P & All Q & PP & QQ"+r" \\"],
        out,FILES,2.6,"footnotesize",1.03)


def piece(t):
    return [t["miss"],t["gain"],t["wrong_gain"],*[val(t[x]) for x in ("pp_all","qq_all","PP","QQ")]]


def inference(d):
    out=[]
    for name,label in PANELS:
        if out:out.append(r"\midrule")
        for j,k in enumerate(NETS if name=="pool" else NETS[:2]):
            t=d["tests"]["terms"][name+"_"+k]
            z=d["panels"][name]["sensitivity"][k]
            assert z["both"]["net"]==t["value"]
            out.append([label if j==0 else "",LABELS[j],(r"\boldmath " if t["direction"] else "")+val(t["value"]),
                interval(t["interval"]),band(*t["flags"]),band(*z["readmit"]),band(*z["free"]),
                *[z[s][a] for s in ("all","both") for a in ("recorded","adverse")]])
    emit("visibility-tests","ll"+"r"*9,[
        r"& &\multicolumn{3}{c}{Both passes aligned} &\multicolumn{2}{c}{Restore any cues} &\multicolumn{2}{c}{Full} &\multicolumn{2}{c}{Both}\\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Set & Net & Count & Limits & Flags & Fixed & Flags & Fix & Var & Fix & Var \\"],
        out,TESTS,3.4,"footnotesize",1.01)
    freq=d["tests"]["joint_counts"]
    out=[[title,*freq[tag]] for tag,title in PANELS]+[[r"F and S",*freq["joint"]]]
    emit("visibility-joint","lrr",[r"Set & Fixed grades & All regradings \\"],out,TESTS,7.2,"footnotesize",1.03)



def probability(b):
    # Percentage points, outward to three decimal places.
    lo,hi=b
    f=lambda v: f"{v//1000}.{v%1000:03d}"
    return band(f(lo//10000),f(-((-hi)//10000)))


def mixture():
    data=load("visibility-mixture")
    rows=[]
    def ratio(value):
        if value=="1":return "$1$"
        return "$"+value+"$"
    for code in ("100","101"):
        if rows:rows.append(r"\midrule")
        for tag,name in PANELS[:-1]:
            for pol,symbol in (("with","With"),("without","Without")):
                d=data["cells"][tag][pol][code]
                price=d["prices"]
                if price is not None:assert price["upper"] is None and not price["flat_tie"]
                g,h,k=d["aligned"]
                rows.append([code if name=="F" and pol=="with" else "",
                             name if pol=="with" else "",symbol,g,val(h),val(k),d["least_g"],
                             val(d["least_h"]),val(d["least_k"]),ratio(d["fraction"]),
                             val(d["least_triple"]),ratio(price["lower"]) if price else "---"])
    emit("visibility-mixture","lll"+"r"*9,[
        r"& & &\multicolumn{3}{c}{Both, fixed} &\multicolumn{5}{c}{Minima with readmission and flags} & \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-11}",
        r"Candidate & Set & Clause & $g$ & $h$ & $k$ & $g$ & $h$ & $k$ & $k/g$ & $h+2k$ & $a_*$ \\"],
        rows,["visibility-mixture/cells/*","visibility-mixture/mixtures/*"],5.5,"footnotesize",1.045)


def simulation():
    from fractions import Fraction as F
    sim=load("visibility-limit")
    cert=load("visibility-certificate")
    assert sim["units"]==cert["units"]==10**9 and sim["total"]==6400000
    table=[]
    keys=[]
    for tag,title in PANELS:
        if table:table.append(r"\midrule")
        for n,t in enumerate(NETS if tag=="pool" else NETS[:2]):
            k=tag+"_"+t
            keys.append(k)
            z=sim["by_term"][k]
            bounds=cert["strict"][k]
            assert z["limit_excludes"]==int(bounds[0]>=950000000)-int(bounds[1]<950000000)
            table.append([len(keys),title if n==0 else "",LABELS[n],
                          f'{float(F(z["var"])):.2f}',z["passes"],z["strict"],z["inclusive"],
                          probability(z["limits"]),probability(z["inc_limits"]),probability(bounds)])
    assert cert["names"]==keys
    emit("visibility-frequency","rll"+"r"*7,[
        r"ID & Set & Net & $V$ & Pass & $<$ & $\leq$ & Strict MC & Inclusive MC & Strict bounds \\"],
        table,["visibility-limit/by_term/*","visibility-certificate/strict/*"],2.4,"footnotesize",1.04)
    edges=cert["edges"]
    rows=[]
    def data(edge):
        u,v=(keys.index(x)+1 for x in edge["pair"])
        q=edge["lower"]*10**12//edge["scale"]
        return [u,v,cert["cuts"][u-1],cert["cuts"][v-1],q]
    for e,f in zip(edges[:7],edges[7:],strict=True):
        rows.append(data(e)+data(f))
    assert sum(row[4]+row[9] for row in rows)>5643780000
    emit("visibility-edges","r"*10,[
        r"$i$ & $j$ & $c_i$ & $c_j$ & Lower & $i$ & $j$ & $c_i$ & $c_j$ & Lower \\"],
        rows,["visibility-certificate/edges/*","visibility-certificate/cuts"],9.0,"footnotesize",1.05)

def main():
    d=load("visibility")
    matrix(d)
    subsets(d)
    parts(d)
    polarity(d)
    inference(d)
    simulation()
    mixture()
    write("visibility-tables",LOCATORS)


if __name__=="__main__":
    main()
