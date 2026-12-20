"""Cost of consulting the two controls on a frozen response table."""
import sys
from series import HERE,load,write,source,grades
from main_tables import emit,LOCATORS

sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis.control_budget import plan, FIELDS, RULES


def counts(row):
    def value(k,g):
        q=row["stages"][k]["plans"][g]
        n=q["queried"]
        assert q["controls"]==2*n and q["selected"]==2*(n+row["rows"])
        assert q["missed"]==0
        return n
    assert all(value("raw",g)==value("raw","union") for g in FIELDS)
    return [row["rows"],value("raw","union")]+[
        value(k,g) for k in ("form","safe","graded") for g in RULES]


def counterexample(masks):
    x=source("kheval3")
    keep=masks['kheval3.n1']['raw','union']
    sums={}
    for field in FIELDS:
        counts=[]
        for eligible in (1,0):
            part=[(m,c) for (_,(_,m,c,_)),t in zip(grades(x,field,"n1"),keep,strict=True) if t==eligible]
            counts.append([len(part),sum(v[0] for v in part),sum(v[1] for v in part)])
        assert counts==[[409,198,209],[679,454,407]]
        sums[field]=counts
    write('access-example',dict(panel="kheval3",setting="n1",decision="raw",
          partitions=["queried","skipped"],columns=["N","M","C"],counts=sums))


def main():
    r,masks=plan()
    assert r==load("control-selection")
    counterexample(masks)
    assert sum(2*t["stages"]["raw"]["plans"]["union"]["queried"]<t["rows"] for t in r["settings"].values())==30
    checked=load("control-access")["checks"]
    assert len(checked)==20
    largest=max(a["max_error"] for z in checked.values() for a in z.values())
    assert largest<2.23e-16 and not any(a["mismatches"] for z in checked.values() for a in z.values())
    out=[]
    totals=counts(r["all"])
    panels={"kheval":"Photo","kceval":"Test","kdeval":"Page","rktrain":"Train"}
    for panel,text in panels.items():
        for model in ["3","7"]:
            name=panel+model
            x=source(name)
            if out:
                out.append(r"\addlinespace[1.5pt]")
            for j,k in enumerate(x["rates"]):
                tag=name+"."+k
                rec=r["settings"][tag]
                idx=masks[tag]
                assert rec["rows"]==len(x["examples"])
                for field in FIELDS:
                    flags=bytes(o>b for _,(b,m,c,o) in grades(x,field,k))
                    assert flags==idx["graded",field]
                    for a,b in zip(("full","raw","form","safe"),("raw","form","safe","graded")):
                        assert all(p>=q for p,q in zip(idx[a,field],idx[b,field],strict=True))
                out.append([text if not j else "",model+"B" if not j else "",
                            "4" if k=="n4" else k.upper(),*counts(rec)])
    data=[row[3:] for row in out if isinstance(row,list)]
    assert len(data)==56 and list(map(sum,zip(*data)))==totals
    out.extend([r"\midrule",["Total","","",*totals]])
    emit("access","llcrrrrrrrrrrr",[
        r" & & & & & \multicolumn{3}{c}{Form} & \multicolumn{3}{c}{Reject} & \multicolumn{3}{c}{Grades}\\",
        r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}",
        r"Panel & Size & Set & All & Raw & D & L & Either & D & L & Either & D & L & Either \\"],
        out,["control-selection/settings","control-selection/all","control-access/checks"],
        6.4,"footnotesize",.948)
    write("access-tables",LOCATORS)
    print("Verified all masks and totals",totals)


if __name__=="__main__":
    main()
