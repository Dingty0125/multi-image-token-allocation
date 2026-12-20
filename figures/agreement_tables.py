"""Common masks on gains where the two isolated indicators agree or differ."""
from main_tables import emit,LOCATORS
from series import load,write
from factor_tables import number,signed

PHOTOS={"familiar":"Familiar","single":"Single","two":"Two cues","U":"U","N":"N","A":"A","X":"X"}
PAGES={"7B_anls":"7B ANLS","7B_exact":"7B exact","Smol_anls":"Smol ANLS","Smol_exact":"Smol exact"}
EVIDENCE="agreement/photos/*/counts"


def limits(span):
    a,b=span
    assert a<=b
    return "$["+str(a)+","+str(b)+"]$"


def scores(photos,pages):
    rows=[]
    for names,source,kind in ((PHOTOS,photos,"counts"),(PAGES,pages,"points")):
        if rows:rows.append(r"\midrule")
        for key,label in names.items():
            if key=="U":rows.append(r"\addlinespace[2pt]")
            d=source[key]
            row=[label,d["requests"]]
            for part in ("all","agree","differ"):
                x=d[kind][part]
                assert abs(x["Q"]-x["P"]-x["shift"])<1.e-10
                if kind=="counts":row.extend([x["mass"],*[signed(x[j]) for j in ("P","Q","shift")]])
                else:row.extend(number(x[j],3) for j in ("mass","P","Q","shift"))
            rows.append(row)
    emit("agreement-levels","lr"+"r"*12,
         [r"& & \multicolumn{4}{c}{All gains} & \multicolumn{4}{c}{Agree $E$} & \multicolumn{4}{c}{Differ $L$} \\",
          r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}",
          r"Panel & $n$ & $G$ & PP & QQ & $D$ & Mass & PP & QQ & $D_E$ & Mass & PP & QQ & $D_L$ \\"],
         rows,[EVIDENCE,"agreement/pages/*/points"],4.2,"footnotesize",1.11)


def margins(photos):
    rows=[]
    bands=[]
    for key,label in PHOTOS.items():
        t=photos[key]["counts"]
        v=t["cells"]
        c=t["intersections"]
        totals=["$"+str(t[k])+"$" for k in ("K","S","V","W")]
        x=t["differ"]["P"]+v["10"]["mass"]
        y=v["01"]["mass"]-t["differ"]["Q"]
        assert t["differ"]["mass"]-x-y==t["differ"]["shift"]
        rows.append([label,t["all"]["mass"],*totals,v["11"]["mass"],
                     *(c[j] for j in ("kv","sv","kw","sw","vw")),x,y])
        term=[label,signed(t["all"]["shift"]),t["differ"]["mass"]]
        for field,stat in (("shift_agree",t["agree"]["shift"]),("Q_differ",t["differ"]["Q"])):
            for source in ("marginal_bounds","bounds","pair_bounds"):
                a,b=t[source][field]
                assert a<=stat<=b
                term.append(limits([a,b]))
            term.append(signed(stat))
        bands.append(term)
    emit("agreement-margins","l"+"r"*13,
         [r"& & \multicolumn{4}{c}{Totals} & \multicolumn{6}{c}{Pair intersections} & \multicolumn{2}{c}{On $L$} \\",
          r"\cmidrule(lr){3-6}\cmidrule(lr){7-12}\cmidrule(lr){13-14}",
          r"Panel & $G$ & $K$ & $S$ & $V$ & $W$ & $KS$ & $KV$ & $SV$ & $KW$ & $SW$ & $VW$ & $V_L$ & $W_L$ \\"],
         rows,[EVIDENCE],9.9,"small",1.06)
    emit("agreement-bounds","lrr"+"r"*8,
         [r"& & & \multicolumn{4}{c}{Shift on agreement, $D_E$} & \multicolumn{4}{c}{QQ on disagreement, $Q_L$} \\",
          r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
          r"Panel & $D$ & $r$ & Totals & With $r$ & Six pairs & Seen & Totals & With $r$ & Six pairs & Seen \\"],
         bands,[EVIDENCE],8.15,"small",1.06)


def flags(photos):
    rows=[]
    for key,label in PHOTOS.items():
        z=photos[key]
        f=z["flags"]["primary"]
        t=f["bounds"]
        assert f==z["flags"]["exchange"] and z["same_marks"] and z["same_endpoints"]
        assert z["robust"]==(min(t["total"][0],t["excess"][0])>0)
        rows.append([label,*(f[k] for k in ("free","affected","eligible","enter")),
                     *(limits(t[k]) for k in ("agree","differ","total","excess","P_differ","Q_differ"))])
    emit("agreement-flags","l"+"r"*10,
         [r"& & \multicolumn{3}{c}{Requests} & \multicolumn{6}{c}{Separate extrema over all requests} \\",
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-11}",
          r"Panel & Free & Any & Gain & Can enter & $D_E$ & $D_L$ & $D$ & $D_E-D_L$ & $P_L$ & $Q_L$ \\"],
         rows,["agreement/photos/*/flags"],7.0,"small",1.06)


if __name__=="__main__":
    data=load("agreement")
    photos=data["photos"]
    assert set(photos)==set(PHOTOS) and set(data["pages"])==set(PAGES)
    scores(photos,data["pages"])
    margins(photos)
    flags(photos)
    assert len(LOCATORS)==4
    write("agreement-tables",LOCATORS)
