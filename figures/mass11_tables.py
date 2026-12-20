"""The complete sweep, exact decision family and paired sensitivity analyses."""
from main_tables import emit, LOCATORS
from series import load, write
from paired_bootstrap_tables import percentage

PANELS={"familiar":"Familiar","single":"Single","two":"Two cues","U":"U",
        "evaluation":"Eval.","pool":"All"}
MENU=(0,9,18,36,72,144,216,252,270,279,288)
NAMES={**{str(k):"$s="+str(k)+"$" for k in MENU},
       "101":"101","111":"111","maximum":"Any","keep":"Keep","total":"Total","polarity":"Clause"}
G=["mass11/panels/*/frozen","mass11/panels/*/meta"]
F=["mass11/panels/*/recount","mass11/panels/*/unmarked_anchors","mass11/panels/*/unmarked_all"]
S=["mass11/selection"]
BREAK=r"\midrule"


def interval(b):
    return "$["+str(b[1])+","+str(b[2])+"]$"


def sign(t):
    return "$"+format(t,"+d")+"$" if t else "0"


def selected(src):
    return src["panels"]


def fixed(src):
    panels=selected(src)
    by=[];joint=[]
    for name,desc in NAMES.items():
        if name in ("101","maximum","keep"):
            by.append(BREAK)
            joint.append(BREAK)
        a=[desc];b=[desc]
        for i,tag in enumerate(PANELS):
            z=panels[tag]["frozen"]
            hits,kept,miss,outside,add,lost=[z[name+"."+k][0] for k in ("hits","kept","miss","outside","extra","lost")]
            assert hits==z["111.hits"][0]+add-lost and lost==outside+miss
            assert kept+miss==z["gain"][0]
            if i<4:a.extend([hits,kept,miss,outside])
            else:b.extend([hits,kept,miss,outside,lost,add,sign(add-lost)])
        by.append(a)
        joint.append(b)
    headings=["Familiar","Single","Two cues","U"]
    emit("mass-panels","l"+"r"*16,[
          " & "+" & ".join(r"\multicolumn{4}{c}{"+k+"}" for k in headings)+r" \\",
          "".join(r"\cmidrule(lr){"+str(2+4*j)+"-"+str(5+4*j)+"}" for j in range(4)),
          "Reading"+4*" & Hits & Kept & Miss & Other"+r" \\"],by,G,3.79,"small",1.055)
    emit("mass-pool","l"+"r"*14,[
          r" & \multicolumn{7}{c}{Evaluation panels} & \multicolumn{7}{c}{All four panels} \\",
          r"\cmidrule(lr){2-8}\cmidrule(lr){9-15}",
          "Reading"+2*" & Hits & Kept & Miss & Other & Lost & New & Net"+r" \\"],joint,G,5.0,"small",1.055)


def limits(src):
    panels=selected(src)
    by=[];other=[];delete=[]
    for tag,label in PANELS.items():
        z=panels[tag]
        raw=z["frozen"];recount=z["recount"]
        def at(k):return raw[k][0]
        md=z["meta"]
        for level,label2 in (("unmarked_anchors","Anchors"),("unmarked_all","Thirteen")):
            item=z[level]
            v=item["values"]
            delete.append([label,label2,item["pairs"],item["requests"],
                           *[v[s] for s in ("gain","252.kept","101.kept","maximum.kept","remaining")],
                           sign(v["101-maximum.kept"])])
        by.append([label,md["requests"],md["errors"],md["marked_requests"],md["marked"],
                   at("gain"),md["gains_after_error"],interval(recount["gain"]),
                   at("remaining"),interval(raw["remaining"]),interval(recount["remaining"]),
                   sign(at("101-maximum.kept")),interval(raw["101-maximum.kept"]),interval(recount["101-maximum.kept"])])
        other.append([label,*[at(k) for k in ("252.miss","maximum.rescued","same_direction","either_direction",
                     "reverse_only","need_weaker","need_stronger","end_only","suppress_pred_only",
                     "suppress_other_only","both_ends_only","remaining")]])
    emit("mass-limits","l"+"r"*13,[
          r" & \multicolumn{4}{c}{Requests and flags} & \multicolumn{3}{c}{Gains}"
          r" & \multicolumn{3}{c}{Missed by Any} & \multicolumn{3}{c}{101 minus Any on gains} \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}",
          r"Panel & All & Err. & Rows & Calls & $g$ & Err. & Recount"
          r" & $n$ & Frozen & Recount & Net & Frozen & Recount \\"],by,G+F,3.97,"small",1.055)
    emit("mass-delete","ll"+"r"*8,[
          r"Panel & Check & Pairs & Requests & Gains & 001 & 101 & Any & Miss & 101 minus Any \\"],
          delete,F,10.20,"small",1.055)
    emit("mass-direction","l"+"r"*12,[
          r" & & & \multicolumn{3}{c}{Direction} & \multicolumn{2}{c}{Strength}"
          r" & \multicolumn{4}{c}{Only suppression succeeds} & \\",
          r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-12}",
          r"Panel & Miss & Saved & Same & Both & Rev. & Lower & Higher & Total & $s=0$ & $s=288$ & Both & Left \\"],
          other,G,7.04,"small",1.055)


def calibration(src):
    d=src["selection"]
    levels=("keep","total","with_cue","without_cue")
    rows=[]
    assert [d["ranking"][s][0][0] for s in levels]==d["selected"]
    for i in range(11):
        row=[i+1]
        for key in levels:row.extend(d["ranking"][key][i])
        rows.append(row)
    emit("mass-calibrate","r"*13,[
          r"& \multicolumn{3}{c}{Keep} & \multicolumn{3}{c}{Total}"
          r" & \multicolumn{3}{c}{Clause, with} & \multicolumn{3}{c}{Clause, without} \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
          "Rank"+4*r" & $s$ & Kept & Hits"+r" \\"],rows,S,8.85,"small",1.08)
    leave=d["leave_one_pair_out"]
    assert sum(z[-1] for z in leave)==136
    emit("mass-leave","rrrrr",[r"Keep & Total & With & Without & Pairs \\"],leave,S,8.15,"small",1.08)


def tests(src):
    rules=("keep","total","polarity")
    names={"remaining":"Missed by Any","101-maximum.kept":"101 minus Any"}
    for rule in rules:names[rule+"-252.hits"]=NAMES[rule]+" minus 001"
    for rule in rules:names[rule+"-101.kept"]=NAMES[rule]+" minus 101"
    assert set(names)==set(src["family"])
    rows=[]
    for key,desc in names.items():
        z=src["family"][key]
        t=z["net"];r=z["radius"];d=z["sign"]
        assert 160*z["below"]<159*z["total"]<=160*z["through"]
        assert d==int(t[0]>r and t[1]>0)-int(t[0]<-r and t[2]<0)
        rows.append([desc,"All" if key.endswith("hits") else "Gains",sign(t[0]),interval(t),r,
                     interval((0,t[0]-r,t[0]+r)),percentage(z["below"],z["total"]),percentage(z["through"],z["total"]),
                     {1:"Positive",-1:"Negative",0:"Open"}[d]])
    emit("mass-family","llrrrrrrl",[
          r"Comparison & Score & Net & Flags & Radius & Band & Below & Through & Sign \\"],
          rows,["mass11/family/*"],7.0,"small",1.085)
    changes=[]
    z=selected(src)["evaluation"]
    for key in ("maximum",*rules):
        r=z["frozen"]
        changes.append([NAMES[key],*[r[key+"."+k][0] for k in ("kept","rescued","forfeit","outgain","outmiss")]])
    emit("mass-overlap","lrrrrr",[
          r" & & \multicolumn{2}{c}{vs.\ 001} & \multicolumn{2}{c}{vs.\ 101} \\",
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
          r"Reading & Kept & Win & Lose & Win & Lose \\"],changes,G,7.9,"small",1.1)


def flag_details(src):
    panels=selected(src)
    by=[]
    for key,name in NAMES.items():
        if key in ("101","maximum","keep"):by.append(BREAK)
        row=[name]
        for part in ("evaluation","pool"):
            z=panels[part]
            b=z["frozen"];r=z["recount"]
            for item,s in ((b,"hits"),(b,"kept"),(r,"kept"),(r,"miss")):
                row.append(interval(item[key+"."+s]))
        by.append(row)
    emit("mass-flag","lrrrrrrrr",[
          r" & \multicolumn{4}{c}{Evaluation panels} & \multicolumn{4}{c}{All four panels} \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
          "Reading"+2*" & Hits & Kept & Kept again & Miss again"+r" \\"],by,G+F,5.0,"small",1.05)
    contrasts=[]
    for tag in ("evaluation","pool"):
        row=panels[tag]
        for a in ("101-maximum","101-252","keep-252","keep-101","total-252","total-101","polarity-252","polarity-101"):
            left,right=a.split("-")
            cmp=NAMES[left]+" minus "+("001" if right=="252" else NAMES[right])
            t=row["frozen"][a+".hits"]
            v=row["frozen"][a+".kept"]
            w=row["recount"][a+".kept"]
            assert v[0]==w[0]
            contrasts.append([PANELS[tag],cmp,sign(t[0]),interval(t),sign(v[0]),interval(v),interval(w)])
        if tag=="evaluation":contrasts.append(BREAK)
    emit("mass-changes","llrrrrr",[
          r"Panel & Comparison & All & Flags & Gains & Flags & Recount \\"],contrasts,G+F,10.18,"small",1.1)


def nested(data,sets):
    rows=[]
    assert sets["add"]==[[252],[36],[144],[72,216],[18,270],[9,279],[0,288]]
    assert sets["direction"]==[216,252,270,279]
    for tag,label in PANELS.items():
        a=sets["panels"][tag]
        f=data["panels"][tag]["frozen"]
        b,r,v,t=[a[k] for k in ("both","reverse_only","forward_only","neither")]
        assert b+r+v+t==a["gains"]==f["gain"][0]
        assert b+v==f["252.kept"][0] and b+r==f["36.kept"][0]
        miss=a["miss"]
        assert miss[:3]==[f["252.miss"][0],t,t] and miss[-1]==f["remaining"][0]
        assert miss[-2]-miss[-1]==f["end_only"][0]
        p=a["positive"]
        assert p[0]==miss[0]-f["interior_direction"][0]
        rows.append([label,b,v,r,t,*miss,p[0],interval(p),interval([p[0],*p[3:]])])
    emit("mass-nested","l"+"r"*14,[
         r" & \multicolumn{4}{c}{Both directions at $7{:}1$} & \multicolumn{7}{c}{Missed with $k$ available settings}"
         r" & \multicolumn{3}{c}{Interior, $s>144$} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-12}\cmidrule(lr){13-15}",
         r"Panel & Both & Fwd. & Rev. & None & 1 & 2 & 3 & 5 & 7 & 9 & 11 & Miss & Frozen & Recount \\"],
         rows,["suffix-sets/panels/*","suffix-sets/add","suffix-sets/direction",*G],5.1,"small",1.07)


def render(data,sets):
    fixed(data)
    limits(data)
    calibration(data)
    tests(data)
    flag_details(data)
    nested(data,sets)


if __name__=="__main__":
    render(load("mass11"),load("suffix-sets"))
    write("mass11-tables",LOCATORS)
