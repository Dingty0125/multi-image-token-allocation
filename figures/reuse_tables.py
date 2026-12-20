"""Fixed-response page sharing. Check every contrast against component totals."""
from math import fsum
from series import load,write,same
from main_tables import emit,fmt,pt,LOCATORS
from single_tables import limits

CELLS={f"{r}.{k}":[label,v] for r,label in zip("37s",["3B","7B","S"])
       for k,v in (("ratio",336),("one",384))}
DATA={k:load("arrival-"+k) for k in ("double","triple","window")}
GAP=r"\addlinespace[2pt]"
SUB="panels/default.score/"
POP=[(173,160,184,166,831,813,834),(80,70,80,70,344,334,346),(119,119,238,238,952,952,952)]


def verify():
    for j,(name,x) in enumerate(DATA.items()):
        d=x["design"]
        assert tuple(d[k] for k in ("groups","eligible_groups","galleries","eligible_galleries",
                                   "inputs","eligible_inputs","references"))==POP[j]
        for grade,v in x["panels"].items():
            for k,count in (("exchange",48),("policies",42),("pairing",60)):
                if k not in v:
                    continue
                t=v[k]
                assert len(t["scores"])==t["planned"]==count
                assert t["draws"]==10000 and t["seed"]==261279+j
                mass=fsum(t["group_mass"])
                assert len(t["group_mass"])==d["groups"]
                same(mass/d["groups"],d["mass"])
                for c in CELLS:
                    q=v["eligible"][c]
                    a,u=q["C"],q["Z"]
                    if k=="exchange":
                        b,e=q["O"],q["U"]
                        diff={"T":a-u,"R":b-u,"Q":a-b,"R-Q":2*b-u-a,
                              "A":e-u,"D":b-e,"D-Q":2*b-e-a,"C-U":a-e}
                    elif k=="policies":
                        diff={s:q["share"]-q[s] for s in ("spread","P","F","widen","extra","wide","C")}
                    else:
                        same(q["H"],(a+q["S"])/2)
                        same(q["M"],(a+q["X"])/2)
                        same(q["widen"],(q["base"]+q["wide"])/2)
                        diff={s:q[s.split("-")[0]]-q[s.split("-")[1]]
                              for s in ("H-M","C-Z","S-Z","X-Z","H-b576","H-short","H-widen",
                                        "M-b576","M-short","M-widen")}
                    for s,ref in diff.items():
                        col=c+"."+s
                        same(t["scores"][col]["est"],ref)
                        same(fsum(t["totals"][col])/mass,ref)
                    if k=="pairing":
                        for s in ("short","H","M","b576","widen"):
                            ledger=v["charges"]["raw"][c][s]
                            same(ledger["visual"],952*576)
                            same(ledger["selector_text"],{"short":93772,"H":46886,"M":46886}.get(s,0))
    assert len(DATA)==3


def make(key,pop,labels,level,terms,family="exchange",gap=3.1,stretch=1.02):
    rows=[]
    info=[]
    for n,name in enumerate(pop):
        if n:
            rows.append(GAP)
        v=DATA[name]["panels"]["default.score"]
        if level:
            info.append("arrival-"+name+"/"+SUB+"eligible")
        if terms:
            info.append("arrival-"+name+"/"+SUB+family)
        for c,head in CELLS.items():
            lead=[n+2] if len(pop)>1 else []
            row=lead+head+[fmt(v["eligible"][c][z]) for z in level]
            for z in terms:
                row.append(limits(v[family]["scores"][c+"."+z]))
            rows.append(row)
    tag="Pages & " if len(pop)>1 else ""
    hdr=tag+"Reader & Sites & "+labels+r" \\"
    assert hdr.count("&")==len(rows[0])-1
    emit(key,("c" if tag else "")+"lr"+"r"*len(level)+"c"*len(terms),
         [hdr],rows,info,gap=gap,stretch=stretch)


def original():
    pop=["double","triple"]
    make("borrow-levels",pop,r"Own $a$ & Borrow $b$ & Uniform $u$ & External $e$ & Omit overlap & Share",
         ["C","O","Z","U","U31","share"],[],gap=4.5)
    make("borrow-uniform",pop,r"$a-u$ & $b-u$ & $a-b$ & $(b-u)-(a-b)$",
         [],["T","R","Q","R-Q"],gap=2.7)
    make("borrow-outside",pop,r"$a-e$ & $b-e$ & $e-u$ & $(b-e)-(a-b)$",
         [],["C-U","D","A","D-Q"],gap=2.7)


def transfer():
    pop=["triple"]
    make("borrow-share",pop,r"Spread & Fixed list & Assigned list & Fresh long",
         [],["spread","P","F","C"],"policies",gap=4)
    make("borrow-spend",pop,r"Widen one & Widen two & All 768",
         [],["widen","extra","wide"],"policies",gap=8.5)
    pop=["window"]
    make("pair-levels",pop,r"Own & Same & Cross & Uniform & Aligned & Mixed & Short & Balanced & Widen",
         ["C","S","X","Z","H","M","short","b576","widen"],[],gap=4.4)
    make("pair-donor",pop,r"Own $-$ Uniform & Same $-$ Uniform & Cross $-$ Uniform & Aligned $-$ Mixed",
         [],["C-Z","S-Z","X-Z","H-M"],"pairing",gap=3.2)
    rows=[]
    data=DATA["window"]["panels"]["default.score"]["pairing"]
    for pol,s in zip(("Aligned","Mixed"),("H","M")):
        if rows:
            rows.append(GAP)
        for c,head in CELLS.items():
            dec=data["decisions"][c]
            assert not dec["reversal_best"]
            wins=[]
            codes=["short","b576","widen"]
            for tag,z in zip(("S","B","W"),codes):
                fun=lambda k:data["scores"][c+"."+k]
                check=fun("H-M")["sim_lo"]>0 and fun("H-"+z)["sim_lo"]>0 and fun("M-"+z)["sim_hi"]<0
                assert check==dec["reversal"][z]
                if check:
                    wins.append(tag)
            rows.append([pol,*head,*[limits(fun(s+"-"+z)) for z in codes],
                         (", ".join(wins) or "None") if s=="H" else ""])
    emit("pair-controls","llrcccc",
         [r"Rule & Reader & Sites & vs.\ Short & vs.\ Balanced & vs.\ Widen & Reversal \\"],
         rows,["arrival-window/"+SUB+"pairing"],gap=4,stretch=1.01)


if __name__=="__main__":
    verify()
    original()
    transfer()
    write("reuse-tables",LOCATORS)
    print("Verified four grades, all component totals and",len(LOCATORS),"tables")
