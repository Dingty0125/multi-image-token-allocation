"""All-site photo allocation with a fixed preview and one new batch."""
from aligned_policy_tables import bands
from main_tables import emit, LOCATORS
from matched_s_tables import GROUPS, MID, span
from series import load, write

ACTIONS=(("000",4,4,4),("001",4,4,7),("Keep",4,4,8),("Hard",8,8,8),
         ("101",7,4,7),("X",7,4,8),("111",7,7,7),("Z",7,7,8))
TESTS=(("X-Hard","all"),("Z-Hard","all"),("Hard-111","all"),
       ("X-Hard","gain"),("Z-Hard","gain"))


def render(packet):
    panels=packet["panels"]
    rows=[]
    head=r"Rule & Sites & Pre & Suf & "+r" & ".join(["Hits & Kept & Else & Lost & Flags"]*3)+r" \\"
    for trio in (("single","two","U"),("familiar","evaluation","pool")):
        if rows:rows.append(MID)
        rows.extend([r"& & & & "+" & ".join(r"\multicolumn{5}{c}{"+GROUPS[k]+"}" for k in trio)+r" \\",
                     r"\cmidrule(lr){5-9}\cmidrule(lr){10-14}\cmidrule(lr){15-19}",head,MID])
        for arm,k,u,s in ACTIONS:
            row=[arm,k,u,s]
            for name in trio:
                p=panels[name]
                a=p["hits"][arm]
                assert a["all"]==p["n"]["correct"]+a["gain"]+a["both_wrong"]-a["lost"]
                row.extend((format(a["all"],","),a["gain"],a["both_wrong"],a["lost"],p["flags"][arm]))
            rows.append(row)
    emit("hard-photo-counts","l"+"r"*18,rows[:3],rows[4:],
        ["hard-photo/panels/*/hits","hard-photo/panels/*/flags"],2.55,"footnotesize",1.04)
    schedule=[(k,m) for k in ("X-Hard","Z-Hard","Hard-111") for m in ("all","gain") if (k,m) in TESTS]
    bands(packet,"hard-photo","hard-photo-family",schedule,panels["evaluation"],4.8)
    rows=[]
    for k in ("single","two","U","familiar","evaluation","pool"):
        p=panels[k]
        n=p["n"]
        line=[GROUPS[k],p["pairs"],format(n["all"],","),p["preview_errors"],p["marked"],
              format(n["correct"],","),n["gain"],n["both_wrong"]]
        for m in ("Hard","Z"):
            v=p["contrasts"][m+"-111"]["gain"]
            assert v["win"]==0 and v["high"]<=0 and -v["net"]==n["gain"]-p["hits"][m]["gain"]
            line.extend((-v["net"],span(-v["high"],-v["low"])))
        rows.append(line)
    emit("hard-photo-sets","l"+"r"*11,[
        r"Panel & Pairs & Requests & Err. & Marked & Right & Gains & Shared & Hard & Range & Z & Range \\"],
        rows,["hard-photo/panels/*/n","hard-photo/panels/*/contrasts"],4.3,"small",1.02)
    write("hard-photo-tables",LOCATORS)


if __name__=="__main__":
    render(load("hard-photo"))
