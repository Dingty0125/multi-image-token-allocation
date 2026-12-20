"""Nominal coefficients at partial and complete prefixes. No answers or logits needed."""
from fractions import Fraction
from pathlib import Path
import sys
from main_tables import emit,LOCATORS
from series import load,write

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"reproduction"/"rerun"/"programs"))
from prefix_role_design import ROWS,MODES,WIDTH


def weights():
    display=load("display-one")["illustration"]
    # The eight-position illustration scales by 36 to the actual photo quota.
    assert WIDTH==288 and MODES=="PVDQ"
    assert [row["arm"] for row in display]==list("BMCO")
    seen=set()
    def show(a,b):
        return f"$({a},{b})$"
    rows=[]
    for slot in range(2):
        for sample in display:
            order=1 if slot==0 else -1
            k,r=[x*(WIDTH//8) for x in sample["counts"][::order]]
            s,t=[x*(WIDTH//8) for x in sample["sums"][::order]]
            w,v=Fraction(s,k),Fraction(t,r)
            assert k+r==s+t==WIDTH
            assert [str(w),str(v)]==sample["per_key"][::order]
            if k!=s:
                for mode in MODES:seen.add((mode,k,s))
            else:
                assert w==v==1
                for mode in "PQ":seen.add((mode,k,k))
            # Off means visual keys retain unit multipliers. The first two
            # delimiters have no right-image key, so that component is absent.
            rows.append(["Left" if slot==0 else "Right",sample["arm"],
                         show(k,r),show(w,v),k,s,show(k,r),show(s,t),show(s,t)])
        if not slot:rows.append(r"\midrule")
    assert len(ROWS)==len(seen)==22 and seen==set(ROWS)
    emit("visible-weights","llrrrrrrr",
         [r"& & & & \multicolumn{2}{c}{Early sum} & \multicolumn{2}{c}{Last sums} & Question \\",
          r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
          r"Pick & Arm & Sites & Factors if on & Off & On & Off & On & Sums \\"],
         rows,["display-one/illustration","reproduction/rerun/programs/prefix_role_design.py/ROWS"],
         3.4,"footnotesize",1.13)


if __name__=="__main__":
    weights()
    write("visible-weights-tables",LOCATORS)
