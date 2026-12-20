"""Jointly check each switch against flipped and alternative-strength measurements."""
from hashlib import sha256
import json
import numpy as np

from . import choices, layouts, receipt_rates, strength

PINS = {
    "strength/skytrain3.json.gz": "0c70ffedcda7720b9fc61ab3c4aea407d18fb4c0b14a98dffc634af2e398b899",
    "strength/skytrain7.json.gz": "176c207934474fd542e8d1f0b14a4d52acb23d5cf74f374ce99fe1ad66e885a5",
    "receipts/rktrain3.json.gz": "d768c06fa151b013da7270a513c90638b36a983f7c0dad38da3ed615c899895f",
    "receipts/rktrain7.json.gz": "a2eaa6568493cd09aad85a532f186358eed31a161cc72790e602541625d73766",
    "cue_scores.json.gz": "333a38c840fef84d0e99641d02b9a057343469404e31d87a73558dc524e405ce"
}
LEVELS = ("base","seven","opposed","full")
FIELDS = ("score","exact")
WAYS = ("forward","reverse")
MODES = ("observed","forced","possible")


def indices(columns, slot, low, way, menu):
    """Return distinct pass and fail requirements for a single linked request."""
    assert slot in (0,1) and way in WAYS and menu in LEVELS and low in ("f1","n1")
    lookup = {c:i for i,c in enumerate(columns)}
    assert len(columns)==len(lookup)
    passing, failing = [], []
    for t, width in enumerate((low,"n4")):
        win = "CM"[t ^ (way=="reverse")]
        lose = "MC"[t ^ (way=="reverse")]
        def ix(arm,share=14,p=slot):
            return lookup[f"{width}.{arm}{share}.{p}"]
        passing.extend([ix(win), ix("O")])
        failing.append(lookup[width+".B"])
        for share in strength.SHARES if menu=="full" else (14,):
            failing.append(ix(lose,share))
        if menu!="base":
            opposite = strength.SHARES if menu in ("opposed","full") else (14,)
            for share in opposite:
                failing.extend(ix(a,share,1-slot) for a in "MCO")
    assert len(passing)==4 and len(failing)==dict(base=4,seven=10,opposed=28,full=34)[menu]
    assert len(set(passing+failing))==len(passing+failing)
    return passing, failing


def event(values, flags, slots, columns, low, way, menu):
    assert values.shape==flags.shape==(len(slots),len(columns))
    assert values.dtype==bool and flags.dtype==bool
    assert set(slots)<={0,1}
    actual = np.empty(len(slots),bool)
    forced = np.empty_like(actual)
    possible = np.empty_like(actual)
    for p in (0,1):
        keep = slots==p
        pos,neg = indices(columns,p,low,way,menu)
        y = values[keep]
        good = np.concatenate((y[:,pos],~y[:,neg]),axis=1)
        free = flags[keep][:,pos+neg]
        actual[keep] = good.all(axis=1)
        forced[keep] = (good&~free).all(axis=1)
        possible[keep] = (good|free).all(axis=1)
    assert not (forced&~actual).any() and not (actual&~possible).any()
    return dict(observed=actual,forced=forced,possible=possible)


def columns_for(original, second):
    remap = layouts.aligned(original,second)
    shared = sorted(remap,key=lambda k:remap[k][0])
    return shared, [remap[k][0] for k in shared]


def flags(rows, idx, tie):
    return (np.asarray([v[tie] for v in rows],bool) |
            np.asarray([v["cap"] for v in rows],bool))[:,idx]


def tally(x, rows):
    assert len(x)==len(rows)==1488 and x.dtype==bool
    ids = np.flatnonzero(x)
    y = [rows[j] for j in ids]
    return dict(n=len(y),pairs=len({int(t["group"]) for t in y}),
                equal_amount=sum(int(t["same_total"]) for t in y),
                preview_missed=sum(t["slot"]!=t["annotated"] for t in y))


def run(model):
    for k,d in PINS.items():
        if sha256((choices.DATA/k).read_bytes()).hexdigest()!=d:
            raise ValueError("input or ordering differs from the archived measurements")
    picks = choices.decide()["rktrain3"][0]
    orig = receipt_rates.read(receipt_rates.DATA/("rktrain"+model+".json.gz"))
    later = strength.read(strength.DATA/("skytrain"+model+".json.gz"))
    names,idx = columns_for(orig,later)
    studies = {"original":(orig["examples"],names,idx,"tie"),
               "repeat":(later["examples"],later["columns"],list(range(75)),"any_tie")}
    roster = orig["examples"]
    for rows,_,_,_ in studies.values():
        choices.compare(picks,rows)
    slots = np.array([v["slot"] for v in roster])
    assert int(sum(r["slot"]!=r["annotated"] for r in roster))==16
    assert sum(r["same_total"] for r in roster)==16
    out = {}
    for total,low in (("fixed","f1"),("native","n1")):
        out[total] = {}
        for way in WAYS:
            results = out[total][way] = {}
            by_grade = {}
            for field in FIELDS:
                events = by_grade[field] = {}
                for layout,(rows,cols,index,tie) in studies.items():
                    y = np.array([r[field] for r in rows],bool)[:,index]
                    free = flags(rows,index,tie)
                    assert y.shape[1]==len(cols)
                    for lv in LEVELS[:2] if layout=="original" else LEVELS:
                        events[layout+"."+lv] = event(y,free,slots,cols,low,way,lv)
                for lv in LEVELS:
                    before = events["original."+("base" if lv=="base" else "seven")]
                    after = events["repeat."+lv]
                    events["matched."+lv] = {k:before[k]&after[k] for k in MODES}
                for layout in ("original","repeat","matched"):
                    for a,b in zip(LEVELS,LEVELS[1:]):
                        if layout=="original" and b=="opposed":
                            break
                        before,after = events[layout+"."+a],events[layout+"."+b]
                        assert all(not (after[k]&~before[k]).any() for k in MODES)
            by_grade["both"] = {
                v:{k:by_grade["score"][v][k]&by_grade["exact"][v][k] for k in MODES[:2]}
                for v in by_grade["score"]}
            for field,events in by_grade.items():
                results[field] = {v:{k:tally(x,roster) for k,x in options.items()}
                                  for v,options in events.items()}
    return out


def all_settings():
    return {k:run(k) for k in ("3","7")}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(all_settings(),indent=2,allow_nan=False))

