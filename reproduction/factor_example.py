"""Export the measured text-matched readings in one of four portable formats."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

from anchor_screen import MODES, linked, template
from recovery_audit import HEADER

ROOT=Path(__file__).resolve().parent/"data"
CELLS=tuple(format(i,"03b") for i in range(8))
FULL=HEADER[:3]+CELLS
COLUMNS={"P":(0,3,4,7),"Q":(0,1,6,7),"full":tuple(range(8))}
ORDER=((4,14,2,5,7,15,16,8),(4,12,6,3,1,11,10,0))


def readings(root=ROOT,exchange=False):
    obj=json.loads(gzip.decompress((root/"factor"/"fxtext7.json.gz").read_bytes()))
    assert (obj["name"],obj["panel"],obj["blocks"],obj["exchange"])==("fxtext7","text",226,"all")
    assert len(obj["examples"])==1808
    label="exchange" if exchange else "primary"
    for i,item in enumerate(obj["examples"]):
        g,d,j=item["group"],item["display"],item["iteration"]
        assert (g,d,j)==(i//8,i//4%2,i%4)
        raw=item[label]["score"]
        side=item["slot"]
        assert side in (0,1) and len(raw)==18 and raw[:9:4]==raw[9::4]
        assert all(type(v)==int and v in (0,1) for v in raw)
        y=tuple(raw[k] for k in ORDER[side])
        opposite=raw[0 if side==0 else 8]
        yield (str(g),f"text-{label}-{g}-{d}-{j}",288),y,opposite


def columns(rows,mode):
    for info,y,_ in rows:
        yield (*info,*(y[j] for j in COLUMNS[mode]))


def packet(rows,mode):
    rows=list(rows)
    items=linked(*(columns(rows,key) for key in ("P","Q")))
    grades={ids[1]:{"101":y[5],"010":y[2],"opposite":opp} for ids,y,opp in rows}
    data=template(items,mode)
    for q in data["queries"]:q["grade"]=grades[q["request"]][q["read"]]
    return data


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--exchange",action="store_true",help="only the exchanged batch layout")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export",choices=COLUMNS,help="print all eight grades or one four-grade control set")
    mode.add_argument("--filled",choices=tuple(MODES),help="print the measured grades for each requested lookup")
    args=parser.parse_args()
    rows=readings(args.root,args.exchange)
    if args.filled is not None:
        print(json.dumps(packet(rows,args.filled),allow_nan=False,indent=2))
    else:
        writer=csv.writer(sys.stdout,lineterminator="\n")
        writer.writerow(FULL if args.export=="full" else HEADER)
        writer.writerows(columns(rows,args.export))
