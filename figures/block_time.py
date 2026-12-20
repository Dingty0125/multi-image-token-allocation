"""The empirical scope of the block timers, not a total cost estimate."""
from math import fsum
from series import load,write
from main_tables import emit,LOCATORS


def main():
    rows=[]
    files=[]
    seconds=[]
    outputs=[]
    blocks={"kheval":("Photos",136,1088),"kceval":("Test receipts",36,288),
            "kdeval":("Documents",173,834),"rktrain":("Train receipts",186,1488),
            "skytrain":("Repeat",186,1488)}
    for key,(name,count,n) in blocks.items():
        seen=[]
        for suffix in ("3","7"):
            path=key+suffix+"-audit"
            a=load(path)
            files.append(path)
            assert a["key"]==key+suffix and a["blocks"]==count
            number=a["responses" if key=="skytrain" else "generations"]
            assert number==n*(75 if key=="skytrain" else 49)
            outputs.append(number)
            assert a["seconds"]>0
            seconds.append(a["seconds"])
            seen.append(f'{a["seconds"]:,.1f}')
        rows.append([name,count,f"{number:,}",*seen])
    assert sum(outputs[:-2])==362404 and sum(outputs[-2:])==223200
    assert round(fsum(seconds)/3600,2)==4.57
    emit("block-time","lrrrr",[r"Panel & Groups & Outputs & 3B (s) & 7B (s) \\"],
         rows,files,gap=4.0,size="footnotesize")
    write("time-tables",LOCATORS)
    print("Outputs",sum(outputs),"hours",fsum(seconds)/3600)


if __name__=="__main__":
    main()
