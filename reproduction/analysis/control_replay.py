"""Check the archived order before replaying the restricted access calculation.

Numeric group and slot fields alone cannot identify every request. This entry
point accepts only the distributed pairs of archives and the full fixed plan.
For new model runs rebuild both projections from the corresponding raw output.
"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .control_budget import DATA, NAMES, plan
from .gain_queries import simulate


FROZEN={
    "access/kceval3.json.gz": "ccb6366183a6071ddc02169ea3c959ded5be71752822f7dd93c9cbecd4ef3a0d",
    "access/kceval7.json.gz": "e7563eebf0ad95a8b91907fc6686efa6df7670f22217a16b3dd7fb502f40be99",
    "access/kdeval3.json.gz": "439241c3fbd9a4e4505f340691c858aad0a0cbab02494d30e99cdac01cb6e05a",
    "access/kdeval7.json.gz": "3e184f943fb0054d783d98f49da06746777d7576f44d46c8d0e862c9b38aa79a",
    "access/kheval3.json.gz": "9646040c3e25e20b81e0588e30b414ff64fd4debed1f03d10e34198712b5bf20",
    "access/kheval7.json.gz": "eacf8c80fa547752bcfc6504e01e916294a7309adae0c3df39edae4f809b6cab",
    "access/rktrain3.json.gz": "f1f7e41a348f5141d7d39b75a64acf14ec09a58bde1aa52f6c599b7f44cfd19d",
    "access/rktrain7.json.gz": "3be3a94c5809bde98a6ff9deed98c0d05549613f3e73650f6dbdfd82754cd74b",
    "plans": "a225a7e3c98e78aefbf2cb9aeff7fa72d853a540f92688e0c1a378f7be2514fb",
    "rates/kceval3.json.gz": "4e68715cad6e813ee34fc4bd4bdf5ba58394d2c9919c94d6d065653b594cb2b8",
    "rates/kceval7.json.gz": "f26d51fcb8e18b856aafc3e53d545714c63991933f7749ac1cd69b7ef1ad5dd6",
    "rates/kdeval3.json.gz": "0a9dc45fc1ff25b41cab98f68d41b9abb1692a83477dfa8e764fef13380cc324",
    "rates/kdeval7.json.gz": "15d0b51715f85649a44c0009db7ab49951d824d25029f6b318d5f11c70044bd1",
    "rates/kheval3.json.gz": "2482d470ad7e35009be58e969308b8ec43d92a96c9ebae79938f9e45fa2a818b",
    "rates/kheval7.json.gz": "a6df17425a68b3b59342b82ed76b2105ff0fd43ede6e2ada8b3a1eead0411931",
    "receipts/rktrain3.json.gz": "d768c06fa151b013da7270a513c90638b36a983f7c0dad38da3ed615c899895f",
    "receipts/rktrain7.json.gz": "a2eaa6568493cd09aad85a532f186358eed31a161cc72790e602541625d73766"
}


def checked_inputs(root):
    # Inspect bytes independently of the scoring and control-query routines.
    wanted={"access/"+n+".json.gz" for n in NAMES}
    wanted.update(("receipts/" if n.startswith("rk") else "rates/")+n+".json.gz" for n in NAMES)
    if wanted|{"plans"}!=set(FROZEN):
        raise RuntimeError("invalid panel inventory")
    snapshot={}
    for key in sorted(wanted):
        raw=(root/key).read_bytes()
        if sha256(raw).hexdigest()!=FROZEN[key]:
            raise ValueError("file or record order differs from the distributed data: "+key)
        snapshot[key]=raw
    return snapshot


def validate(charges):
    buf=json.dumps(charges,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
    if sha256(buf).hexdigest()!=FROZEN["plans"]:
        raise ValueError("record selection or charges changed")


def checked(root=DATA):
    if not __debug__:
        raise RuntimeError("enable assertions")
    snapshot=checked_inputs(root)
    with TemporaryDirectory() as d:
        # Use exactly the bytes that passed the paired inventory check.
        base=Path(d)
        for key,raw in snapshot.items():
            f=base/key
            f.parent.mkdir(exist_ok=True)
            with f.open("xb") as out:
                out.write(raw)
        charges,_=plan(base)
        validate(charges)
        result=simulate(base,frozen=charges)
    return {"charges":charges,"replay":result}


if __name__=="__main__":
    print(json.dumps(checked(),indent=2,allow_nan=False))
