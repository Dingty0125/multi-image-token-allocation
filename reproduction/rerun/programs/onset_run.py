"""Matched 3B experiment on the original additional receipts. Both directions precede routing."""
import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

import torch

from accum_run import (Engine, MODELS, root_for, save_json, fingerprint, inputs,
                       inventory, prepare, verify, stamp, digest, load, SUPPLEMENT,
                       guarded, precision)
from onset_spec import CAP, BLOCKS, MAX_MB, configuration
from onset_grid import answers, matching_directions, equal_rows
from onset_reference import replay

FILES = (*SUPPLEMENT, "onset_spec.py", "onset_grid.py", "onset_reference.py", "onset_run.py")


def measure(bases, panels, config, event, weights=None, previous=None, cap=CAP, captures=None):
    try:
        return grids(bases, panels, config, event, weights, previous, cap, captures)
    except Exception as exc:
        # Prior flushed events give the display, grid, and last prompt even if JSON is incomplete.
        event("failure", kind=type(exc).__name__, reason=str(exc)[:250])
        raise


def grids(bases, panels, config, event, weights, previous, cap, captures):
    results = []
    controls = []
    for i, setup in enumerate(config):
        k, d = setup["k"], setup["slot"]
        plan = panels[int(k == 384)][d]
        event("grid", index=i, validation=previous is not None)
        if previous is None:
            row, replayed = answers(bases, plan, setup, cap, event=event,
                                    capture=captures[i] if captures is not None else None)
            assert not replayed
            results.append(row)
            if i % 2:
                matching_directions(results[-2], row)
            event("saved", index=i, digest=digest(row))
        else:
            reference = partial(replay, weights=weights, progress=event)
            assert captures is not None and captures[i]
            row, replayed = answers(bases[:1], plan, setup, cap, reference, captures[i], event)
            assert not captures[i]
            saved = dict(previous[i])
            for name in ("anchors", "outputs"):
                saved[name] = saved[name][:1]
            equal_rows(saved["outputs"][0]["answers"], row["outputs"][0]["answers"], "repeat")
            assert row == saved and len(replayed) == 1, ("repeat", i)
            controls.append(replayed[0])
            event("checked", index=i, digest=digest(replayed[0]))
    assert len(results)+len(controls) == 6
    return controls or results


def one_pair(e, path, imgs, pair, uid, spec, setup):
    start = stamp()
    log = path.with_suffix(".log")
    with log.open("x") as out:
        def event(phase, **fields):
            out.write(json.dumps(dict(phase=phase, **fields), allow_nan=False,
                                 separators=(",", ":"))+"\n")
            out.flush()
        event("begin", reduced=precision(True))
        frames, info = prepare(e, imgs, pair, uid, path.name, spec)
        assert len(frames) == 2
        event("prepared", **info)
        precision(True)
        encode = stamp()-start
        measurements = []
        controls = []
        copies = [[{} for _ in range(6)] for _ in range(2)] if spec["smoke"] else [None]*2
        with guarded(e.net, event) as seen:
            for flip, (bases, panels) in enumerate(frames):
                assert len(bases) == 4 and len(panels) == 2
                event("start_display", flip=flip)
                measurements.append(measure(bases, panels, spec["settings"], event, captures=copies[flip]))
            middle = stamp()
            if spec["smoke"]:
                weights = load(Path(spec["source"])/path.name)["weights"]
                for flip, (bases, panels) in enumerate(frames):
                    event("start_checks", flip=flip)
                    controls.append(measure(bases, panels, spec["settings"], event,
                                            weights[::1-2*flip], measurements[flip], captures=copies[flip]))
                assert not any(x for display in copies for x in display)
        end = stamp()
        peak = round(torch.cuda.max_memory_allocated()/1e6)
        assert 0 < peak < MAX_MB
        event("end", peak_MB=peak)
    normal = (middle if spec["smoke"] else end)-start
    timing = dict(setup=setup, normal=normal, extra=end-middle if spec["smoke"] else 0.,
                  encode=encode, peak_MB=peak, forwards=seen[0])
    save_json(path, dict(key=uid, **info, **timing, log=fingerprint(log),
                         records=measurements, controls=controls))
    return timing


@torch.inference_mode()
def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", choices=("rksm3", "rktrain3"), required=True)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv("HF_HUB_OFFLINE") == "1"
    assert a.smoke == (a.source == "rksm3")
    assert a.out.name == ("oism3" if a.smoke else "oitrain3")
    a.out.mkdir(exist_ok=False)
    split = "dev" if a.smoke else "train"
    tasks, stats, index = inventory(".", "cord", split)
    if a.smoke:
        tasks = tasks[:1]
    assert len(tasks) == (1 if a.smoke else BLOCKS)
    history = verify(a.source, tasks, split, a.smoke, index, stats)
    for name in FILES:
        assert name not in history["sources"]
        history["sources"][name] = fingerprint(name)
    precision(True)
    assert history["model"] == "3b"
    before = time.perf_counter()
    e = Engine(root_for(a.cache, MODELS["3b"]))
    assert e.net.config.text_config._attn_implementation == "sdpa"
    assert e.net.get_input_embeddings().weight.dtype == torch.bfloat16
    load_seconds = stamp()-before
    spec = dict(**history, dataset="cord", split=split, offset=0, limit=int(a.smoke),
                smoke=a.smoke, cap=CAP, backend="math", treatment="onset",
                initial=True, reader_reduced=False, tf32=False, blocks=len(tasks),
                questions=8*len(tasks), eos=sorted(e.eos), stats=stats, index=index,
                settings=configuration())
    save_json(a.out/"spec.json", spec)
    images = inputs(tasks, "cord")
    setup = stamp()-start
    print(json.dumps(dict(setup=setup, load=load_seconds, manifest=fingerprint(a.out/"spec.json"))),
          flush=True)
    tic = time.perf_counter()
    for i, (uid, pair) in enumerate(tasks):
        path = a.out/f"{i:04d}.json"
        imgs = [images[v["uid"]] for v in pair]
        timing = one_pair(e, path, imgs, pair, uid, spec, setup)
        elapsed = stamp()-tic
        print(json.dumps(dict(block=i+1, total=len(tasks), elapsed=elapsed,
                              remaining=round(elapsed*(len(tasks)-i-1)/(i+1)),
                              sha=fingerprint(path), **timing), allow_nan=False), flush=True)
    precision(True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
