"""Recompute numerical figure inputs from the anonymous records, offline.

Run from any working directory. This does not run a checkpoint. The default
compares a few central examples. Use --list for coverage and --all for every
listed analysis. Only floating point estimates have a comparison tolerance.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "figures" / "inputs"
RECORDS = ROOT / "reproduction"
DIRECT = """
agreement alignment answer-classes channel-results copy-orientation credit-turnover
dense-agreement equal-sources feature-copies gain-ratios gain-turnover onset-displays onset-exact onset-order partial-schedule onset-votes onset-rules onset-results onset-changes onset-added onset-competitors page-onset page-period photo-match photo-complements movement role-witness prefix-roles role-totals prefix-balance anchor-profiles factor factor-contrasts factor-cost hint hint-history
history-strings improvement-count item-components joint-traces
overall-recovery priority-recovery rank-recovery recovery-across
recovery-groups recovery-scales rematching response-totals retrieved-controls reversed-gains
reversed-menus threshold-intersection target-pairs target-crossing target-resampling erasure hint-transfer photo-pool eight-choices eight-anchors neutral-page visibility visibility-limit visibility-certificate visibility-mixture mass11 suffix-sets baseline-errors gain-value matched-s aligned-policy hard-photo hard-page split-weights site-credit credit-scale preview-mix width-links
""".split()
OTHER = ["site-margins", "hint-choices", "onset-history", "history-primary", "portable-panels", "fetch-answers", "batch-answers",
         "recovered-answers", "matched-controls", "success-margins", "missed-credit"]
NAMES = tuple(sorted(DIRECT + OTHER))
SHORT = ("credit-turnover", "recovery-groups", "equal-sources")


def compare(actual, expected, path):
    if type(actual) is not type(expected):
        raise ValueError(f"{path} has type {type(actual).__name__}, expected {type(expected).__name__}")
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{path} has different keys")
        return sum(compare(actual[k], expected[k], path + "/" + k) for k in actual)
    if isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"{path} has different length")
        return sum(compare(u, v, f"{path}/{i}")
                   for i, (u, v) in enumerate(zip(actual, expected, strict=True)))
    if isinstance(actual, float):
        if not math.isfinite(actual) or not math.isclose(actual, expected,
                                                        rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{path} differs by more than the tolerance")
    elif actual != expected:
        raise ValueError(f"{path} differs")
    return 1


def regenerate(name, scratch):
    def run(module, *args):
        package = "rerun." if module == "onset_history" else "analysis."
        cmd = [sys.executable, "-B", "-s", "-E", "-m", package + module, *args]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        return json.loads(subprocess.check_output(cmd, env=env, cwd=RECORDS))

    if name == "site-margins":
        return run("site_margins", str(INPUTS / "hard-photo.json"))
    if name == "hint-choices":
        return json.loads(subprocess.check_output([sys.executable, "-BS", "hint_choices.py"], cwd=RECORDS))
    if name == "onset-history":
        return run("onset_history")
    if name == "recovered-answers":
        return run("recovery")
    if name == "matched-controls":
        raw = run("matched_controls")
        return {"rows": {model: raw[model]["table"] for model in ("3", "7")},
                "example": run("split_example")}
    if name == "success-margins":
        rows = run("grade_reports")
        combined = run("combined_margins")
        assert len(rows) == 24 and rows.keys() == combined.keys()
        for key, item in combined.items():
            assert item.pop("exact") and item["gap"] == [0, 0]
            rows[key]["combined"] = item
        # The two simple counting bounds and their constructive witnesses
        # agree with the optimization for the paper's opening comparison.
        proof = run("signed_gain")
        example = rows["7.score.original.n4"]
        assert [proof["floor"], proof["ceiling"]] == example["combined"]["outer"]
        assert proof["D"] == example["observed"]["net"]
        assert proof["G"] == sum(example["observed"][k] for k in
                                 ("only_M", "only_C", "both", "neither"))
        return rows
    if name == "missed-credit":
        return run("missed_credit")
    if name == "history-primary":
        return run("history_exact")
    if name == "portable-panels":
        return {"score": run("portable_panels"), "exact": run("portable_panels", "--exact")}
    if name in ("fetch-answers", "batch-answers"):
        tmp = scratch / "estimated.json"
        if not tmp.exists():
            data = run("fetch_application")
            with tmp.open("x", encoding="utf8") as stream:
                json.dump(data, stream, allow_nan=False)
            run("recheck_fetch", str(tmp))
        if name == "batch-answers":
            return run("batch_winners", str(tmp))
        return json.loads(tmp.read_bytes())
    if name == "visibility-limit":
        return run("visibility_limit", "--full")
    if name not in DIRECT:
        raise ValueError(name)
    return run(name.replace("-", "_"))


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list the supported figure inputs")
    mode.add_argument("--all", action="store_true", help="run every listed comparison")
    parser.add_argument("names", nargs="*", help="figure input names from --list")
    args = parser.parse_args()
    if args.names and (args.list or args.all):
        parser.error("supply names separately from --all and --list")
    if args.list:
        print("\n".join(NAMES))
        return
    selected = NAMES if args.all else tuple(args.names) or SHORT
    if len(set(selected)) != len(selected) or set(selected) - set(NAMES):
        parser.error("use distinct names from --list")
    total = 0
    with tempfile.TemporaryDirectory() as work:
        for name in selected:
            answer = regenerate(name, Path(work).resolve())
            reference = json.loads((INPUTS / (name + ".json")).read_bytes())
            values = compare(answer, reference, name)
            total += values
            print(name, "agrees on", values, "fields", flush=True)
    print(len(selected), "inputs checked,", total, "fields")


if __name__ == "__main__":
    main()
