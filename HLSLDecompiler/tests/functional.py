"""Functional check of round-tripped compute shaders on the WARP device.

    python -I functional.py RTDIR [--jobs N] [--timeout S] [--filter SUBSTR] [--modes 0,1,2] [--seeds 1]

RTDIR is a roundtrip.py output folder: originals in RTDIR/*.cso, recompiled
shaders in RTDIR/re/*.cso. Each pair is run by cs_runner.exe for every mode/seed;
the worst status wins. Writes RTDIR/functional.json and prints a summary.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, "D:/repos/task-board/clients/python")
try:
    from taskboard import Task
except Exception:  # TaskBoard is optional
    Task = None

HERE = pathlib.Path(__file__).resolve().parent
RUNNER = HERE / "cs_runner" / "cs_runner.exe"
CORES, TIMEOUT = 2, 2  # per runner: logical CPUs (WARP uses every core it may), seconds
# timeout ranks low: it means a data-driven loop spun on random input (inconclusive), not a wrong result
RANK = {"timeout": 0, "exact": 1, "approx": 2, "nondeterministic": 3, "error": 4, "mismatch": 5}


def run(a, b, mode, seed):
    try:
        p = subprocess.run([str(RUNNER), str(a), str(b), "--mode", str(mode), "--seed", str(seed), "--cores", str(CORES)],
                           capture_output=True, text=True, timeout=TIMEOUT,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        return json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except Exception as e:  # crash, empty output
        return {"status": "error", "error": repr(e)}


def check(a, b, modes, seeds):
    worst = None
    for m in modes:
        for s in seeds:
            r = run(a, b, m, s)
            r["mode"], r["seed"] = m, s
            if worst is None or RANK.get(r["status"], 3) > RANK.get(worst["status"], 3):
                worst = r
            if RANK.get(worst["status"], 3) >= RANK["error"]:
                return worst  # already failed: skip the remaining modes
    return worst


def main():
    global TIMEOUT
    ap = argparse.ArgumentParser()
    ap.add_argument("rtdir")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=TIMEOUT, help="seconds per cs_runner run")
    ap.add_argument("--filter", default="")
    ap.add_argument("--modes", default="1,2,0")
    ap.add_argument("--seeds", default="1")
    a = ap.parse_args()
    TIMEOUT = a.timeout
    rt = pathlib.Path(a.rtdir)
    modes = [int(x) for x in a.modes.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    pairs = [(p, rt / "re" / p.name) for p in sorted(rt.glob("*.cso")) if a.filter in p.name and (rt / "re" / p.name).exists()]
    res = {}
    tb = Task("3dmigoto-functional", "3dmigoto CS functional check", group="3dmigoto", total=len(pairs),
              unit="shaders", control=False) if Task else None
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(check, x, y, modes, seeds): x.stem for x, y in pairs}
        for f in cf.as_completed(futs):
            res[futs[f]] = f.result()
            if tb:
                c = collections.Counter(r["status"] for r in res.values())
                tb.update(done=len(res), stats=dict(c), message=futs[f] + ": " + res[futs[f]]["status"])
    (rt / "functional.json").write_text(json.dumps(dict(sorted(res.items())), indent=1))
    c = collections.Counter(r["status"] for r in res.values())
    print(len(res), "pairs:", dict(c))
    if tb:
        tb.finish("%d pairs: %s" % (len(res), dict(c)), stats=dict(c))
    for n, r in sorted(res.items()):
        if r["status"] in ("mismatch", "error", "timeout"):
            print(" ", n, r)


if __name__ == "__main__":
    main()
