"""Decompile a directory of .cso shaders with cmd_Decompiler and compile them back.

For every <name>.cso in SRC the shader is copied into OUT, decompiled to
<name>.hlsl and compiled again with `cmd_Decompiler -C --compare`, which
reports compile errors and which DXBC sections differ from the original.

Usage: python -I roundtrip.py SRC OUT [--jobs N] [--filter SUBSTR] [--exe PATH]
Writes OUT/results.json and prints a summary grouped by first error.
"""
import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dxbc  # noqa: E402

DEFAULT_EXE = HERE.parent.parent / "builds" / "x64" / "Release" / "cmd_Decompiler.exe"


def run(exe, args, cwd):
    p = subprocess.run([str(exe)] + args, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=300)
    return p.returncode, p.stdout + p.stderr


def classify(out_dir, name, exe):
    cso = name + ".cso"
    hlsl = name + ".hlsl"
    res = {"name": name}
    hp = out_dir / hlsl
    if hp.exists():
        hp.unlink()
    rc, log = run(exe, ["-D", cso], out_dir)
    if not hp.exists():
        res["status"] = "decompile_fail"
        res["error"] = (log.strip().splitlines() or ["?"])[-1]
        return res
    text = hp.read_text(errors="replace")
    manual = re.findall(r"// Needs manual fix for instruction:\n// (.*)", text)
    if manual:
        res["manual"] = manual
    re_dir = out_dir / "re"
    shutil.copyfile(hp, re_dir / hlsl)
    recso = re_dir / cso
    if recso.exists():
        recso.unlink()
    rc, log = run(exe, ["-C", hlsl], re_dir)
    errs = [l for l in log.splitlines() if ": error " in l]
    if not recso.exists():
        res["status"] = "compile_fail"
        first = errs[0] if errs else "?"
        res["error"] = re.sub(r"^.*?\.hlsl\(\d+,\d+(-\d+)?\): ", "", first)
        return res
    a = dxbc.parse(( out_dir / cso).read_bytes())
    b = dxbc.parse(recso.read_bytes())
    sig = dxbc.compare_signatures(a, b)
    if sig:
        res["status"] = "signature_diff"
        res["error"] = sig
    elif dxbc.code(a) != dxbc.code(b):
        res["status"] = "bytecode_diff"
    else:
        res["status"] = "identical"
    if manual and res["status"] != "compile_fail":
        res["status"] = "manual_fix"
        res["error"] = manual[0]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--filter", default="")
    ap.add_argument("--exe", default=str(DEFAULT_EXE))
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    (out / "re").mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in src.glob("*.cso") if a.filter in p.name)
    for n in names:
        shutil.copyfile(src / (n + ".cso"), out / (n + ".cso"))
    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(lambda n: classify(out, n, a.exe), names))
    (out / "results.json").write_text(json.dumps(results, indent=1))
    by_status = collections.Counter(r["status"] for r in results)
    print("total", len(results), dict(by_status))
    errs = collections.Counter()
    for r in results:
        if "error" in r:
            e = re.sub(r"\b[rvoxuigtbs]\d+\b", "#", r["error"])
            e = re.sub(r"0x[0-9A-Fa-f]+|\b\d+\b", "N", e)
            errs[(r["status"], e[:140])] += 1
    for (st, e), c in errs.most_common(40):
        print(f"{c:5d} {st:15s} {e}")
    return 0 if by_status.get("compile_fail", 0) + by_status.get("decompile_fail", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
