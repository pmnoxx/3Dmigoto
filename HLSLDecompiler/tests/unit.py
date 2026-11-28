"""Unit compute shaders: compile tests/unit/*.hlsl, round-trip them, run the functional check.

    python -I unit.py OUT [--filter SUBSTR] [--jobs N]

Each unit/<name>.cs_5_0.hlsl (entry `main`) is compiled with the SDK fxc, reflection
stripped like the game CSOs (--reflect keeps it), into OUT/src/<name>.cs_5_0.cso, then roundtrip.py OUT/src -> OUT/rt and
functional.py OUT/rt run as usual. Exit code 1 when any shader fails.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = HERE.parent.parent / "builds" / "x64" / "Release" / "cmd_Decompiler.exe"
FXC = Path("C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/fxc.exe")
PY = [sys.executable, "-I"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--filter", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--reflect", action="store_true", help="keep reflection (game CSOs are stripped)")
    a = ap.parse_args()
    out = Path(a.out)
    src, rt = out / "src", out / "rt"
    shutil.rmtree(out, ignore_errors=True)
    src.mkdir(parents=True)
    bad = []
    for h in sorted((HERE / "unit").glob("*.hlsl")):
        if a.filter not in h.name:
            continue
        cso = src / (h.stem + ".cso")
        cmd = [str(FXC), "/nologo", "/T", h.stem.split(".")[-1], "/E", "main", "/Fo", str(cso), str(h)]
        if not a.reflect:
            cmd.insert(1, "/Qstrip_reflect")
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if not (src / (h.stem + ".cso")).exists():
            bad.append(h.stem)
            print("COMPILE FAIL", h.name, (p.stdout + p.stderr)[-2000:])
    subprocess.run(PY + [str(HERE / "roundtrip.py"), str(src), str(rt), "--jobs", str(a.jobs)])
    rr = json.loads((rt / "results.json").read_text())
    rr = rr.values() if isinstance(rr, dict) else rr
    for r in rr:
        if r.get("status") not in ("identical", "bytecode_diff"):
            bad.append(r["name"])
            print("ROUNDTRIP", r["name"], r.get("status"), r.get("error", ""))
    subprocess.run(PY + [str(HERE / "functional.py"), str(rt), "--jobs", str(a.jobs)])
    for n, r in json.loads((rt / "functional.json").read_text()).items():
        if r["status"] not in ("exact", "approx"):
            bad.append(n)
    print("FAILED:" if bad else "ALL PASS", " ".join(sorted(set(bad))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
