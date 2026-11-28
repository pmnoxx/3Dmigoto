"""Find which diff hunks between a good and a bad decompile break a compute shader.

    python -I bisect_hunks.py ORIG.cso GOOD.hlsl BAD.hlsl [--mode M] [--seed S]

Each hunk of BAD is applied alone on top of GOOD, compiled with cmd_Decompiler -C and
run against ORIG with cs_runner. Prints the hunks whose result is a mismatch.
"""
import argparse
import difflib
import json
import pathlib
import shutil
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
EXE = HERE.parent.parent / "builds" / "x64" / "Release" / "cmd_Decompiler.exe"
RUNNER = HERE / "cs_runner" / "cs_runner.exe"


def test(orig, lines, name, tmp, mode, seed):
    h = tmp / (name + ".hlsl")
    c = tmp / (name + ".cso")
    h.write_text("".join(lines))
    if c.exists():
        c.unlink()
    subprocess.run([str(EXE), "-C", h.name], cwd=tmp, capture_output=True)
    if not c.exists():
        return "compile_fail"
    try:
        p = subprocess.run([str(RUNNER), str(orig), str(c), "--mode", str(mode), "--seed", str(seed), "--cores", "2"],
                           capture_output=True, text=True, timeout=10, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        return json.loads(p.stdout.strip().splitlines()[-1])["status"]
    except subprocess.TimeoutExpired:
        return "timeout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig"); ap.add_argument("good"); ap.add_argument("bad")
    ap.add_argument("--mode", type=int, default=1); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    g = pathlib.Path(a.good).read_text(errors="replace").splitlines(True)
    b = pathlib.Path(a.bad).read_text(errors="replace").splitlines(True)
    name = pathlib.Path(a.orig).name[:-4]
    tmp = pathlib.Path(tempfile.mkdtemp())
    print("good:", test(a.orig, g, name, tmp, a.mode, a.seed), " bad:", test(a.orig, b, name, tmp, a.mode, a.seed))
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, g, b, autojunk=False).get_opcodes():
        if tag == "equal" or i1 == 0:
            continue
        st = test(a.orig, g[:i1] + b[j1:j2] + g[i2:], name, tmp, a.mode, a.seed)
        if st not in ("exact", "approx"):
            print("---", st, "line", i1 + 1)
            print("".join("- " + l for l in g[i1:i2]) + "".join("+ " + l for l in b[j1:j2]), end="")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
