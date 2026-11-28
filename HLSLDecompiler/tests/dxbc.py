"""Minimal DXBC container reader used by the round-trip tests."""
import struct


def parse(data):
    assert data[:4] == b"DXBC", "not DXBC"
    count = struct.unpack_from("<I", data, 28)[0]
    secs = {}
    for i in range(count):
        off = struct.unpack_from("<I", data, 32 + 4 * i)[0]
        tag = data[off:off + 4].decode("ascii", "replace")
        size = struct.unpack_from("<I", data, off + 4)[0]
        secs[tag] = data[off + 8:off + 8 + size]
    return secs


def signature(blob, tag):
    """List of (name, index, sysval, comptype, register, mask, rwmask, stream)."""
    if blob is None:
        return []
    n = struct.unpack_from("<I", blob, 0)[0]
    big = tag.endswith("1")  # ISG1/OSG1 have stream + min precision fields
    esz = 32 if big else 24
    out = []
    for i in range(n):
        o = 8 + i * esz
        if big:
            stream, name_off, idx, sv, ct, reg = struct.unpack_from("<6I", blob, o)
            mask, rw = blob[o + 24], blob[o + 25]
        else:
            stream = 0
            name_off, idx, sv, ct, reg = struct.unpack_from("<5I", blob, o)
            mask, rw = blob[o + 20], blob[o + 21]
        end = blob.index(b"\0", name_off)
        out.append((blob[name_off:end].decode(), idx, sv, ct, reg, mask, rw, stream))
    return out


def sig_of(secs, kind):
    for tag in (kind + "GN", kind + "G1", kind + "G5"):
        if tag in secs:
            return signature(secs[tag], tag)
    return []


def compare_signatures(a, b):
    """Returns a description of the first signature mismatch, or '' if equivalent.

    Input read masks (rwmask) may legitimately differ: the compiler drops
    components the code does not read. Output write masks must match.
    """
    for kind in ("IS", "OS", "PC"):
        sa, sb = sig_of(a, kind), sig_of(b, kind)
        if len(sa) != len(sb):
            return f"{kind}GN count {len(sa)} vs {len(sb)}"
        for x, y in zip(sa, sb):
            xk, yk = list(x), list(y)
            if kind == "IS":
                xk[6] = yk[6] = 0
            if xk != yk:
                return f"{kind}GN {x} vs {y}"
    return ""


def code(secs):
    return secs.get("SHEX") or secs.get("SHDR")
