# Lists DXBC opcodes from tokens.h that decode.cpp does not decode or DecompileHLSL.cpp has no case for.
# Usage (from the 3dmigoto root): python -I HLSLDecompiler/tests/unsupported_ops.py .
import re, sys
root = sys.argv[1]
rd = lambda p: open(root + p, encoding='utf-8', errors='replace').read()
tok = rd('/BinaryDecompiler/internal_includes/tokens.h')
a = tok.index('OPCODE_ADD,'); b = tok.index('NUM_OPCODES,', a)
body = re.sub(r'//[^\n]*', '', tok[a:b])
names, val, v = [], {}, 0
for e in body.split(','):
    e = e.strip()
    if not e: continue
    if '=' in e:
        n, x = e.split('='); n = n.strip(); v = int(x.strip(), 0)
    else:
        n = e
    val[n] = v; names.append(n); v += 1
dec = rd('/BinaryDecompiler/decode.cpp').split('\n')
cases = lambda lines: set(re.findall(r'case\s+(OPCODE_\w+)\s*:', '\n'.join(lines)))
decl = cases(dec[364:800]); ins = cases(dec[817:1165])
hl = set(re.findall(r'case\s+(OPCODE_\w+)\s*:', rd('/HLSLDecompiler/DecompileHLSL.cpp')))
ok = lambda n: not n.startswith('OPCODE_RESERVED')
fmt = lambda ns: ' '.join(f'{n[7:].lower()}({val[n]})' for n in ns)
print('NOT DECODED:', fmt(n for n in names if ok(n) and n not in decl and n not in ins))
print('DECODED, NO DECOMPILER CASE:', fmt(n for n in names if ok(n) and n in ins and n not in hl))
# D3D11.2 tiled-resource opcodes 219-234 are not in tokens.h; count them as missing.
tiled = 16
real = [n for n in names if ok(n)]
dec_n = sum(n in decl or n in ins for n in real)
full_n = sum(n in decl or (n in ins and n in hl) for n in real)
total = len(real) + tiled
print(f'COVERAGE: {total} opcodes, decoded {dec_n} ({100*dec_n/total:.1f}%), decoded+decompiled {full_n} ({100*full_n/total:.1f}%)')
