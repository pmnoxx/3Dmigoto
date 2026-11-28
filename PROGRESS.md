# 3dmigoto decompiler: progress

Goal: IXION CSOs (`tmp/tasks/ixion_renodx/decompiled`, 3558 shaders: ps_4_0, ps_5_0, cs_5_0 (537)) decompile
and recompile to working .cso. Tools in `HLSLDecompiler/tests/`: `roundtrip.py` (decompile + fxc),
`functional.py` + `cs_runner/` (run original vs recompiled CS on WARP, compare UAVs).

## Bug hunt and open work (2026-11-28)

- Fixed: the legacy `gather4_po` always emitted `.Gather`, so Green/Blue/Alpha with a programmable offset read the red channel. It now uses `GatherMethod`, like `gather4`. Test: `gather_po_chan`.
- New `misc_ops` test, already passing: raw buffer Load2/Load3/Store3/Store4, groupshared memory and a barrier, sincos, f16 conversions, round_ne/ni/pi/z, rcp/rsq/exp/log, loop with break/continue, switch with shared cases.
- 23 of the 25 unit tests are exact with stripped and with reflected inputs. Two tests fail on purpose and mark the open work below.

### Known bugs (low priority)

IXION uses neither of these: all 3,558 of its shaders decompile, and both bugs make the decompiler stop with an error. Fix them only if a game needs them. Games rarely use doubles because they are slow.

- **`msad` (opcode 213) is not decoded.** `msad4` therefore fails with "unsupported opcode 213" ([decode.cpp](BinaryDecompiler/decode.cpp), `case OPCODE_MSAD` falls into `default`). Test: `msad`.
  - The decoder needs the generic 4-operand form.
  - The emitter needs an exact per-lane HLSL form. fxc expands `msad4` into bfi/ushr plus `msad`, so a single `msad` lane has no direct HLSL intrinsic. It must be written as an exact equivalent: a sum of per-byte `abs` differences that skips reference bytes equal to 0, plus the accumulator.
- **Double ops are not decompiled.** The run stops at "Unknown statement: ftod". Missing: ftod, dtof, dadd, dmul, dmax, dmin, deq, dlt, dge, dmovc, and probably dmov, dne, ddiv, drcp, dfma. Doubles span two 32-bit lanes (xy, zw), so the emitter must pack them with `asdouble(lo, hi)` and unpack them with `asuint(d, lo, hi)` on the uint temps. Test: `doubles`.
- Not re-run: the IXION sweep on the final build.

### Unsupported DXBC opcodes

**Opcode coverage: 88.7% decoded (205 of 231), 82.3% decoded and decompiled (190 of 231).**

- The 231 opcodes are the non-reserved opcodes in `tokens.h` plus the 16 D3D11.2 tiled-resource opcodes, which `tokens.h` lacks.
- "Decompiled" means the decompiler has a case for the opcode. Declarations count as decompiled once they are decoded, because the decompiler handles them by their text.
- This measures coverage only, not correctness.
- The script prints the `COVERAGE` line, so re-run it to refresh these numbers.

This list compares the opcode enum in `tokens.h` with the case labels in `decode.cpp` and `DecompileHLSL.cpp`. The script that builds it is [tests/unsupported_ops.py](HLSLDecompiler/tests/unsupported_ops.py), run as `python -I HLSLDecompiler/tests/unsupported_ops.py .`. Re-run it after adding an opcode. If a shader fails with "unsupported opcode N" (decoder) or "Unknown statement: X" (decompiler), look the opcode up here first.

- **Not decoded.** The decoder throws "unsupported opcode N".
  - `umad` (82): the decompiler already handles it, but decode.cpp has no case for it. FXC emits `imad` for unsigned multiply-add, so FXC output does not use `umad`. Shaders from other compilers might.
  - `call` (4): only `callc` is decoded. `call` appears with subroutines, for example `[call]` or interface code.
  - `msad` (213): test `msad`.
  - `dtoi` (214), `dtou` (215), `itod` (216), `utod` (217): double conversions.
  - `abort` (207), `debug_break` (208): debug-only.
  - `dcl_hs_join_phase_instance_count` (154): hull shaders.
  - **D3D11.2 tiled-resource opcodes (218–235).** These are missing from the `tokens.h` enum, so the script cannot list them. HLSL emits them for the `out uint status` overloads of Sample/Gather/Load and for `CheckAccessFullyMapped(status)`, which FXC accepts in cs_5_0 and ps_5_0. Verified: `tx.SampleLevel(smp, uv, 0, int2(0, 0), st)` fails with "unsupported opcode 228". The numbering follows `d3d11TokenizedProgramFormat.hpp`:
    - 219 gather4_feedback, 220 gather4_c_feedback, 221 gather4_po_feedback, 222 gather4_po_c_feedback
    - 223 ld_feedback, 224 ld_ms_feedback, 225 ld_uav_typed_feedback, 226 ld_raw_feedback, 227 ld_structured_feedback
    - 228 sample_l_feedback, 229 sample_c_lz_feedback
    - 230 sample_clamp_feedback, 231 sample_b_clamp_feedback, 232 sample_d_clamp_feedback, 233 sample_c_clamp_feedback (the `clamp` overloads. They use these opcodes even without status, with a `null` status dest. Verified: SampleGrad with clamp gives `sample_d_cl_s` and "unsupported opcode 232")
    - 234 check_access_fully_mapped
    - 218 and 235 are reserved.
    - To add them: extend the enum after `OPCODE_RESERVED_11_1`, then decode each like the op without feedback plus one extra status dest operand (the second operand). Emit the HLSL overload with an `out uint` status, and emit `CheckAccessFullyMapped`.
- **Decoded but no decompiler case.** These end in "Unknown statement" or produce no code.
  - Doubles: dadd(191), dmax(192), dmin(193), dmul(194), deq(195), dge(196), dlt(197), dne(198), dmov(199), dmovc(200), ftod(202), ddiv(210), dfma(211), drcp(212). Test: `doubles`.
  - Hull shader phases: hs_control_point_phase(114), hs_fork_phase(115), hs_join_phase(116), dcl_hs_fork_phase_instance_count(153).
  - `interface_call` (120): dynamic shader linkage.
  - `customdata` (53): this covers the immediate constant buffer (handled elsewhere) and comment or debug data blocks. Shown for completeness only.
- Limit: an opcode with a case label counts as supported. A wrong translation, as with `gather4_po` before its fix, only shows up in a unit test.

## Typed temps and texture ops (2026-11-28)

- Float temps are now `float4 rN` and int temps `uint4 rNu`. The split is per web of connected reads and writes, which removes most `asuint`/`asfloat` casts.
- Fixed:
  - reflected sint/unorm formats
  - `ld_structured` and `gather4` on int textures now produce int results
  - `sampleinfo` is decoded, and `samplepos` is typed
  - `Texture1D` is declared
  - `GatherCmp` uses the right channel and the reference value is read correctly
  - the `gather4_po`/`gather4_po_c` offset is read as `int2`
  - legacy text reads now pick the web from the lane they read, not from lane x (a reflected `outA[r0.w]` index was going through float `r0`)
- New unit tests: int_uav, ms_info, resinfo_dims, tex_offsets. All 21 unit tests match exactly with stripped and with reflected inputs.
- IXION, measured before the texture-op fixes: 3,558 recompiled, 268 byte-identical. On WARP, the 537 compute shaders gave 509 exact, 19 nondeterministic and 9 mismatch results. All 9 mismatches are counter shaders that are also nondeterministic in the original. The IXION run was not repeated on the final build.

## Append and consume buffers (2026-11-27)

- Counter-allocated stores and loads on `dcl_uav_structured` UAVs without an order-preserving counter now decompile to `AppendStructuredBuffer.Append(record)` and `ConsumeStructuredBuffer.Consume()`. 108 IXION compute shaders use `imm_atomic_alloc` or `imm_atomic_consume`. The new `append_consume` unit test and the other 12 unit tests all match exactly.
- The full IXION round trip recompiled all 3,558 shaders with matching signatures, 265 of them byte-identical (31 compute). WARP returned 505 exact, 22 nondeterministic, and 10 mismatch results across 537 compute shaders. See the [round trip](disassembly/ixion-append/results.json) and [WARP results](disassembly/ixion-append/functional.json).
- All 10 mismatches are counter shaders where the original shader also changed between its own runs. `0xCB631DED`, for example, writes 16 bytes at `32*i+1872` in `u0` while other threads read overlapping words. With a 1×1×1 dispatch, all 10 matched exactly in modes 0, 1 and 2.

## FXC arithmetic rounding (2026-11-27)

- FXC reassociated a consecutive pair of additions in two IXION tone-mapping shaders, moving the half-texel adjustment across the rounding boundary. Adjacent dependent adds with an immediate second operand now preserve the second result with a local `precise` value. DXBC MADs emit the HLSL `mad` intrinsic so a precise consumer preserves the original operation. Both shaders match exactly under default FXC settings. See the [DXBC listings and controls](notes/re_index.md).
- When a mismatch appears, the WARP runner compares up to eight executions of the original shader. It tracks variance at the disputed UAV words and reports the number of differences that persisted. A change at a different word does not erase a persistent difference.
- All 12 unit shaders match exactly with stripped and retained reflection. The atomics fixture now assigns separate output and exchange locations to the threads in the default three-dimensional dispatch. A capture of `0xE69B4BBD` verified that a positional difference in the default dispatch came from the order of its counter-allocated records.
- The full IXION sweep recompiled all 3,558 shaders with matching input and output signatures. Of those, 263 were byte-identical. WARP reported 517 exact, one approximate, 11 nondeterministic, and eight mismatch results across 537 compute shaders. See the [round trip](disassembly/ixion-precise/results.json) and [WARP results](disassembly/ixion-precise/functional.json).
- Three cases with stable original controls in the sweep were intermittent on retest. At 3×2×2, each matched exactly in at least 19 of 24 runs. At 3×2×1, the two counter-consuming shaders matched in all 24 runs each, while the third had one nondeterministic result and 23 exact matches. See the [dispatch controls](disassembly/numeric-controls/final-dispatch-rechecks.json) and the [previous build controls](disassembly/numeric-controls/final-rechecks.json).

## Resource queries, input signatures, and compute follow-up (2026-11-27)

- Added decoder support for `bufinfo` and emitted buffer and typed UAV texture dimension queries. The reflected path now writes structured buffer words using the member's declared type. Corrected the atomics unit fixture by synchronizing between the shared-memory add and max.
- Preserved scalar integer TEXCOORD masks when the following input has a different component type. All 3,558 IXION shaders recompile with matching input and output signatures.
- Immediate constant buffers now emit the decoded 32-bit words as `uint4` arrays. Direct and relative cbuffer references keep their own indices. Ordinary texture gathers select the channel encoded by the sampler, and typed UAV stores preserve repeated components. See the [instruction listings and WARP evidence](notes/re_index.md).
- The WARP runner initializes each sample of multisampled SRVs from separate upload data. All 14 previously blocked IXION pairs match exactly. A negative control forced the new multisample unit to read sample zero and produced 565 mismatched words.
- All 11 unit shaders match exactly both with and without input reflection. See the [stripped results](disassembly/unit-info/rt/functional.json) and [reflected results](disassembly/unit-info-reflect/rt/functional.json).
- The final IXION sweep recompiled 3,558 shaders, including 283 byte-identical pairs. The default 537-pair compute run returned 520 exact, one approximate, 12 mismatch, and four nondeterministic results. See the [round trip](disassembly/ixion-verified/results.json) and [WARP results](disassembly/ixion-verified/functional.json).
- The 16 mismatch and nondeterministic cases were retested across all three modes with one group and with the default dispatch. All 45 completed one-group runs were exact, and three timed out. The smaller dispatch skips coordinates that reproduce some discrepancies. See the [dispatch recheck](disassembly/ixion-verified/dispatch-recheck.json).
- SDK FXC `/Gis` removes the two stable tone-mapping mismatches in `0x1D15C861` and `0xF17C1B41` at the default dispatch in mode 0. For `0x1D15C861`, `/Od` also matches at a 2×1×1 dispatch and `/O3` reproduces the mismatch. See the [strict compiler controls](disassembly/numeric-controls/results.json).

## FXC register storage fix (2026-11-27)

- Optimized FXC turned a nonzero index into zero when its raw bits went through a float temp. DXBC regular and indexable temps now use `uint4` storage. Moves, selects, masks and integer operations keep raw words, and float operations reinterpret their inputs and results. See the [repro and DXBC listings](notes/re_index.md).
- The `typed_buffer_index` regression passes exactly on WARP. All eight unit shaders that decompile pass exactly, including `bits` after correcting the `firstbit_hi` and `firstbit_shi` index convention. `resinfo_switch` still stops at unsupported decoder opcode 121 (`bufinfo`).
- `cmd_Decompiler` builds in Release x64. The full IXION round trip covered 3,558 shaders. After the packed pixel-input change, all 38 shaders with packed inputs were rerun, including all 12 earlier compile failures. All 3,558 now recompile. Three pixel shaders still have input signature differences. See the [merged round-trip results](disassembly/ixion-uint/results-final.json).
- The IXION compute WARP sweep ran 537 pairs across the default input modes with eight workers and two logical CPUs per runner. It recorded 493 exact matches, including `0x0083FE08`, one approximate match, 23 mismatches, six nondeterministic results, and 14 cases that the runner skipped because it does not support multisampled texture inputs. See the [WARP results](disassembly/ixion-uint/functional.json).

## Earlier baseline (2026-11-27)

- CS: 537/537 recompile, 14 byte-identical.
- PS: 3021; last run had 12 compile_fail (X3018, X3000) and 3 signature_diff. Re-run is pending after the
  int-op change.
- Fixed: shift, countbits, firstbit*, bfrev, umad, ult/uge and utof now go through `TranslateIntOp`. The old
  path wrote `(uint2)r0.xy << 1`. fxc compiles `(uint)float` as ftou, which turns negative ints into 0
  (0x0083FE08 read the wrong texels). The ops now read the value through `(uint2)((int2)r0.xy)`.

## Note: CPU load of the functional check

- Each `cs_runner.exe` runs ONE pair, in one mode and with one seed. It is not running all tests.
- WARP spreads every dispatch over all logical cores (32 on this machine; 11-16 threads and 6-12 cores per
  runner). So even 3 parallel jobs drove the CPU to 98%.
- Many game CS loop over counts read from buffers or cbuffers, e.g. `while (i < asint(cb1[2].w) - 1)` with a
  uint compare. With random input data those loops can run for ~1e9 iterations, and a single run can take
  more than 60 s.
- Mitigation: `cs_runner --cores N` (default 2) pins the process to N logical CPUs with
  SetProcessAffinityMask. functional.py passes `--cores 2`, defaults to `--jobs 8` (16 of 32 logical CPUs,
  OK'd by the user), uses a 2 s timeout (`--timeout S` to re-run the timeouts longer) and starts runners at
  BELOW_NORMAL priority.
- A normal cs_runner run takes about 0.04 s. Slow runs are mode 0 on shaders with data-driven loops, where
  float bits used as counts (1.0f = 0x3f800000) give ~1e9 iterations. Modes now run in the order 1,2,0
  (mode 1 = small ints, so loops end). A timeout is inconclusive: it ranks lowest and does not stop the
  remaining modes. The timeout is 2 s (normal runs take about 0.04 s).
- Run time is dominated by the timeouts, not by normal shaders (under 1 s each). functional.py therefore stops
  a shader at its first error or mismatch.
- Possible next step: cap data-driven loop counts in the input data, e.g. keep cbuffer and structured-buffer
  ints small in mode 0. Do this only if timeouts hide real mismatches.
