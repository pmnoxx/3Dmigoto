# 3DMigoto shader round trips

- [Progress and validation](PROGRESS.md)
- [FXC temporary register repro and DXBC evidence](notes/re_index.md)
- [Typed buffer index regression](HLSLDecompiler/tests/unit/typed_buffer_index.cs_5_0.hlsl)
- [Immediate constant words regression](HLSLDecompiler/tests/unit/constant_words.cs_5_0.hlsl)
- [Multisample load regression](HLSLDecompiler/tests/unit/multisample_load.cs_5_0.hlsl)
- [Consecutive add and MAD coverage](HLSLDecompiler/tests/unit/add_rounding.cs_5_0.hlsl)
- [Typed temp regressions](HLSLDecompiler/tests/unit/): negzero_cond, mixed_movc, int_tex_float, merge_webs, int_uav, ms_info, resinfo_dims, tex_offsets, gather_po_chan, misc_ops
- Known bugs, not used by IXION: msad, doubles (unit tests fail on purpose); full list of unsupported opcodes in PROGRESS.md. See [PROGRESS.md](PROGRESS.md)
