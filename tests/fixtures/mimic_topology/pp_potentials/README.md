# Pseudopotential reader excerpts

Each file keeps, unchanged and in order, the `&ATOM`, `&INFO` and `&POTENTIAL` blocks of an
installed CPMD potential (each block from its opening line through its `&END`); the
`&WAVEFUNCTION` and `&ATDENS` blocks are dropped. Names are the exact source basenames; bare
and `.psp` variants are different source files. The excerpts exercise the library index only
(`engines/mimic/pp_library.py`) and must never be used in an engine calculation.

Command, per file, on the installed library:

```python
keep, on = [], False
for line in open(src, "rb").read().split(b"\n"):
    head = line.strip().upper()
    if head.startswith(b"&") and head.split()[0] in (b"&ATOM", b"&INFO", b"&POTENTIAL"):
        on = True
    if on:
        keep.append(line)
    if on and head.startswith(b"&END"):
        on = False
open(dst, "wb").write(b"\n".join(keep) + b"\n")
```

| Source basename | Complete source SHA-256 | What it holds |
|---|---|---|
| `H_MT_BLYP.psp` | `07de97f0ee95a85eea5a32a360bceba86e3856ec9152ff24aa3a6c468ccb8171` | Z=1 ZV=1, numeric, 511 rows, 2 potential columns |
| `H_MT_BLYP` | `74e4b9391246afa7c83aa151923b66ae7ee994aa0a9bc35551bf64ec9e314695` | Z=1 ZV=1, numeric, 4 potential columns |
| `C_MT_BLYP.psp` | `95ae0dc20d8d50bc69378c3d52ed70c5af6a3a0896408c080f9c64f09b703253` | Z=6 ZV=4, numeric, 615 rows, 3 columns |
| `C_MT_BLYP` | `3b05ece7f378eb487c389eb0f368c17215ad656b4c0e07f00c6d41cb7dca4b03` | Z=6 ZV=4, numeric, 4 columns |
| `Mg_MT_BLYP_SEMI.psp` | `1abbf9174754834519c54669f0442661608645dbdac76a545ed2bf0bb27d84d9` | Z=12 ZV=10, 3 columns, `&INFO` "Use with LMAX = P" |
| `C_CAP_BLYP_KOMIN` | `3bd5185dca7fe37b8ef9188d94b10fa737e818584c172e07c5a4f2809c1f9ffd` | Z=6 ZV=1, Goedecker header 1, two projector lines (the whole file) |
| `O_MT_BLYP` | `8b84374e9ffc481f12b5b2ed2ae1834e49da84ced316d7d8f8c887c0a028b992` | Z=8 ZV=6, `NUMERICAL MT`, a mesh line with a second number |
| `N_MT_BLYP`, `N_MT_BLYP.psp` | `1490c3e47c7a8281ade3002e305684cae0a6bf7009118b502bf00ae3285992ca` | identical files, Z=7 ZV=5 |
| `O_MT_BLYP.psp` | `19daaa38a42236576316a4fd883e4597c0f569f2aac36d57f4bedcc77c842f85` | Z=8 ZV=6, numeric |
| `C_GIA_DUM_AN_BLYP` | `5119afd2a953473217fdf57324adb48fe4064189462b58d2099d692122757cf7` | a von Barth-Car (`CAR`) potential |

CPMD's reading of these blocks is `src/recpnew_utils.mod.F90:197-366` at `72922c3`.
