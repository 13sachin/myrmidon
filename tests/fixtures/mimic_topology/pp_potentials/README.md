# Pseudopotential reader excerpts

Excerpts of installed CPMD potentials, never an engine-run library: each source's `&ATOM`
block unchanged; of `&POTENTIAL`, a Goedecker or analytic block whole, or a numeric table's
first 3 rows unchanged (every column) under its mesh count rewritten to 3. Bare and `.psp`
spellings are different source files (`sha256sum` of the installed files):

- `H_MT_BLYP` 74e4b939…, 4 columns; `H_MT_BLYP.psp` 07de97f0…, 2 columns
- `C_MT_BLYP` 3b05ece7…, 4 columns; `C_MT_BLYP.psp` 95ae0dc2…, 3 columns
- `N_MT_BLYP`, `N_MT_BLYP.psp` 1490c3e4… (identical); `O_MT_BLYP` 8b84374e…, `O_MT_BLYP.psp` 19daaa38…
- `Mg_MT_BLYP_SEMI.psp` 1abbf917…, Z=12 ZV=10, 3 columns
- `C_CAP_BLYP_KOMIN` 3bd5185d…, Z=6 ZV=1, Goedecker header 1
- `C_GIA_DUM_AN_BLYP` 5119afd2…, a von Barth-Car potential CPMD reads but Myrmidon does not
