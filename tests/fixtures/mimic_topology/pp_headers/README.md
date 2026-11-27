# Pseudopotential metadata excerpts

These are **non-runnable header excerpts**, not complete pseudopotentials. Each file
contains the unchanged first `&ATOM` through `&END` block, captured by splitting the
installed complete file into lines and retaining that inclusive range. No numeric data
is generated or edited. Names are the exact source basenames; bare and `.psp` variants
are separate files. They exercise metadata readers only and must never be used in an
engine calculation. The carbon cap has ZV=1; the Mg semicore file has ZV=10. Availability
and metadata do not establish a method cutoff or physical validation.

| Source basename | Complete source SHA-256 | Excerpt SHA-256 |
|---|---|---|
| `C_CAP_BLYP_KOMIN` | `3bd5185dca7fe37b8ef9188d94b10fa737e818584c172e07c5a4f2809c1f9ffd` | `4b69a8af281b367120199f81d68f0744027fc05f105baee4b292e306d693ccd6` |
| `Mg_MT_BLYP_SEMI.psp` | `1abbf9174754834519c54669f0442661608645dbdac76a545ed2bf0bb27d84d9` | `67255865cb219e5f847840270b5165fbbb5e18c00ef9ebb12faba57d63666b31` |
| `H_MT_BLYP` | `74e4b9391246afa7c83aa151923b66ae7ee994aa0a9bc35551bf64ec9e314695` | `b0d29eacd448dbe41b53134e7b4347068ecd1f14425a7481098d3cc4c9d30652` |
| `H_MT_BLYP.psp` | `07de97f0ee95a85eea5a32a360bceba86e3856ec9152ff24aa3a6c468ccb8171` | `0727aa281831f3bd782f7ce82009d6ac3c0855f357cd70b202b73a41b7751bbc` |
| `C_MT_BLYP` | `3b05ece7f378eb487c389eb0f368c17215ad656b4c0e07f00c6d41cb7dca4b03` | `61e60f53872c4e10c8ce3aed7b288c12a6240e8f791cebdcf5570569e2becec0` |
| `C_MT_BLYP.psp` | `95ae0dc20d8d50bc69378c3d52ed70c5af6a3a0896408c080f9c64f09b703253` | `d19c9a906ea30b7ed8629fa0125f8d782513edf1e867c0fcca11c63fa4b00318` |
| `N_MT_BLYP` | `1490c3e47c7a8281ade3002e305684cae0a6bf7009118b502bf00ae3285992ca` | `fe06ceedd82980cad1ae346d53357609a92e4c4a2ee2dc01bf993056781b16c7` |
| `N_MT_BLYP.psp` | `1490c3e47c7a8281ade3002e305684cae0a6bf7009118b502bf00ae3285992ca` | `fe06ceedd82980cad1ae346d53357609a92e4c4a2ee2dc01bf993056781b16c7` |
| `O_MT_BLYP` | `8b84374e9ffc481f12b5b2ed2ae1834e49da84ced316d7d8f8c887c0a028b992` | `58af561d5c30f3813d83a087a16cd9516c0d8ef82da920dada61a36a649fbd6c` |
| `O_MT_BLYP.psp` | `19daaa38a42236576316a4fd883e4597c0f569f2aac36d57f4bedcc77c842f85` | `424dc8aa4764e5ee2c101eaee78c183b6d17188c68219defae8c90f42afe9c7e` |

The bare `O_MT_BLYP` excerpt retains the installed header label
`TYPE = NORMCONSERVING NUMERICAL MT` verbatim. CPMD's `recpnew_utils.mod.F90`
reads the ATOM fields and selects the numerical potential reader from the POTENTIAL
section (the installed complete file starts that section with grid size 146).
The supported header label preserves this file's Z=8 and ZV=6 metadata; it does not
establish projector channels or a method recommendation.
