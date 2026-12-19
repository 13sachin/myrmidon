`deposit.pdb` is a synthetic single-model carboxylate and retained water.
`glh.top` is a minimal simulated converter output, with the proton attached to
OE2 and two water hydrogens. It is an atom-order and connectivity fixture, not a
parameter set for dynamics. The replay derives GRO coordinates and reorder
indices from the PDB in the test. The oxygen names can exchange while the
physical deposited coordinates remain unchanged.

The `legacy_*` records use the original ledger fields, manifest seal and
explicit source-ordinal rebox map. The ledger contains an old submission and
collection without atom provenance. The rebox map retains ordinal 1 and
introduces a second atom. Its SHA-256 is recorded in the manifest; the manifest
seal is the SHA-256 of its canonical JSON payload with `digest` omitted.

The synthetic converter index gives `prot_sort` in output heavy-atom order.
For an opaque conversion, numbered `prot_sort_source_*` and `prot_sort_target_*`
groups describe unordered paired sets with complete coverage. The oxygen pair
has two possible bijections. The final coordinates and topology are identical
in the exact and opaque replays.

The range check reads the layout's existing `mapping` and `mapping_sha256`
reference. It expands ranges from the target entry using first source and
target ordinals, count, source/target strides and zero-based template offsets;
null source denotes creation, and exception pairs give individual target and
source ordinals. This is a compact test interchange contract for the new maps.
Expected water counts come from the captured `[ molecules ]` row, and the
zero-based replacement indices come from the captured genion log. Larger
solvent products repeat the captured water triples and remove the same two
copies. No engine is needed to derive either population.
