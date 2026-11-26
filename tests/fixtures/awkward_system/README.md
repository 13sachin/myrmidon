# One awkward system, prepared by every engine

`1kli_excerpt.pdb`: factor VIIa with benzamidine and calcium, cut from
`https://files.rcsb.org/download/1KLI.pdb`. It holds the `CRYST1` line; the `ATOM` records of
chain L residues 140 to 144; a `TER`; the `ATOM` records of chain H residues 182 to 195, where
`GLY 184A` precedes `TYR 184` and `SER 188A` precedes `LYS 188`; a `TER`; the `HETATM` records
of `CA H 900` and `BEN H 300`; `END`. Every record is the deposit's line unchanged (no altloc
in the rows kept). Cut with:

```python
rows = open("1KLI.pdb").read().splitlines()
num = lambda l: int(l[22:26])
keep = [l for l in rows if l.startswith("CRYST1")]
L = [l for l in rows if l.startswith("ATOM") and l[21] == "L" and 140 <= num(l) <= 144]
H = [l for l in rows if l.startswith("ATOM") and l[21] == "H" and 182 <= num(l) <= 195]
het = [l for l in rows if l.startswith("HETATM") and l[21] == "H"
       and l[17:20] in ("BEN", " CA") and num(l) in (300, 900)]
open("1kli_excerpt.pdb", "w").write("\n".join(keep + L + ["TER"] + H + ["TER"] + het + ["END"]) + "\n")
```

Two chains, insertion codes beside the plain number they precede, a repeated residue number,
an ion and a ligand. A new system feature, or an engine with a requirement of its own, adds
its case here (`tests/integration/test_real_mimic.py::test_every_engine_takes_the_awkward_system_through_every_tool`).
