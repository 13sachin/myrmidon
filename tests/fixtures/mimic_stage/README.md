# A coupled QM/MM stage as the harness compiled and ran it

Benzamidinium (residue `BEN`, the QM region) in water, 1954 atoms: the production stage of a
study run on real engines (GROMACS 2021.6 `gmx_mpi_d` with `integrator = mimic`, CPMD through
MiMiC), its files written by Myrmidon at commit `da1dd241b5b6ba0861b138e712dddcf4b8f86d24`.
Each file is copied byte for byte from the stage's directory.

| file | what wrote it | sha256 |
|---|---|---|
| `production.tpr` | `gmx grompp` of the stage, the run input of the coupled run | `a96593d41608e0b7d4316c79b88345e28caf7c656cf30aff9a233050f85a2736` |
| `production.pp.top` | the same `gmx grompp -pp`: the topology as it read it | `72e7e9ac8e8d6b42beda9cfd857a9f15107b8b05f2a10ccbb880a86cb77b8085` |
| `01_production/production.trr` | `gmx mdrun` of the run's first segment: 3 frames | `3dddffe52ecfda4ac2745a0893b858c52b3f679a3388c1ac1e1054cf4bf8696e` |

Read by MDAnalysis, the two topologies hold the same atoms in the same order, and differ in
what the coupled run input leaves out of the QM region:

| | `production.tpr` | `production.pp.top` (`topology_format="ITP"`) |
|---|---|---|
| `BEN` charge sum | 0.0 | +1.0 |
| `BEN` bonds / angles / dihedrals | 18 / 0 / 0 | 18 / 27 / 36 |
| bonds of the system | 1308 | 1308 |

The run input's record beside it (`production.tpr.myrmidon.json`, written by `stage_prepare`)
is not copied: it names the machine's absolute path of the structure the stage was compiled
on. A test writes the record's `preprocessed` entry with the harness's own sidecar writer.
