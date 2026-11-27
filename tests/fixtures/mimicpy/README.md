# Recorded mimicpy output

MiMiCPy's `prepqm`, run on a login node: what it printed (`.out`, `.err`), the CPMD input it
wrote (`.inp`) and its index (`.ndx`); the run directory is written `/run`. The cases
`act_table`, `ids_table` and `act_and_water_table` are `act`, `ids` and `act_and_water` run with
`-pp pp_info.dat` added, the `blyp_mt` preset's table as the harness writes it (H, C, N, O
files, the carbon cap, LMAX S/P/P/P); every other case ran without a table, so each species is
MiMiCPy's default `{El}_MT_BLYP.psp` with `LMAX=S` (`_BOUNDARY.psp` for a cap).

| files | command |
|---|---|
| `prepqm_sel_<case>.*` | `mimicpy prepqm -top topol.top -coords conf.gro -out cpmd.inp -ndx index.ndx -qma QMatoms -path /run -pad 0.4` on `../acetone/acetone_stageA_entry.gro` and `.top`, stdin the case's selection commands then `q`: `act` (`add resname is ACT`), `act_less_o1` (and `delete name is O1`), `ids` (`add id >= 1 and id <= 10`), `ids_less_4` (atoms 1-10 added piecewise, `delete id is 4`), `act_and_lig` (`add resname is LIG` after ACT), `no_is` (`add resname ACT`), `foo_then_act` (`add foo is 3` first), `within` (`add within 0.3 of resname ACT`), `lig` (`add resname is LIG`), `bad_comparison` (`add id => 3`), `open_bracket` (`add (id >= 1 and id <= 10`) |
| `prepqm_sel_act_bound.*`, `prepqm_sel_act_and_water.*` | the same command on `../acetone/acetone_equilibrated.gro` and `.top` (acetone in 506 waters): `add-bound resname is ACT`; `add resname is ACT` then `add resid is 2` |
| `prepqm_insertion_code.out`, `.err` | the same command, with `-ff` the GROMACS data directory and stdin `add id >= 3222 and id <= 3239` then `q`, on a solvated trypsin–benzamidine complex built by `system_build` from `https://files.rcsb.org/download/3PTB.pdb` (its topology's `[ atoms ]` residue column holds `184A`): exit 1, no file written; the install paths in the traceback are cut to the package's own (`mimicpy/topology/itp.py`, `bin/mimicpy`) |
| `prepqm_rejected_commands.*`, `prepqm_id_selection.*`, `prepqm_lys_side_chain.*`, `prepqm_empty_region.out`, `prepqm_acetone.*` | earlier captures of the same command; `.in` holds the stdin, `.system` the system |
