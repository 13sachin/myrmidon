# Recorded mimicpy output

MiMiCPy's `prepqm`, run on a login node: what it printed (`.out`, `.err`), the CPMD input it
wrote (`.inp`) and its index (`.ndx`); the run directory is written `/run`.

| files | command |
|---|---|
| `prepqm_sel_<case>.*` | `mimicpy prepqm -top topol.top -coords conf.gro -out cpmd.inp -ndx index.ndx -qma QMatoms -path /run -pad 0.4` on `../acetone/acetone_stageA_entry.gro` and `.top`, stdin the case's selection commands then `q`: `act` (`add resname is ACT`), `act_less_o1` (and `delete name is O1`), `ids` (`add id >= 1 and id <= 10`), `ids_less_4` (atoms 1-10 added piecewise, `delete id is 4`), `act_and_lig` (`add resname is LIG` after ACT), `no_is` (`add resname ACT`), `foo_then_act` (`add foo is 3` first), `within` (`add within 0.3 of resname ACT`), `lig` (`add resname is LIG`), `bad_comparison` (`add id => 3`), `open_bracket` (`add (id >= 1 and id <= 10`) |
| `prepqm_rejected_commands.*`, `prepqm_id_selection.*`, `prepqm_lys_side_chain.*`, `prepqm_empty_region.out`, `prepqm_acetone.*` | earlier captures of the same command; `.in` holds the stdin, `.system` the system |
