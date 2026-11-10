# Recorded ligand parametrisation

The JZ4 ligand of the 3HTB excerpt as `structure_select` writes it, given hydrogens and
AM1-BCC charges on a login node: Open Babel 3.2.1 and acpype 2023.10.27 (AmberTools).

| file | command |
|---|---|
| `jz4_obabel_h.pdb` | `obabel JZ4_input.pdb -O JZ4_h.pdb -h` |
| `jz4_acpype.out` | `acpype -i JZ4_h.pdb -b JZ4 -c bcc -a gaff2 -n 0 -o gmx` (stdout) |
| `jz4_gaff2_bcc.itp`, `jz4_GMX.gro`, `jz4_GMX.top`, `posre_jz4.itp`, `jz4_sqm.out` | what that run wrote in `JZ4.acpype/` (`JZ4_GMX.itp`, `JZ4_GMX.gro`, `JZ4_GMX.top`, `posre_JZ4.itp`, `sqm.out`) |
