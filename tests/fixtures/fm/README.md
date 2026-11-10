
| file | command |
|---|---|
| `h5info_three_frames.txt` | `mimicpy h5info -i merged.h5` on a three-frame acetone dataset collected by a real run (MiMiCPy 0.3.0) |
| `fmcheck_aligned.txt` | `mimicpy fmcheck ... -fmdata merged.h5 -trr merged.trr -b 0 -e 3` on that dataset: index-aligned |
| `fm_production_mdp.stderr` | `mimicpy fm -top acetone_equilibrated.top -coords acetone_equilibrated.gro -fmdata ref.h5 -trr traj.trr -ndx index.ndx -sele sele.dat -fi fminput.dat -mdp mimic_fm.mdp -gmx gmx -n_processes 1 -dresp` (MiMiCPy 0.3.0) given the coupled run's mdp (`../acetone/mimic_fm.mdp`) for its classical rerun: it stops before reading the dataset, exit 1; paths made neutral |
