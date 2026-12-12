# Recorded CPMD output

`fpe_notes.err`: the stderr of a coupled MiMiC annealing run (CPMD 4.3, 125 ranks' worth of
lines) that finished normally: each line is the Fortran runtime's note on the floating-point
flags raised at CPMD's STOP (`IEEE_UNDERFLOW_FLAG IEEE_DENORMAL`), as written.

`native_state.inp` and `native_state.TRAJECTORY`: recorded coupled BO ionic annealing input and complete all-system frames 1 and 11 (1528 atoms) of the solvated acetone system. Execution PATHS is replaced by `.` and informational INFO omitted; scientific sections and trajectory rows are unmodified. The corresponding compiled identity is `gromacs/dump_s_solvated.out`, captured with `gmx dump -s source.tpr`.

`native_state.tpr`: unchanged compiled input corresponding to native_state.inp and dump_s_solvated.out; SHA-256 a1e78bc397e44c260c49a8b58e3e9a3be5d49e8d416f06e7d260a4ee42cd0c86. Binary strings contain no private source pathname.
