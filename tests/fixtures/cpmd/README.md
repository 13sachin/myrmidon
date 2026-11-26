# Recorded CPMD output

`fpe_notes.err`: the stderr of a coupled MiMiC annealing run (CPMD 4.3, 125 ranks' worth of
lines) that finished normally: each line is the Fortran runtime's note on the floating-point
flags raised at CPMD's STOP (`IEEE_UNDERFLOW_FLAG IEEE_DENORMAL`), as written.
