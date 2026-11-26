# Recorded script output

`runtime_error.err`: what Python 3.11 wrote to stderr for `python analysis.py`, a script whose
one line is `raise RuntimeError("the input it reads is not there yet")` (exit 1); its directory
written `/run`.

`srun_attribute_error.err`: what a Python 3.11 analysis script run as a one-task `srun` job
wrote to stderr when it stopped on `AttributeError` (MDAnalysis has no `transform`): an
MDAnalysis warning, the traceback, then the launcher's own `srun: error: … Exited with exit
code 1`; paths, interpreter and host made neutral.
