# Recorded Slurm output

What the scheduler of a Slurm cluster answered, on its login node, for a short job submitted
to a devel partition and for finished jobs (a uid in a cancellation made neutral).

| file | command |
|---|---|
| `sbatch_submitted.txt` | `sbatch ... --wrap "sleep 100"` (stdout) |
| `squeue_pending.txt`, `squeue_running.txt` | `squeue -j <id> -h -o %T` while the job waited and ran |
| `squeue_unknown_job.txt` | the same for a job that has ended (stderr; exit 1) |
| `sacct_completed.txt`, `sacct_failed.txt`, `sacct_timeout.txt`, `sacct_cancelled.txt` | `sacct -j <id> -n -X -P -o State,ExitCode` |
| `sacct_usage.txt` | `sacct -j <id> -n -X -P -o AllocNodes,AllocCPUS,ElapsedRaw` |
| `sinfo_partitions.txt`, `scontrol_partitions.txt` | the partitions as `sinfo` and `scontrol show partition` state them |
