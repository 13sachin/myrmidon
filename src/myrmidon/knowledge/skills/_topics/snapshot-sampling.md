# Snapshot sampling

`snapshot_select` picks starting configurations or reference frames from a stage's run or a
trajectory. Which frames, and how many, are the researcher's; their spacing is a sampling
claim the report states.

## Choosing frames

| Need | Field |
|---|---|
| indices the researcher named | `frames` (0-based) |
| evenly spaced frames | `n_frames` |
| the frame nearest an ionic temperature, second half of a coupled run | `target_temperature_k` |
| a time on the run's own clock | `time_ps` |
| an earlier run or one segment | `run` (`<stage>@<event>`), `segment` |
| one trajectory, the k-th frame the k-th index (a rerun's input) | `output: trajectory` |
| a pair displaced to target distances | `coords`, `pair`, `targets_a`, `rigid_group` |

- Frames are spread over the trajectory. Frames closer than the correlation time of the
  quantity in question are not independent: state their spacing beside any count.
- Displaced-structure generation is its own call; it does not choose frames.

## Coupled runs

- GEOMETRY and the .gro come from the same full native frame: coordinates and velocities.
  The recorded submitted input and run input (TPR) fix atom order and the orthorhombic cell;
  a sampled MM trajectory is not required.
- Raw coupled files: `engine="cpmd"`, `qm_trajectory`, and
  `inputs={"cpmd_input": "...", "tpr": "..."}`; `clock_file` for physical time, `energies`
  for temperature selection.

## Clocks

```text
fresh start, or a start that resets the accumulators  ──► the native step counter is the
                                                          segment's physical clock
preserved accumulators without proven clock history   ──► no time selection; index selection
                                                          still works, its time unavailable
time_ps                                               ──► the selected segment's clock, never
                                                          time accumulated across continuations
```

Unsupported cell dynamics, incomplete native rows or missing mapping evidence refuse
extraction.

## What a snapshot is

Ionic state only. It carries no electronic checkpoint, and it is not a claim that a later
stage uses the same Hamiltonian; its state record says what is preserved.
