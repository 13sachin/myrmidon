---
name: qm-region-thermalisation
metadata:
  myrmidon-kind: method
  myrmidon-question: "Has the QM region reached the target temperature after heating?"
  myrmidon-uses: ""
---
# QM-region thermalisation after heating

## What the question is

Heating ramps the whole system towards the target temperature. The QM region holds few of its
atoms, so a thermostat acting on the whole system can hold the overall temperature at the
target while the QM atoms stay colder or hotter than it. The constant-temperature coupled stage
after heating (`equilibrate_qmmm` in the shipped protocols) runs the QM atoms on a thermostat
of their own (CPMD's `NOSE IONS LOCAL`) to bring them to the target before production. Whether
they got there is the lead's judgement, made from the measurements below; no code decides it.

## What to read

`stage_inspect` on a constant-temperature coupled stage states these facts (the report's stage
headline states the same). Each `t_*_tail_*` fact is read from one log, the one `tail_log`
names, over the closing `tail_fraction` that the facts state, the engine's own fixed fraction.

Where the study's approved criterion for the QM temperature states a `tail_fraction`,
`stage_inspect` also states `over_requested_window`: T(QM) over that closing fraction of the
run with every segment joined, a step a continuation ran again counted once. It gives the
fraction, the values held and used, the first and last time, the mean, SD, standard error,
effective samples and drift with their units, the run, the log it was read from and how many
segments that log joins. A claim's controls in the report state, for the nearest earlier
stage of the arm's regime at a held temperature, this window's values as the latest
inspection of the run that arm continued from recorded them.

The two results cover the same steps only when the fractions are equal and the run is one
segment (`segments` 1, `log` the same file as `tail_log`); their values are then the same.
For a run of several segments the `t_*_tail_*` facts cover the closing fraction of the last
segment's log alone, so with an equal fraction the two means can still differ: they describe
different parts of the run. Where the fractions differ, so do the windows.

| Fact | What it tells you |
|---|---|
| `t_qm_tail_mean` | where T(QM) sits once the stage has run most of its length |
| `t_qm_equipartition_sd` | the standard deviation of the instantaneous kinetic temperature of n QM atoms in the canonical ensemble at that mean, T·√(2/(3n−3)): the natural unit for any deviation of T(QM) |
| `t_qm_tail_sd` | the fluctuation T(QM) shows over the tail; compare it with `t_qm_equipartition_sd` |
| `t_qm_tail_statistical_inefficiency`, `t_qm_tail_se` | the tail's values per uncorrelated sample, and the standard error of the tail mean counting it; the tail's effective samples are its values divided by the inefficiency |
| `t_qm_tail_drift` | the slope of T(QM) over the tail; times the tail's span it is the change across the tail |
| `t_mm_tail_mean` | the bath: whether the MM atoms hold the target |

The equipartition standard deviation scales as 1/√n: the same deviation in kelvin is large for a
big QM region and small for a few atoms, so read a deviation in units of it, never in kelvin
alone. It is stated at the tail mean; at the target it is that value times target / tail mean.

## Reading the deviation

Take d = `t_qm_tail_mean` − target, and state it two ways:

- **d / σ_eq** (σ_eq at the target): how far T(QM) sits from the target relative to its own
  canonical fluctuation. This ratio means the same for any size of QM region.
- **d / SE** (`t_qm_tail_se`): whether the run resolves the deviation at all. With few
  effective samples the standard error is itself uncertain, so a ratio near one decides
  nothing.

Then read the drift's change across the tail against σ_eq, `t_qm_tail_sd` against σ_eq, and
`t_mm_tail_mean` against the target. Contrasting readings:

| Reading | What it suggests |
|---|---|
| d small against σ_eq, little change across the tail, T(MM) at the target | the QM region is consistent with the target |
| d large against σ_eq and SE, the drift carrying T(QM) towards the target | still relaxing: the stage was too short |
| d large against σ_eq and SE, no drift, T(MM) at the target | settled at another temperature: the QM atoms are not thermostatted on their own, or their coupling is too weak |
| T(MM) off the target as well | the whole system, not the QM region: read the thermostat settings and the heating first |
| d small against σ_eq but SE comparable to σ_eq | unresolved: too few effective samples to say |
| `t_qm_tail_sd` far above σ_eq | T(QM) still moves or jumps over the tail: look at the series (`observable_measure stage=<stage> property=qm_temperature`) before concluding |

How many σ_eq or SE count as "small" or "large" is judgement. Where the study's approved
criteria state a tolerance for the QM temperature, that tolerance decides, and the claim says
whether the stage met it; otherwise state d in both units and say how you judged it.

## Actions

| When | Act |
|---|---|
| consistent with the target | proceed: `stage_run stage=<production>` |
| still relaxing, or unresolved | extend the stage: `stage_run stage=<stage> continue_run=true extend_ps=<ps>`, or, once the pace per step is measured, a longer unlocked length with `protocol_write` |
| settled off the target with no thermostat local to the QM atoms | change the thermostat: `protocol_write` the stage with the QM atoms on their own chain, then run it again |
| settled off the target under a local thermostat, or T(MM) off too | read the `troubleshooting` skill before spending again |
| a fix would change the QM region or the model chemistry, or pass the ceiling | leave it to the researcher: end your turn without acting and state why |

A locked length or thermostat stays as locked; changing it is a mandate revision.

## Sources and confidence

Sourced: the canonical-ensemble fluctuation of the kinetic temperature of N_f degrees of
freedom, σ_T / T = √(2/N_f) (standard statistical mechanics). A QM region's centre of mass is
not fixed, so its N_f is about 3n; σ_eq takes 3n − 3, which differs only for a few atoms.
Also sourced: the statistical inefficiency and the standard error of a correlated mean as the
shared series reducer computes them. Judgement: every reading of
"small", "large" and "far", the contrasting cases, and the actions. The QM region exchanges
energy with the MM atoms through the coupling, so its degrees of freedom are not strictly
those of an isolated n-atom system: read σ_eq as the scale of the fluctuation, not an exact
bound.
