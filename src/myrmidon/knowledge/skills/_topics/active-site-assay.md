# Active-site assay

A request that names a structure, a focal site and a process question is a whole study,
an active-site assay: an inhibitor in its pocket, an acid–base dyad, a metal with its
cofactor and substrate. Carry it from the deposit to the report without asking for an
engine setting.

## Read the request

| The researcher gave | It is |
|---|---|
| a structure (a deposit id or a file); the focal site in residue labels, ligand ids, a metal, a cofactor | the system and the centre of the region; resolved by the manifest, never renumbered by hand |
| the process question | the hypothesis, the motifs and the primary observable |
| chemical-state variants (a protonation, a tautomer, a metal, a redox or spin state) | the arms of the comparison; a state stated or declared as a variant is never asked again |
| conditions; a compute ceiling | the stages' temperature and pressure, locked in their words; the mandate's ceiling |

- What they gave binds. What they did not give (functional, pseudopotentials, cutoff,
  padding, thermostats, lengths, output intervals) is yours, from the method and protocol
  defaults (`catalog_lookup`, `protocol_preview`), each a `decision_record` with its source.
  Never a question about an engine setting.
- One question, only where a protonation, tautomer, redox or spin state of the focal site
  is unstated and reads two ways: `lookup` and the deposit's contacts around the group
  first, then ask that one state, with those contacts, and end the turn. A state the
  evidence settles is a recorded decision, not a question.

## From motifs to the region

`skill_lookup(topic="pocket-and-process-metrics")` holds the motif table: what each motif
needs inside the region and the coordinate that follows it. Name the pocket's motifs from
the focal site and the question; most pockets have several, in one region.

| Rule | Is |
|---|---|
| cut | only a saturated carbon–carbon bond of a side chain or a linker, declared: `skill_lookup(topic="covalent-qmmm-boundary")` |
| charge | the integer sum of the stated states of what the region holds; the multiplicity stated with it |
| MM remainder | reported per cut residue; never redistributed, never rounded into the region |
| size | the smallest region that holds every motif of the question whole and fits the ceiling |
| holds | every group whose own bonds the question asks about, on both sides of a contact; a charge the researcher states for a ligand is that molecule's, never the region's |

- Price the candidates first (`protocol_preview`; `stage_prepare` on the first coupled stage
  for the partition): a larger region pays in sampled time. Record the trade-off, and what
  stays classical, as one `modeling` decision.
- A motif the ceiling cannot hold whole is said to the researcher with its price, not cut.

## Sequence and lengths

1. Classical conditioning (`skill_lookup skill=classical-md`), every variant from the same
   curated structure, differing only in the stated state.
2. Coupled conditioning per arm: quench, the energy-conservation check, heating, then
   equilibration with the QM atoms on their own thermostat. Production starts only on
   evidence the QM subsystem is thermalised (`stage_inspect`: `qm_temperature`, findings).
3. Production, writing what the declared observables read, at the interval their fastest
   coordinate needs.

- Lengths come from what the ceiling prices (`protocol_preview`), not from habit: what
  remains after conditioning, divided equally among the arms and starts.
- Reserve the controls first, every arm of every matched start with its conditioning; an
  optional follow-up is priced from what is left.
- Before `mandate_write`, the estimate `protocol_write` states is at or under the ceiling:
  shorten the coupled stages, production last, until it is.
- A coupled price marked unmeasured is a guess. Once approved, walk to the first coupled
  stage only (`stage_run` with `through=<the quench>`): collecting it measures the step.
  Then give the coupled equilibration and both productions the lengths the ceiling now
  holds (`protocol_write`, an unlocked length under the standing approval) and walk on to
  the coupled equilibration, never past it in the same call.
- Production is submitted only after `stage_inspect` shows the QM subsystem at its target
  temperature; where it is not, extend the equilibration first.

## The comparison, before production

State it in `protocol_write` `comparisons` before production; once a run of it is submitted
it stands as written.

| Study | Arms | Matched starts |
|---|---|---|
| chemical-state variants | one arm per variant | each start a configuration every arm is run from; `independent_conformer` only where separately prepared |
| one state, coupled against its classical baseline | the coupled production and the classical production | one start both continue from, `shared_start` |

- With it: the hypothesis, the strongest competing explanation, the primary observable,
  the reacting atoms as `roles` where a hydrogen or an attack is followed, and the
  follow-ups allowed, each with its trigger. One at most is taken:
  record the decision (`decision_record`), then add its start naming that `followup`.
- Both arms of a start continue from one recorded stage (`starts_from`); conditioning that
  only one arm has after that stage is named in the competing explanation.
- Every observable the question names is declared once per arm, `<observable>_<arm>_<start>`
  over that arm's stage, on the same atoms; `observable` is that stem.
- No key but these and `meaningful_effect` (`contrast`, `roles` and `meaningful_effect`
  may be left out); for one state, coupled against its classical baseline:

  ```json
  {"pocket_geometry": {
    "hypothesis": "the coupled region holds the donor nearer the acceptor than the force field does",
    "competing_explanation": "the two runs differ by thermal noise from one shared start",
    "observable": "donor_acceptor_distance",
    "arms": ["coupled", "classical"],
    "contrast": "coupled_minus_classical",
    "matched_starts": [{"id": "equilibrated", "independence": "shared_start",
                        "stages": {"coupled": "qmmm_production", "classical": "md_production"}}],
    "allowed_followups": [{"id": "second_conformer",
                           "trigger": "the contrast exceeds the spread within either run"}],
    "roles": {"kind": "proton_transfer", "donor": {"of": "protein", "residue": "A:57", "name": "NE2"},
              "acceptor": {"of": "ligand", "name": "O1"}}}}
  ```
- A claim's own words (`kind`, `scope`, `next_test`) belong to the `study_report` claims,
  not here.
- One paired or shared start supports `under_sampled`, never `supported`: the spread
  between conformers is not sampled, and velocity seeds sample thermal noise alone.

## Measure

Per motif, the coordinate the metrics topic names, on every arm and start: same atoms, fit
and window.

- `observable_measure` wherever it offers the quantity, named in the protocol as
  `<observable>_<arm>_<start>`.
- Otherwise `script_run` with `myrmidon_study.metrics`, each number through
  `record_measurement` under that same name, with its stage. `metrics.paired_contrasts`
  gives the per-start contrasts, and no across-start interval the starts do not support.
- Polarisation of a charged ligand or region: bond lengths and bond-length alternation
  along the path that carries the charge, not the dipole, which depends on its origin.
- A hydrogen bond or proton relay: the sampled occupancy in the donor–acceptor distance and
  the proton-sharing coordinate (`metrics.occupancy_2d`; `metrics.proton_sharing_summary`
  for side fractions and recrossings). A short unbiased run gives an occupancy: never a
  free-energy surface, never a barrier.

## Three figures and a view

Each is saved with `save_figure(fig, name, evidence={...})`, naming its measurements, run,
frames and sources, so it carries its evidence file.

| Figure | Shows |
|---|---|
| primary comparison | the primary observable per arm for each start, with its spread; arms labelled, starts paired |
| process landscape | the sampled occupancy of the motif's coordinate pair, one panel per arm on shared axes; an angle between two directions binned by its cosine (`y_is_polar_angle_deg`); empty bins masked, not coloured |
| polarisation and coordination | the bond-length reporter or the shell's geometry across arms |

- Physical units on every axis; arms and variants in a legend, by the protocol's names;
  fonts readable at the size shown; `constrained_layout`, so no text overlaps or is
  clipped; one message per panel.
- One pocket view of the region and the focal contacts (`viz_open`) where the machine has a
  renderer; where the tool is not offered, skip it and record the reason.

## Report

- `study_report` comes after the figures are saved: an assay with no figure is unfinished.
- `study_report` `claims`: each with its `comparison`, `kind` (the designed contrast is
  `primary`; anything noticed along the way `exploratory`), `scope`,
  `competing_explanation` and `next_test`.
- The `results` narrative is a few sentences in physical units: the answer, the contrast
  start by start, what remains under-sampled. Engine health stays in the `stages` section,
  where the harness writes the instrument's numbers: the answer does not repeat them.
- Say what the sampled time lets one conclude and what it does not: a geometry or an
  occupancy over the window sampled, in the states simulated; no population at a pH, no
  rate, no barrier, no affinity.
- What an independent reviewer holds the proposal and the report to:
  `skill_lookup(topic="study-review")`.
