---
name: active-site-qmmm
metadata:
  myrmidon-kind: study
  myrmidon-question: "How do I design and report a QM/MM study?"
  myrmidon-uses: "pocket-and-process-metrics covalent-qmmm-boundary study-review"
---
# QM/MM study

A request that names a structure, the part of it whose electrons the question is about,
and a process question is a whole study, a QM/MM study of that region: an inhibitor in
its pocket, an acid–base dyad, a metal with its cofactor and substrate, a ligand and the
neighbours it touches, a molecule in its solvent. Carry it from the deposit to the report
without asking for an engine setting.

The study spec (`myrmidon spec new qmmm`, or `qmmm_comparison` for several arms) holds
each part of the study; the model fills what the researcher did not state, and the
researcher approves the filled spec:

| Part | Spec key | The model fills | The researcher approves |
|---|---|---|---|
| question | `aim` | a draft from the request | the question |
| system | `system` | what is kept, force field, water, box, ions, ligand parameters | the built system |
| QM region and method | `method` | the region's members, its cuts, charge and multiplicity, the method | the region and the method |
| focal site | `design.site`, `design.roles` | only where the question has a site: its metal, ligand and residues; the reacting atoms | the site |
| starting protocol | `sampling.protocol` | the published sequence that fits the system class | the sequence |
| protocol | `sampling`, `overrides` | stage lengths and engine keys adapted from that sequence | the lengths and keys |
| observables | `measure`, `design.primary` | definitions and the stages measured over | which measurement answers the question |
| arms and contrasts | `design` | one state, or the arms, the contrasts and the starts | the arms and each contrast |
| reasons | `reasons` | why each choice above was made | read beside each choice |
| criteria | `criteria` | proposed values | the set and each value |
| budget | `budget` | the estimate | the ceiling |

## Fill the spec

`sampling.protocol` names the published QM/MM sequence the study starts from, chosen from the
system class each states (`protocol_preview`); unstated, it is `qmmm_covalent_region`:

| The region | `sampling.protocol` |
|---|---|
| crosses covalent bonds of a biopolymer (side chains, a bound cofactor) | `qmmm_covalent_region` |
| a ligand, with any neighbours named whole and no bond cut | `qmmm_ligand_in_protein` |
| a solute in a classical solvent box | `qmmm_solvated_solute` |

- Its stages stay; lengths and engine keys are adapted by stage name (`sampling.coupled.stages`,
  `overrides`). A class none describes: the nearest, with where it differs in its reason.
- `method.region` names its members by label (`residues`, `ligands`, `waters`, `hetero`),
  `cuts` where a residue is cut, `charge` (the integer sum of the members' stated states, a
  ligand's net charge counted once) and `multiplicity`. A solute, ligand or cofactor alone is
  a region of that group, no residues, no cuts. Waters or neighbours the question needs are
  named members like any other, each priced in sampled time.
- `design.site` only where the question is about a site (a metal and its ligands, catalytic
  residues); `design.roles` where a transfer or an attack is followed. One state without a
  site states `design.state` and `design.primary`.
- `reasons: {<field path>: <prose>}`: one per choice the researcher did not state and per
  adaptation of the sequence (`method.region`, `sampling.protocol`, a stage length): what was
  chosen, from what evidence, what was given up. Each is shown beside its value at approval;
  reasons change neither the scientific digest nor what compiles.
- Several arms of a chemical-state comparison may state `design.contrasts`, a list in place
  of the design's own `contrast`, `hypothesis`, `competing_explanation`, `expected_sign`,
  `meaningful_effect` (never both): each entry a `<arm>_minus_<arm>` of two distinct arms with
  its own hypothesis and strongest competing explanation, and its sign and smallest effect
  where the hypothesis gives them. Every contrast is measured and the referee reads each; the
  study's result is read from the first, so the contrast the question asks about comes first.

## Read the request

| The researcher gave | It is |
|---|---|
| a structure (a deposit id or a file); the focal site in residue labels, ligand ids, a metal, a cofactor | the system and the centre of the region; resolved by the manifest, never renumbered by hand |
| the process question | the design that answers it (next section), the motifs and the primary observable |
| chemical states (a protonation, a tautomer, a metal, a redox or spin state) | one state to characterize, or the arms of a comparison; a state stated or declared as a variant is never asked again |
| conditions; a compute ceiling | the stages' temperature and pressure, locked in their words; the mandate's ceiling |

- What they gave binds. What they did not give (functional, pseudopotentials, cutoff,
  padding, thermostats, lengths, output intervals) is yours, from the method and protocol
  defaults (`catalog_lookup`, `protocol_preview`), each with its source under `reasons`.
  Never a question about an engine setting.
- One question, only where a protonation, tautomer, redox or spin state of the focal site
  is unstated and reads two ways: `lookup` and the deposit's contacts around the group
  first, then ask that one state, with those contacts, and end the turn. A state the
  evidence settles is a recorded decision, not a question.

## Choose the design

The question selects the evidence, before anything is priced. Record the choice as a
`protocol` decision (`decision_record`) and state it with `protocol_write` under
`workflow.design`, with `workflow.kind: qmmm`.

| The question asks | Design (`kind`) | Production it needs |
|---|---|---|
| what one state does: which atoms coordinate, where a proton sits, how a contact holds | `single_state` | coupled production of that state; no reference arm, no comparison |
| what a chemical state changes | `chemical_state_comparison` | one coupled production per state, from matched starts |
| what the coupled description changes against the force field | `classical_baseline_comparison` | a coupled and a classical production, from matched starts |
| a reaction pathway, a barrier, an activation free energy | none of these | nothing: say the gap (below) |

- Classical conditioning prepares a starting configuration for every design. It is not a
  classical production arm: only a force-field question pays for one.
- Several independent starts of one state characterize that state more broadly; they draw
  no comparison.
- A pathway needs a defined reaction coordinate and a path protocol; an activation free
  energy needs, with those, a sampling method suited to the coordinate, an estimator, and
  checks of convergence and uncertainty. An unbiased trajectory supplies none of them. Say
  which of these the request needs and that no validated workflow here provides it, name
  the narrower question the study can answer (the sampled geometry or proton sharing of
  the states), and end the turn: the researcher agrees to the narrower objective before it
  replaces theirs. Until then nothing is written to the protocol and nothing is booked.

## From motifs to the region

Where the region is a site of a biopolymer, `skill_lookup(topic="pocket-and-process-metrics")` holds the motif table: what each motif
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

1. Classical conditioning (`skill_lookup skill=classical-md`), every state from the same
   curated structure, differing only in the stated state.
2. Coupled conditioning per coupled production: quench, the energy-conservation check,
   heating, then equilibration with the QM atoms on their own thermostat.
3. The QM temperature, read after conditioning (`stage_inspect`: `qm_temperature`,
   findings). Production starts only on evidence the QM subsystem is thermalised; where it
   is not, extend the equilibration first.
4. Production, writing what the declared observables read, at the interval their fastest
   coordinate needs.

- Lengths come from what the ceiling prices (`protocol_preview`), not from habit: what
  remains after conditioning, divided equally among the productions the design needs.
- Reserve what the design owes first, with its conditioning: one state's production, or
  every arm of every matched start.
- Before `mandate_write`, the estimate `protocol_write` states is at or under the ceiling:
  shorten the coupled stages, production last, until it is.
- At setup, discover the guides that apply, record the design and submit its priced
  proposal for pre-spend review. The researcher signs the mandate. During a workflow the
  runner advances approved stages, collects their jobs and measures native observables.
  An operational stop can wake the assigned Operator. A change to the chemistry or
  ceiling is a researcher decision.
- A coupled price marked unmeasured is an estimate. Use the first collected coupled
  stage to check the measured pace against the approved production lengths and ceiling.
- At synthesis, read the execution digest for the achieved sampling, open findings and
  outstanding scripted deliverables. Record the measurements, their figures and a claim
  scoped to the sampled arms and windows. The independent referee reads that evidence.
- A follow-up is taken only where the result calls for it scientifically (a comparison's
  stated trigger; a single state's coverage too short for its primary observable), never
  to use up the ceiling. Price it from the measured pace before taking it, and record the
  decision with that price.

## The design, before approval

Use `protocol_write` to state `workflow.kind: qmmm` and the design below as
`workflow.design`, with the observables it binds, before `mandate_write`. The proposal
shows the resolved design beside the prices. Once a production run is submitted the
design stands as written.

- One state names its label, its coupled production stages and, per stage, the primary
  deliverable read over it:

  ```json
  {"kind": "single_state", "state": "metal_bound",
   "production": ["qmmm_production"],
   "primary": [{"stage": "qmmm_production", "deliverable": "metal_donor_distance"}]}
  ```
  A binding adds `quantity` (and its `unit`) where the deliverable holds several.
- A comparison design names a `workflow.design.comparisons` entry and binds each
  arm of each matched start to the deliverable that measures it on that stage. State
  `expected_sign` where the hypothesis gives the contrast a direction and
  `meaningful_effect` where a smallest effect matters; both stand with the design.

  ```json
  {"kind": "classical_baseline_comparison", "comparison": "pocket_geometry",
   "bindings": {"equilibrated": {
     "coupled": {"stage": "qmmm_production",
                 "deliverable": "donor_acceptor_distance_coupled_equilibrated"},
     "classical": {"stage": "md_production",
                   "deliverable": "donor_acceptor_distance_classical_equilibrated"}}},
   "expected_sign": "negative"}
  ```
- A binding names one declared deliverable on one stage: never a list in prose, never a
  stage of the other arm. A measurement a script records is bound by its name, stage and
  `quantity`. A different primary contrast is a design of its own.

The comparison a comparison design names:

| Design | Arms | Matched starts |
|---|---|---|
| `chemical_state_comparison` | one coupled arm per state | each start a configuration every arm is run from; `independent_conformer` only where separately prepared |
| `classical_baseline_comparison` | the coupled production and the classical production | one start both continue from, `shared_start` |

- With it: the hypothesis, the strongest competing explanation, the primary observable,
  the reacting atoms as `roles` where a hydrogen or an attack is followed, and the
  follow-ups allowed, each with its trigger. One at most is taken:
  record the decision (`decision_record`) with the follow-up ID as its subject, the
  declared trigger as its choice, and event references for both measured arms. Add its
  matched start naming that `followup`, bind the arms and end the synthesis turn.
  The runner checks the evidence and remaining budget before dispatch. Resume synthesis
  with the new measurements and the original evidence limits.
- Both arms of a start continue from one recorded stage (`starts_from`); conditioning that
  only one arm has after that stage is named in the competing explanation.
- Every observable the question names is declared once per arm, `<observable>_<arm>_<start>`
  over that arm's stage, on the same atoms; `observable` is that stem.
- No key but these and `meaningful_effect` (`contrast`, `roles` and `meaningful_effect`
  may be left out). Set `comparisons` inside the design above to this mapping for one
  state, coupled against its classical baseline.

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
- One paired or shared start does not sample the spread between conformers, and velocity
  seeds sample thermal noise alone; how many independent starts a claim needs is the
  approved `min_independent_starts`, read as `skill_lookup(topic="study-review")` teaches.

## Measure

Per motif, the coordinate the metrics topic names, on every production of the design: same
atoms, fit and window across arms.

- Every deliverable the protocol declares, in one call once the productions are collected:
  `observable_measure` with `deliverables=["*"]`, or a list of names. Each is recorded as
  a measurement of its own; a repeat measures only what holds no current result.
- A quantity `observable_measure` does not offer: `script_run` with
  `myrmidon_study.metrics`, each number through `record_measurement` under its declared
  name, with its stage. `metrics.paired_contrasts` gives the per-start contrasts, and no
  across-start interval the starts do not support.
- A metal's coordinating atoms: the shell count is per residue; name a donor atom only
  from a measured metal–atom distance to it.
- Polarisation of a charged ligand or region: bond lengths and bond-length alternation
  along the path that carries the charge, not the dipole, which depends on its origin.
- A hydrogen bond or proton relay: the sampled occupancy in the donor–acceptor distance and
  the proton-sharing coordinate (`metrics.occupancy_2d`; `metrics.proton_sharing_summary`
  for side fractions and recrossings). A short unbiased run gives an occupancy: never a
  free-energy surface, never a barrier.

## Three figures and a view

Plot from the measured deliverables by name, never from an array picked by position:
`s.deliverables()` lists each with its data file, axis, quantities and units;
`s.deliverable_series(name, quantity)` reads one time series; `s.plot_deliverable(name)`
draws and saves its standard trace with its evidence. A custom plot is saved with
`save_figure(fig, name, evidence={...})`, naming its measurements, run, frames and sources.
A figure saved any other way is reported `SCRIPT_FIGURE_UNPROVENANCED` and counts toward
nothing. Save each of the workflow's figures as PNG: only a PNG figure can be shown to the
referee.

| Figure | One state | A comparison |
|---|---|---|
| primary | the primary deliverable's trace or occupancy over the production window | the primary observable per arm for each start, with its spread; arms labelled, starts paired |
| process landscape | the sampled occupancy of the motif's coordinate pair | the same, one panel per arm on shared axes |
| polarisation and coordination | the bond-length reporter or the shell's geometry | the same across arms |

- An angle between two directions is binned by its cosine (`y_is_polar_angle_deg`); empty
  bins are masked, not coloured.
- Physical units on every axis; arms and states in a legend, by the protocol's names;
  fonts readable at the size shown; `constrained_layout`, so no text overlaps or is
  clipped; one message per panel.
- One pocket view of the region and the focal contacts (`viz_open`) where the machine has a
  renderer; where the tool is not offered, skip it and record the reason.

## Report

- `study_report` comes after the figures are saved: a workflow without the three figures
  of its design, each with its evidence, is unfinished.
- `study_report` `claims`: each names the evidence it rests on — an observation within
  one state's production, or the design's declared contrast — with its `kind` (the
  design's primary result is `primary`; anything noticed along the way `exploratory`),
  `scope`, `competing_explanation` and `next_test`.
- A claim's `evidence` is `{"kind": "within_state", "state": ..., "stage": ...,
  "deliverable": ...}` (with `quantity` where the deliverable holds several), or
  `{"kind": "contrast", "comparison": ...}` naming the design's comparison.
- The harness writes the quantitative sentence of each claim from that evidence: one
  state's estimate over its sampled window with the uncertainty the measurement has, or
  the signed contrast start by start with each arm's window, set against `expected_sign`
  and `meaningful_effect`. Never restate or re-derive those numbers; the interpretation is
  yours, and one that contradicts the stated sign is an error the review finds.
- The `results` narrative is a few sentences: the answer, what the evidence supports for
  the design chosen, what remains under-sampled. Engine health stays in the `stages`
  section, where the harness writes the instrument's numbers: the answer does not repeat
  them.
- Say what the sampled time lets one conclude and what it does not: a geometry or an
  occupancy over the window sampled, in the states simulated; no population at a pH, no
  rate, no barrier, no affinity.
- What an independent reviewer holds the proposal and the report to:
  `skill_lookup(topic="study-review")`.
