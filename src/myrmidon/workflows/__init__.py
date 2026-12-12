"""Workflows built on the framework, each a package named by the design kind it answers
(``design.kind`` of a study spec, or an older name ``KINDS`` maps to it). No framework
module imports one: the framework loads the package of a spec's kind by its name
(``core/study_spec.py::workflow``), and the package provides

- ``SPEC``: the study spec of its kind, the framework's fields with the workflow's own;
- ``undecided(spec)``: the fields of its own that nobody has chosen yet;
- ``problems(spec, ctx)``: what keeps the spec from compiling, each as ``field: cause``;
- ``build(ctx, spec, deposit, step)``: the systems it runs on, built through the recorded
  steps (``step``, as ``orchestration/spec.py::build_spec`` runs each), by name, or as an
  ``orchestration/spec.py::WorkflowBuild`` (every system, and the files its compiler pins
  beside them by role); None where a step stopped, or a ``field: cause`` where what the
  spec states cannot be built;
- ``compile_spec(ctx, spec, systems, archived)``: the protocol and mandate calls over them,
  given a ``WorkflowBuild``'s files as ``artifacts``;
- ``report_rows(ws, spec, protocol, events, digests, since)``: its Results lines and record,
  its own evidence check over the ledger;
- ``figure_roles(spec)``: the figure roles its report owes;
- ``evaluate(ctx)``: its own evaluation, run by the walk once every stage is walked.

and ships its data beside its code, found by path before the framework's own: starting specs
in ``specs/<name>.yaml`` (``myrmidon spec new <name>``), criteria sets in
``criteria/<name>@<version>.yaml``, skill topics in ``topics/<name>.md`` (``skill_lookup``).
"""

#: older kind names a spec on disk may state, and the package that answers each
KINDS = {"site": "qmmm", "comparison": "qmmm"}
