"""Workflows built on the framework, each a package that answers a design kind
(``design.kind`` of a study spec). No framework module imports one: the framework loads the
workflow registered under a spec's kind (``core/study_spec.py::workflow``), which is the
package's ``WORKFLOW``, a ``core/study_spec.py::Workflow`` whose fields are the hooks the
framework calls. A package of another distribution registers its own under the entry-point
group ``myrmidon.workflows``.

A package ships its data beside its code: starting specs in ``specs/<name>.yaml`` and criteria
sets in ``criteria/<name>@<version>.yaml``. Its record declares where the knowledge loader finds
``skills/<name>/SKILL.md``, ``topics/<name>.md`` and ``protocols/<name>.yaml``.
"""

#: the workflows that ship with the framework, each registered as an entry point of the
#: group states it: the design kind, and where its record is; an older kind name a spec on
#: disk may state is a row of its own
BUILT_IN = {
    "qmmm": "myrmidon.workflows.qmmm:WORKFLOW",
    "site": "myrmidon.workflows.qmmm:WORKFLOW",
    "comparison": "myrmidon.workflows.qmmm:WORKFLOW",
    "force_matching": "myrmidon.workflows.force_matching:WORKFLOW",
    "ligand_placement": "myrmidon.workflows.ligand_placement:WORKFLOW",
}
