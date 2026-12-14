"""Workflows built on the framework, each a package named by the design kind it answers
(``design.kind`` of a study spec, or an older name ``KINDS`` maps to it). No framework
module imports one: the framework loads the package of a spec's kind by its name
(``core/study_spec.py::workflow``), and the package provides its ``WORKFLOW``, a
``core/study_spec.py::Workflow`` whose fields are the hooks the framework calls,

and ships its data beside its code, found by path before the framework's own: starting specs
in ``specs/<name>.yaml`` (``myrmidon spec new <name>``), criteria sets in
``criteria/<name>@<version>.yaml``, skill topics in ``topics/<name>.md`` (``skill_lookup``).
"""

#: older kind names a spec on disk may state, and the package that answers each
KINDS = {"site": "qmmm", "comparison": "qmmm"}
