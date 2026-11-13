# A mandate as an earlier release wrote it

| file | how it was made |
|---|---|
| `approved_mandate.yaml` | `core/mandate.py::Mandate` with two stages, one decision of the researcher's and one proposal (what, target, keys, source), its digest from `compute_digest` and the file from `write_mandate`'s YAML dump, by the release whose `Proposal` holds `what`, `locks`, `target`, `keys` and `source` only. It holds no system files, so its digest covers its body alone. |
