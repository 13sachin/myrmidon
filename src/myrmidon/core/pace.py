"""A measured simulation rate and the evidence supporting it."""

from pydantic import BaseModel, Field, field_validator

from myrmidon.core.validation import Finding


class Pace(BaseModel):
    """A measured rate on this machine: a dynamics stage's ns/day or a QM step's seconds,
    at a system size and a booking."""

    engine: str
    atoms: int = Field(gt=0)
    cores: int = Field(default=0, ge=0)
    partition: str = ""
    ns_per_day: float | None = None
    s_per_step: float | None = None
    cutoff_ry: float | None = None  # a QM step's plane-wave cutoff
    where: str = ""  # the study and the run it was measured on
    findings: list[Finding] = Field(default_factory=list)

    @field_validator("findings", mode="before")
    @classmethod
    def _read_findings(cls, value):
        return [Finding.read(f) for f in value] if isinstance(value, list) else value
