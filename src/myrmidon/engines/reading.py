"""Values a reader retained, and the data it could not interpret."""

from dataclasses import dataclass, field, replace
from typing import Generic, TypeVar

from myrmidon.core.validation import Finding

T = TypeVar("T")


@dataclass(frozen=True)
class Unread:
    """One reason data in a section could not be read, counted with its first example."""

    section: str
    count: int
    first_row: str
    reason: str
    file: str | None = None

    def finding(self, file: str) -> Finding:
        file = self.file or file
        return Finding(
            id="READER_DATA_UNREAD",
            message=f"{file}: {self.count} unread row(s) in {self.section}: {self.reason}; "
                    f"first: {self.first_row}",
            sources=[file], details={"file": file, "section": self.section,
                                    "count": self.count, "first_row": self.first_row,
                                    "reason": self.reason})


@dataclass
class Reading(Generic[T]):
    """A reader's value and its unread data; an empty value alone is not a read failure."""

    value: T
    unread: list[Unread] = field(default_factory=list)

    def skip(self, section: str, row: str, reason: str, *, file: str | None = None) -> None:
        """Count a failed row without retaining an unbounded copy of the input."""
        for i, held in enumerate(self.unread):
            if (held.section, held.reason, held.file) == (section, reason, file):
                self.unread[i] = replace(held, count=held.count + 1)
                return
        self.unread.append(Unread(section, 1, row, reason, file))

    def findings(self, file: str) -> list[Finding]:
        return [u.finding(file) for u in self.unread]
