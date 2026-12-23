from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Self


class SourceStatus(StrEnum):
    ADDED = "added"
    UPDATED = "updated"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class SourceResult:
    status: SourceStatus
    embedded: int = 0


@dataclass(frozen=True)
class SyncReport:
    added: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0
    embedded: int = 0

    @classmethod
    def from_results(cls, results: Sequence[SourceResult], *, deleted: int) -> Self:
        counts = Counter(result.status for result in results)
        return cls(
            added=counts[SourceStatus.ADDED],
            updated=counts[SourceStatus.UPDATED],
            deleted=deleted,
            skipped=counts[SourceStatus.SKIPPED],
            embedded=sum(result.embedded for result in results),
        )

    def __str__(self) -> str:
        return (
            f"Added {self.added}, updated {self.updated}, "
            f"deleted {self.deleted}, skipped {self.skipped}; "
            f"embedded {self.embedded} chunks"
        )
