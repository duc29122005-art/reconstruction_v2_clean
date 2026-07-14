from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


SUBJECT_TYPES = frozenset(
    {
        "video",
        "frame",
        "detection",
        "tracklet",
        "identity",
        "sample",
        "dataset",
        "model",
        "global",
    }
)


@dataclass(frozen=True)
class SubjectRef:
    subject_type: str
    subject_key: str
    parent_refs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.subject_type not in SUBJECT_TYPES:
            raise ValueError(f"Unsupported subject type: {self.subject_type}")
        if not self.subject_key:
            raise ValueError("subject_key must not be empty")
        parent_refs = {str(key): str(value) for key, value in self.parent_refs.items()}
        object.__setattr__(self, "parent_refs", MappingProxyType(parent_refs))

