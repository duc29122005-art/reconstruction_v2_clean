from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_relative_path


@dataclass(frozen=True)
class TensorDescriptor:
    shape: tuple[int, ...]
    dtype: str
    axis_semantics: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.shape:
            raise ValueError("Tensor shape must not be empty")
        if any(dimension < 0 for dimension in self.shape):
            raise ValueError("Tensor dimensions must be non-negative")
        if not self.dtype:
            raise ValueError("Tensor dtype must not be empty")
        if len(self.axis_semantics) != len(self.shape):
            raise ValueError("Tensor axis semantics must match tensor rank")


@dataclass(frozen=True)
class CoordinateSystemRef:
    descriptor_name: str
    descriptor_version: str
    transform_chain_ref: str | None = None

    def __post_init__(self) -> None:
        if not self.descriptor_name:
            raise ValueError("Coordinate descriptor name must not be empty")
        if not self.descriptor_version:
            raise ValueError("Coordinate descriptor version must not be empty")
        if self.transform_chain_ref is not None:
            object.__setattr__(
                self,
                "transform_chain_ref",
                canonical_relative_path(self.transform_chain_ref),
            )


@dataclass(frozen=True)
class ContractArtifactDescriptor:
    relative_path: str
    media_type: str
    semantic_role: str
    checksum: str
    size_bytes: int
    tensor: TensorDescriptor | None = None
    coordinate_system: CoordinateSystemRef | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_path", canonical_relative_path(self.relative_path))
        if "/" in self.semantic_role or not self.semantic_role:
            raise ValueError("semantic_role must be a stable role token")
        if "/" not in self.media_type or not self.media_type:
            raise ValueError(f"Invalid media type: {self.media_type}")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")

