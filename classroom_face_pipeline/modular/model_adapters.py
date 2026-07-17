from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Protocol


class ModelAdapter(Protocol):
    """Common boundary for replaceable CV/ML model implementations."""

    name: str

    def manifest(self) -> Dict[str, Any]:
        """Return model, device, provider, and checkpoint metadata."""


@dataclass
class AdapterManifest:
    name: str
    backend: str
    device: str
    provider: str = ""
    checkpoint: str = ""
    status: str = "configured"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "backend": self.backend,
            "device": self.device,
            "provider": self.provider,
            "checkpoint": self.checkpoint,
            "status": self.status,
            "notes": self.notes,
        }


class ContractOnlyAdapter:
    """Adapter used by the scaffold until a production model is wired in."""

    def __init__(self, name: str, cfg: Dict[str, Any] | None = None) -> None:
        self.name = name
        self.cfg = cfg or {}

    def manifest(self) -> Dict[str, Any]:
        device = str(self.cfg.get("device", self.cfg.get("runtime", {}).get("device", "cuda")))
        provider = str(self.cfg.get("provider", self.cfg.get("onnx_provider", "")))
        backend = str(self.cfg.get("backend", self.cfg.get("model", "contract_only")))
        return AdapterManifest(
            name=self.name,
            backend=backend,
            device=device,
            provider=provider,
            checkpoint=str(self.cfg.get("checkpoint", "")),
            status=str(self.cfg.get("status", "contract_only")),
            notes="Replace this adapter with the production model implementation for real inference.",
        ).to_dict()
