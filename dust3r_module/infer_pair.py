"""
DUSt3RInference — wrapper around the official DUSt3R inference API.

Uses DUSt3R exactly as described in the paper and official repository:
    github.com/naver/dust3r

The StereoModel Protocol makes this module extensible — to switch to
MASt3R, implement StereoModel and pass it to DUSt3RInference.__init__.

Official API used:
    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import load_images
    from dust3r.image_pairs import make_pairs
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

import cv2
import numpy as np

from utils.logger import get_logger
from dust3r_module.pair_generator import FramePair

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Extensibility: StereoModel Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class StereoModel(Protocol):
    """
    Protocol for stereo/multi-view depth estimation models.

    Implement this protocol to use any model in place of DUSt3R
    (e.g. MASt3R, MonST3R) without changing the rest of the pipeline.
    """

    def infer_pairs(
        self,
        image_paths: List[str],
        pairs: List[Tuple[int, int]],
        device: str,
        batch_size: int,
    ) -> Any:
        """Run inference on image pairs.  Returns raw model output."""
        ...


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PairResult:
    """
    Raw output of DUSt3R inference for a single image pair.

    Attributes:
        pair_index:    Index of the :class:`~dust3r_module.pair_generator.FramePair`.
        raw_output:    The full output dict returned by DUSt3R's ``inference()``.
                       Contains 'pred1' and 'pred2' sub-dicts with pointmaps and confs.
        image_size:    (height, width) of the processed images.
        pair:          Reference to the source :class:`FramePair`.
    """

    pair_index: int
    raw_output: Dict[str, Any]
    image_size: Tuple[int, int]
    pair: Optional["FramePair"] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Main inference class
# ---------------------------------------------------------------------------

class DUSt3RInference:
    """
    Wrapper around DUSt3R pairwise inference.

    Manages model loading, image pre-processing (via DUSt3R's own utilities),
    and batch inference over the pairs produced by :class:`PairGenerator`.

    Args:
        checkpoint:   Path to a local DUSt3R checkpoint (.pth file).
                      Pass None to load from HuggingFace Hub (requires internet).
        model_name:   HuggingFace model id (used when *checkpoint* is None).
        image_size:   Input image resolution for DUSt3R (512 or 224).
        device:       Compute device: "auto" | "cuda" | "cpu".
        batch_size:   Inference batch size per pair.

    Example::

        infer = DUSt3RInference(checkpoint="checkpoints/dust3r.pth", image_size=512)
        results = infer.run_pairs(pairs)
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        model_name: str = "DUSt3R_ViTLarge_BaseDecoder_512_dpt",
        image_size: int = 512,
        device: str = "auto",
        batch_size: int = 1,
    ) -> None:
        self._checkpoint = checkpoint
        self._model_name = model_name
        self._image_size = image_size
        self._device = self._resolve_device(device)
        self._batch_size = batch_size
        self._model = None  # Lazy initialization

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def device(self) -> str:
        """The resolved compute device string (e.g. "cuda:0" or "cpu")."""
        return self._device

    def run_pairs(
        self,
        pairs: List[FramePair],
    ) -> List[PairResult]:
        """
        Run DUSt3R inference on all provided image pairs.

        Each pair is written to a temporary directory as PNG files so that
        DUSt3R's official ``load_images`` utility can process them with its
        own preprocessing pipeline (resize, normalize, etc.).

        Args:
            pairs: List of :class:`FramePair` objects from :class:`PairGenerator`.

        Returns:
            List of :class:`PairResult` objects, one per pair.

        Raises:
            ImportError: if the ``dust3r`` package is not installed.
            RuntimeError: if inference fails.
        """
        self._ensure_loaded()
        log.info("Running DUSt3R on %d pairs (device=%s).", len(pairs), self._device)

        results: List[PairResult] = []

        for pair in pairs:
            try:
                result = self._infer_single_pair(pair)
                results.append(result)
                log.debug(
                    "  Pair %d done (yaw_diff=%.1f°).",
                    pair.pair_index,
                    pair.yaw_diff,
                )
            except Exception as exc:
                log.warning(
                    "Pair %d failed: %s — skipping.", pair.pair_index, exc
                )

        log.info("DUSt3R inference complete: %d / %d pairs succeeded.", len(results), len(pairs))
        return results

    def run_all_images(
        self,
        frames: List[Any],  # List[SelectedFrame]
        scene_graph: str = "complete",
    ) -> Any:
        """
        Run DUSt3R global inference with its native scene-graph support.

        This method passes ALL images at once to DUSt3R's official
        ``make_pairs`` + ``inference`` pipeline, which is more efficient
        than per-pair calls when the scene graph is non-trivial.

        Args:
            frames:       List of :class:`~video.frame_selector.SelectedFrame` objects.
            scene_graph:  Scene graph mode passed to ``dust3r.image_pairs.make_pairs``.

        Returns:
            Raw DUSt3R output (dict with 'pred1'/'pred2' across all pairs).
        """
        self._ensure_loaded()
        log.info(
            "Running DUSt3R on %d images (scene_graph=%r, device=%s).",
            len(frames),
            scene_graph,
            self._device,
        )

        try:
            from dust3r.utils.image import load_images
            from dust3r.image_pairs import make_pairs
            from dust3r.inference import inference
        except ImportError as exc:
            raise ImportError(
                "DUSt3R is not installed.  "
                "See README.md for installation instructions."
            ) from exc

        with tempfile.TemporaryDirectory(prefix="dust3r_") as tmpdir:
            image_paths = self._save_frames_to_disk(frames, tmpdir)
            images = load_images(image_paths, size=self._image_size)
            pairs = make_pairs(
                images,
                scene_graph=scene_graph,
                prefilter=None,
                symmetrize=True,
            )
            output = inference(pairs, self._model, self._device, batch_size=self._batch_size)

        return output

    def warmup(self) -> None:
        """Force model loading.  Call once at startup to avoid first-call latency."""
        self._ensure_loaded()
        log.info("DUSt3R model loaded (device=%s).", self._device)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _infer_single_pair(self, pair: FramePair) -> PairResult:
        """Run DUSt3R on a single FramePair."""
        try:
            from dust3r.utils.image import load_images
            from dust3r.image_pairs import make_pairs
            from dust3r.inference import inference
        except ImportError as exc:
            raise ImportError("DUSt3R not installed.") from exc

        with tempfile.TemporaryDirectory(prefix="dust3r_pair_") as tmpdir:
            path_a = os.path.join(tmpdir, "img_a.png")
            path_b = os.path.join(tmpdir, "img_b.png")

            # DUSt3R uses RGB internally.
            cv2.imwrite(path_a, cv2.cvtColor(pair.image_a, cv2.COLOR_RGB2BGR))
            cv2.imwrite(path_b, cv2.cvtColor(pair.image_b, cv2.COLOR_RGB2BGR))

            images = load_images([path_a, path_b], size=self._image_size)
            dust3r_pairs = make_pairs(
                images,
                scene_graph="complete",
                prefilter=None,
                symmetrize=True,
            )
            output = inference(
                dust3r_pairs,
                self._model,
                self._device,
                batch_size=self._batch_size,
            )

        h = images[0]["img"].shape[-2] if images else self._image_size
        w = images[0]["img"].shape[-1] if images else self._image_size

        return PairResult(
            pair_index=pair.pair_index,
            raw_output=output,
            image_size=(h, w),
            pair=pair,
        )

    def _ensure_loaded(self) -> None:
        """Lazy-load the DUSt3R model."""
        if self._model is not None:
            return

        try:
            from dust3r.model import AsymmetricCroCo3DStereo
        except ImportError as exc:
            raise ImportError(
                "DUSt3R is not installed.  "
                "See README.md for installation instructions:\n"
                "  git clone https://github.com/naver/dust3r\n"
                "  cd dust3r && pip install -e ."
            ) from exc

        log.info("Loading DUSt3R model...")

        if self._checkpoint and Path(self._checkpoint).exists():
            log.info("  From local checkpoint: %s", self._checkpoint)
            self._model = AsymmetricCroCo3DStereo.from_pretrained(self._checkpoint)
        else:
            hf_id = f"naver/{self._model_name}"
            log.info("  From HuggingFace: %s", hf_id)
            self._model = AsymmetricCroCo3DStereo.from_pretrained(hf_id)

        self._model = self._model.to(self._device)
        self._model.eval()
        log.info("DUSt3R model ready on %s.", self._device)

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve 'auto' to 'cuda' or 'cpu' based on availability."""
        if device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    @staticmethod
    def _save_frames_to_disk(
        frames: List[Any],  # List[SelectedFrame]
        directory: str,
    ) -> List[str]:
        """Save frame images to a directory and return their paths."""
        paths = []
        for i, frame in enumerate(frames):
            path = os.path.join(directory, f"frame_{i:04d}.png")
            image = frame.image
            if image.ndim == 3 and image.shape[2] == 3:
                # SelectedFrame.image follows the project-wide OpenCV BGR
                # convention.  cv2.imwrite expects BGR, while DUSt3R's
                # load_images reads the PNG and converts internally.
                cv2.imwrite(path, image)
            else:
                cv2.imwrite(path, image)
            paths.append(path)
        return paths
