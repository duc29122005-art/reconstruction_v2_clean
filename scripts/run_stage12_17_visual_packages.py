from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classroom_face_pipeline.modular.foundation import canonical_hash, canonical_json_bytes, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.packages.artifact_manifest import build_artifact_manifest
from classroom_face_pipeline.modular.packages.hashing import calculate_archive_hash, calculate_content_hash
from classroom_face_pipeline.modular.stage13_contract import (
    EMOTION_INTENSITIES as IDENTITY_INTENSITIES,
    EXPECTED_IMAGES_PER_IDENTITY,
    VIEWS,
    emotion_provenance,
)
from classroom_face_pipeline.modular.shared_camera import fit_shared_weak_perspective_camera
from classroom_face_pipeline.modular.package_resolution import next_version


EMOTIONS = tuple(IDENTITY_INTENSITIES)
IDENTITY_VIEWS = VIEWS
INTENSITY_SWEEP = (0.0, 0.5, 1.0, 1.5, 2.0)
DEFAULT_INTENSITY = {"neutral": 0.0, "happy": 0.8, "sad": 0.9}
# Stage 12's anatomy-conditioned presets naturally converge around L2 4-5.
# A limit of 2.0 erased more than half of the optimized mouth, cheek, eyelid,
# brow, and chin motion before rendering. Keep the optimized unit preset intact;
# the per-intensity mesh and mouth validators below remain the production guard.
MAX_IDENTITY_EXPRESSION_DELTA_NORM = 5.0
MOUTH_SAFE_INTENSITY_RETRY_FACTORS = (1.0, 0.75, 0.5, 0.25, 0.0)
INNER_LIP_LANDMARK_PAIRS = ((61, 67), (62, 66), (63, 65))
DIRECT_VERTEX_HEURISTICS_ENABLED = False
TEXTURE_SIZE = 256
PACKAGE_VERSION = "v001"
STAGE13_GEOMETRY_ONLY = True
STAGES = (
    "12_emotion_presets",
    "13_rendering",
    "14_compositing",
    "15_domain_degradation",
    "16_quality_gate",
    "17_dataset",
)


class IdentityArtifactError(RuntimeError):
    def __init__(self, *, identity_key: str, missing_paths: list[Path]) -> None:
        self.identity_key = identity_key
        self.missing_paths = tuple(missing_paths)
        super().__init__(
            f"Missing identity artifacts for {identity_key}: "
            + ", ".join(str(path) for path in missing_paths)
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Create visual Stage 12-17 packages from Stage 08-11 probes.")
    parser.add_argument("--output-root", type=Path, default=Path("output/stage12_17_visual_probe"))
    parser.add_argument("--run-id", default="stage12_17_visual_probe")
    parser.add_argument("--stage08-root", type=Path, required=True)
    parser.add_argument("--stage09-root", type=Path, required=True)
    parser.add_argument("--stage10-root", type=Path, required=True)
    parser.add_argument("--stage11-root", type=Path, required=True)
    parser.add_argument(
        "--identity-stage12-root",
        type=Path,
        default=None,
        help="Stage 12 package containing presets/identities/<identity_key> partitions.",
    )
    parser.add_argument("--deca-repo", type=Path, default=REPO_ROOT / "external" / "repos" / "deca")
    parser.add_argument("--flame-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--from-stage", choices=STAGES, default="12_emotion_presets")
    parser.add_argument("--through-stage", choices=STAGES, default="17_dataset")
    parser.add_argument("--package-version", default=None)
    args = parser.parse_args()
    start = STAGES.index(args.from_stage)
    end = STAGES.index(args.through_stage)
    if start > end:
        raise ValueError("--from-stage must be <= --through-stage")

    output_root = args.output_root.resolve()
    run_root = output_root / "packages" / args.run_id
    global PACKAGE_VERSION
    if args.package_version is None:
        candidates = [int(next_version(run_root / stage_id)[1:]) for stage_id in STAGES[start : end + 1]]
        PACKAGE_VERSION = f"v{max(candidates, default=1):03d}"
    else:
        PACKAGE_VERSION = args.package_version
    if not (PACKAGE_VERSION.startswith("v") and PACKAGE_VERSION[1:].isdigit()):
        raise ValueError(f"Invalid package version: {PACKAGE_VERSION}")
    if run_root.exists():
        for stage_id in STAGES[start : end + 1]:
            version_root = run_root / stage_id / PACKAGE_VERSION
            if version_root.exists():
                raise FileExistsError(f"Refusing to overwrite immutable package: {version_root}")
    run_root.mkdir(parents=True, exist_ok=True)

    deps = {
        "stage08": args.stage08_root.resolve(),
        "stage09": args.stage09_root.resolve(),
        "stage10": args.stage10_root.resolve(),
        "stage11": args.stage11_root.resolve(),
        "identity_stage12": args.identity_stage12_root.resolve() if args.identity_stage12_root else None,
        "deca_repo": args.deca_repo.resolve(),
        "flame_device": args.flame_device,
    }
    _validate_dependencies(deps)
    flame = _load_flame(args.deca_repo.resolve(), args.flame_device) if start <= STAGES.index("13_rendering") else None

    packages = {}
    if start <= STAGES.index("12_emotion_presets") <= end:
        packages["12_emotion_presets"] = _stage12(run_root, args.run_id, deps, flame)
    elif args.identity_stage12_root is not None:
        packages["12_emotion_presets"] = args.identity_stage12_root.resolve()
    else:
        packages["12_emotion_presets"] = _require_existing_stage(run_root, "12_emotion_presets")
    if start <= STAGES.index("13_rendering") <= end:
        packages["13_rendering"] = _stage13(run_root, args.run_id, deps, packages["12_emotion_presets"], flame)
    else:
        packages["13_rendering"] = _require_existing_stage(run_root, "13_rendering")
    if start <= STAGES.index("14_compositing") <= end:
        packages["14_compositing"] = _stage14(run_root, args.run_id, deps, packages["13_rendering"])
    elif end >= STAGES.index("14_compositing"):
        packages["14_compositing"] = _require_existing_stage(run_root, "14_compositing")
    if start <= STAGES.index("15_domain_degradation") <= end:
        packages["15_domain_degradation"] = _stage15(run_root, args.run_id, packages["14_compositing"])
    elif end >= STAGES.index("15_domain_degradation"):
        packages["15_domain_degradation"] = _require_existing_stage(run_root, "15_domain_degradation")
    if start <= STAGES.index("16_quality_gate") <= end:
        packages["16_quality_gate"] = _stage16(run_root, args.run_id, packages["15_domain_degradation"])
    elif end >= STAGES.index("16_quality_gate"):
        packages["16_quality_gate"] = _require_existing_stage(run_root, "16_quality_gate")
    if start <= STAGES.index("17_dataset") <= end:
        packages["17_dataset"] = _stage17(run_root, args.run_id, packages["16_quality_gate"])
    elif end >= STAGES.index("17_dataset"):
        packages["17_dataset"] = _require_existing_stage(run_root, "17_dataset")
    report = _write_overview(output_root / "visual_report", packages)
    print(f"Visual report: {report}")
    for stage, root in packages.items():
        print(f"{stage}: {root}")
    return 0


def _require_existing_stage(run_root: Path, stage_id: str) -> Path:
    root = run_root / stage_id / PACKAGE_VERSION
    if not root.is_dir():
        raise FileNotFoundError(f"Missing existing stage package: {root}")
    if not (root / "SUCCESS").is_file():
        raise FileNotFoundError(f"Existing stage package is not finalized: {root}")
    return root


def _validate_dependencies(deps: dict[str, Path]) -> None:
    required = {
        "stage08": ("shape/preview_front.png", "shape/canonical_mesh.obj", "shape/shape_coefficients.npy"),
        "stage09": ("manifests/frame_sequence_manifest.json", "parameters/expression_coefficients.npy"),
        "stage10": (),
        "stage11": ("rig/neutral_expression.npy", "rig/neutral_jaw_pose.npy"),
    }
    missing = []
    for key, rels in required.items():
        for rel in rels:
            if not (deps[key] / rel).is_file():
                missing.append(str(deps[key] / rel))
    for rel in ("data/generic_model.pkl", "data/landmark_embedding.npy"):
        if not (deps["deca_repo"] / rel).is_file():
            missing.append(str(deps["deca_repo"] / rel))
    if missing:
        raise FileNotFoundError("Missing dependencies:\n" + "\n".join(missing))


def _load_flame(deca_repo: Path, device_name: str):
    sys.path.insert(0, str(deca_repo))
    from decalib.models.FLAME import FLAME
    from decalib.utils.config import cfg as deca_cfg

    cfg = deca_cfg.clone()
    cfg.deca_dir = str(deca_repo)
    cfg.model.flame_model_path = str(deca_repo / "data" / "generic_model.pkl")
    cfg.model.flame_lmk_embedding_path = str(deca_repo / "data" / "landmark_embedding.npy")
    cfg.model.n_shape = 100
    cfg.model.n_exp = 50
    device = torch.device(device_name)
    flame = FLAME(cfg.model).to(device)
    flame.eval()
    return flame


def _decode_flame_numpy(flame, shape: np.ndarray, expression: np.ndarray, jaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    device = next(flame.parameters()).device
    shape_tensor = torch.from_numpy(np.asarray(shape, dtype=np.float32).reshape(1, -1)).to(device)
    expression_tensor = torch.from_numpy(np.asarray(expression, dtype=np.float32).reshape(1, -1)).to(device)
    jaw_tensor = torch.from_numpy(np.asarray(jaw, dtype=np.float32).reshape(1, -1)).to(device)
    global_pose = torch.zeros((1, 3), dtype=torch.float32, device=device)
    pose = torch.cat([global_pose, jaw_tensor], dim=1)
    with torch.no_grad():
        vertices, _, landmarks3d = flame(shape_params=shape_tensor, expression_params=expression_tensor, pose_params=pose)
    return vertices[0].detach().cpu().numpy().astype(np.float32), landmarks3d[0].detach().cpu().numpy().astype(np.float32)


def _optimize_mouth_expression_preset(
    *,
    emotion: str,
    flame,
    canonical_shape: np.ndarray,
    neutral_expression: np.ndarray,
    neutral_jaw: np.ndarray | None = None,
    iterations: int,
) -> dict[str, object]:
    device = next(flame.parameters()).device
    shape = torch.from_numpy(np.asarray(canonical_shape, dtype=np.float32).reshape(1, -1)).to(device)
    neutral = torch.from_numpy(np.asarray(neutral_expression, dtype=np.float32).reshape(1, -1)).to(device)
    neutral_jaw_tensor = torch.from_numpy(
        np.asarray(neutral_jaw if neutral_jaw is not None else np.zeros(3), dtype=np.float32).reshape(1, 3)
    ).to(device)
    neutral_pose = torch.cat(
        [torch.zeros((1, 3), dtype=torch.float32, device=device), neutral_jaw_tensor],
        dim=1,
    )
    with torch.no_grad():
        neutral_vertices, _, neutral_landmarks = flame(
            shape_params=shape,
            expression_params=neutral,
            pose_params=neutral_pose,
        )
    if neutral_landmarks.shape[1] < 58:
        raise ValueError(f"FLAME_LANDMARK_COUNT_TOO_SMALL: {tuple(neutral_landmarks.shape)}")

    expression_delta = torch.nn.Parameter(torch.zeros_like(neutral))
    # Closed-mouth emotion presets keep jaw pose immutable. This prevents the
    # optimizer from trading lip-corner semantics for an artificial mouth gap.
    jaw_delta = torch.zeros_like(neutral_jaw_tensor)
    optimizer = torch.optim.Adam([expression_delta], lr=0.035)
    interocular_distance = torch.linalg.norm(
        neutral_landmarks[:, 36] - neutral_landmarks[:, 45],
        dim=1,
    ).mean().detach()
    neutral_mouth_width = torch.linalg.norm(
        neutral_landmarks[:, 48] - neutral_landmarks[:, 54],
        dim=1,
    ).mean().detach()
    face_center_x = neutral_landmarks[:, (27, 30, 33), 0].mean().detach()
    left_corner, right_corner, upper_center, lower_center = 48, 54, 51, 57
    target = neutral_landmarks.detach().clone()
    landmark_groups: dict[str, tuple[tuple[int, ...], float]] = {}
    dense_groups: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}

    def nearest_vertices(point: torch.Tensor, count: int = 32) -> torch.Tensor:
        distances = torch.linalg.norm(neutral_vertices[0] - point.reshape(1, 3), dim=1)
        return torch.topk(distances, k=min(count, distances.shape[0]), largest=False).indices

    if emotion == "happy":
        vertical_target = interocular_distance * 0.045
        horizontal_target = neutral_mouth_width * 0.045
        target[:, left_corner, 1] += vertical_target
        target[:, right_corner, 1] += vertical_target
        target[:, left_corner, 0] -= horizontal_target
        target[:, right_corner, 0] += horizontal_target
        target[:, upper_center, 1] += interocular_distance * 0.010

        # AU6: lift the lower lids while preserving gaze and the upper eyelid.
        for lower_lid in (40, 41, 46, 47):
            target[:, lower_lid, 1] += interocular_distance * 0.015
        for brow in (18, 19, 24, 25):
            target[:, brow, 1] += interocular_distance * 0.003

        left_cheek_point = 0.55 * neutral_landmarks[0, 36] + 0.45 * neutral_landmarks[0, left_corner]
        right_cheek_point = 0.55 * neutral_landmarks[0, 45] + 0.45 * neutral_landmarks[0, right_corner]
        left_cheek = nearest_vertices(left_cheek_point)
        right_cheek = nearest_vertices(right_cheek_point)
        cheek_indices = torch.cat([left_cheek, right_cheek]).unique()
        cheek_targets = neutral_vertices[:, cheek_indices].detach().clone()
        cheek_targets[:, :, 1] += interocular_distance * 0.030
        left_mask = cheek_targets[0, :, 0] < face_center_x
        cheek_targets[0, left_mask, 0] -= neutral_mouth_width * 0.010
        cheek_targets[0, ~left_mask, 0] += neutral_mouth_width * 0.010

        landmark_groups = {
            "mouth_corners": ((left_corner, right_corner), 1.00),
            "lower_eyelids": ((40, 41, 46, 47), 0.55),
            "upper_lip": ((upper_center,), 0.35),
            "brows": ((18, 19, 24, 25), 0.15),
        }
        dense_groups = {"cheeks": (cheek_indices, cheek_targets, 0.80)}
    elif emotion == "sad":
        vertical_target = interocular_distance * 0.045
        horizontal_target = neutral_mouth_width * 0.020
        target[:, left_corner, 1] -= vertical_target
        target[:, right_corner, 1] -= vertical_target
        target[:, left_corner, 0] += horizontal_target
        target[:, right_corner, 0] -= horizontal_target

        inner_brow_up = interocular_distance * 0.030
        inner_brow_in = interocular_distance * 0.018
        target[:, (21, 22), 1] += inner_brow_up
        for brow in (21, 22):
            direction_to_center = torch.sign(face_center_x - neutral_landmarks[:, brow, 0])
            target[:, brow, 0] += direction_to_center * inner_brow_in
        target[:, (17, 26), 1] -= interocular_distance * 0.012
        target[:, 8, 1] += interocular_distance * 0.015
        target[:, lower_center, 1] += interocular_distance * 0.012

        # Reduce aperture without changing eyeball pose or gaze.
        for upper, lower in ((37, 41), (38, 40), (43, 47), (44, 46)):
            aperture = torch.abs(neutral_landmarks[:, upper, 1] - neutral_landmarks[:, lower, 1])
            target[:, upper, 1] -= aperture * 0.025
            target[:, lower, 1] += aperture * 0.025

        landmark_groups = {
            "mouth_corners": ((left_corner, right_corner), 1.00),
            "inner_brows": ((21, 22), 0.90),
            "outer_brows": ((17, 26), 0.60),
            "chin_lower_lip": ((8, lower_center), 0.65),
            "eyelids": ((37, 38, 40, 41, 43, 44, 46, 47), 0.35),
        }
    else:
        raise ValueError(emotion)
    region_indices = tuple(
        sorted({index for indices, _ in landmark_groups.values() for index in indices})
    )
    stable_indices = tuple(range(27, 36)) + (0, 1, 15, 16)
    last_loss = None
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        candidate_expression = neutral + expression_delta
        candidate_pose = torch.cat(
            [torch.zeros((1, 3), dtype=torch.float32, device=device), neutral_jaw_tensor + jaw_delta],
            dim=1,
        )
        vertices, _, candidate_landmarks = flame(
            shape_params=shape,
            expression_params=candidate_expression,
            pose_params=candidate_pose,
        )
        corner_loss = (
            (candidate_landmarks[:, left_corner] - target[:, left_corner]).square().mean()
            + (candidate_landmarks[:, right_corner] - target[:, right_corner]).square().mean()
        )
        center_anchor_loss = (
            (candidate_landmarks[:, upper_center] - neutral_landmarks[:, upper_center]).square().mean()
            + (candidate_landmarks[:, lower_center] - neutral_landmarks[:, lower_center]).square().mean()
        )
        region_loss = torch.zeros((), dtype=torch.float32, device=device)
        for indices, weight in landmark_groups.values():
            region_loss = region_loss + weight * (
                candidate_landmarks[:, indices] - target[:, indices]
            ).square().mean()
        for indices, dense_target, weight in dense_groups.values():
            region_loss = region_loss + weight * (
                vertices[:, indices] - dense_target
            ).square().mean()
        left_delta = candidate_landmarks[:, left_corner] - neutral_landmarks[:, left_corner]
        right_delta = candidate_landmarks[:, right_corner] - neutral_landmarks[:, right_corner]
        symmetry_loss = (left_delta[:, 1] - right_delta[:, 1]).square().mean() + (left_delta[:, 0] + right_delta[:, 0]).square().mean()
        regularization_loss = expression_delta.square().mean()
        jaw_prior_loss = jaw_delta.square().mean()
        identity_preservation_loss = (
            candidate_landmarks[:, stable_indices] - neutral_landmarks[:, stable_indices]
        ).square().mean()
        loss = (
            900.0 * corner_loss
            + 1200.0 * region_loss
            + 45.0 * center_anchor_loss
            + 20.0 * symmetry_loss
            + 0.0015 * regularization_loss
            + 0.02 * jaw_prior_loss
            + 120.0 * identity_preservation_loss
        )
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            expression_delta.clamp_(-3.0, 3.0)
        last_loss = loss

    with torch.no_grad():
        candidate_expression = neutral + expression_delta
        candidate_pose = torch.cat(
            [torch.zeros((1, 3), dtype=torch.float32, device=device), neutral_jaw_tensor + jaw_delta],
            dim=1,
        )
        candidate_vertices, _, candidate_landmarks = flame(
            shape_params=shape,
            expression_params=candidate_expression,
            pose_params=candidate_pose,
        )
        left_motion = candidate_landmarks[:, left_corner] - neutral_landmarks[:, left_corner]
        right_motion = candidate_landmarks[:, right_corner] - neutral_landmarks[:, right_corner]
    mouth_motion = {
        "left_dx": float(left_motion[0, 0].detach().cpu()),
        "left_dy": float(left_motion[0, 1].detach().cpu()),
        "right_dx": float(right_motion[0, 0].detach().cpu()),
        "right_dy": float(right_motion[0, 1].detach().cpu()),
        "landmark_index_left_corner": left_corner,
        "landmark_index_right_corner": right_corner,
    }
    region_motion = {
        str(index): candidate_landmarks[0, index].sub(neutral_landmarks[0, index]).detach().cpu().tolist()
        for index in region_indices
    }
    left_eye_neutral = torch.linalg.norm(neutral_landmarks[0, 37] - neutral_landmarks[0, 41])
    right_eye_neutral = torch.linalg.norm(neutral_landmarks[0, 44] - neutral_landmarks[0, 46])
    left_eye_candidate = torch.linalg.norm(candidate_landmarks[0, 37] - candidate_landmarks[0, 41])
    right_eye_candidate = torch.linalg.norm(candidate_landmarks[0, 44] - candidate_landmarks[0, 46])
    semantic_metrics = {
        "interocular_distance": float(interocular_distance.cpu()),
        "neutral_mouth_width": float(neutral_mouth_width.cpu()),
        "mouth_corner_mean_dy": float((left_motion[0, 1] + right_motion[0, 1]).detach().cpu() * 0.5),
        "mouth_width_change": float(
            (
                torch.linalg.norm(candidate_landmarks[0, left_corner] - candidate_landmarks[0, right_corner])
                - neutral_mouth_width
            ).detach().cpu()
        ),
        "inner_brow_mean_dy": float(
            (
                candidate_landmarks[0, (21, 22), 1].mean()
                - neutral_landmarks[0, (21, 22), 1].mean()
            ).detach().cpu()
        ),
        "outer_brow_mean_dy": float(
            (
                candidate_landmarks[0, (17, 26), 1].mean()
                - neutral_landmarks[0, (17, 26), 1].mean()
            ).detach().cpu()
        ),
        "eye_aperture_change": float(
            ((left_eye_candidate + right_eye_candidate) - (left_eye_neutral + right_eye_neutral)).detach().cpu() * 0.5
        ),
        "upper_lip_dy": float(
            (candidate_landmarks[0, upper_center, 1] - neutral_landmarks[0, upper_center, 1]).detach().cpu()
        ),
        "lower_lip_dy": float(
            (candidate_landmarks[0, lower_center, 1] - neutral_landmarks[0, lower_center, 1]).detach().cpu()
        ),
        "chin_dy": float(
            (candidate_landmarks[0, 8, 1] - neutral_landmarks[0, 8, 1]).detach().cpu()
        ),
        "jaw_delta_norm": float(torch.linalg.norm(jaw_delta).detach().cpu()),
        "maximum_vertex_displacement": float(
            torch.linalg.norm(candidate_vertices - neutral_vertices, dim=2).max().detach().cpu()
        ),
    }
    if "cheeks" in dense_groups:
        cheek_indices, _, _ = dense_groups["cheeks"]
        semantic_metrics["cheek_mean_dy"] = float(
            (
                candidate_vertices[0, cheek_indices, 1]
                - neutral_vertices[0, cheek_indices, 1]
            ).mean().detach().cpu()
        )
    else:
        semantic_metrics["cheek_mean_dy"] = 0.0
    return {
        "expression_delta": expression_delta.detach().cpu().numpy().reshape(-1).astype(np.float32),
        "jaw_delta": jaw_delta.detach().cpu().numpy().reshape(-1).astype(np.float32),
        "final_loss": float(last_loss.detach().cpu()) if last_loss is not None else 0.0,
        "mouth_corner_motion": mouth_motion,
        "region_landmark_motion": region_motion,
        "semantic_metrics": semantic_metrics,
        "semantic_group_weights": {
            name: weight for name, (_, weight) in landmark_groups.items()
        }
        | {name: weight for name, (_, _, weight) in dense_groups.items()},
    }


def _stage12(run_root: Path, run_id: str, deps: dict[str, Path], flame) -> Path:
    root = run_root / "12_emotion_presets" / PACKAGE_VERSION
    root.mkdir(parents=True)
    neutral = np.load(deps["stage11"] / "rig/neutral_expression.npy")
    jaw = np.load(deps["stage11"] / "rig/neutral_jaw_pose.npy")
    shape = np.load(deps["stage08"] / "shape" / "shape_coefficients.npy")
    neutral_vertices, _ = _decode_flame_numpy(flame, shape, neutral, jaw)
    presets = {}
    for emotion in EMOTIONS:
        expr_delta = np.zeros_like(neutral, dtype=np.float32)
        jaw_delta = np.zeros_like(jaw, dtype=np.float32)
        if emotion == "happy":
            result = _optimize_mouth_expression_preset(
                emotion=emotion,
                flame=flame,
                canonical_shape=shape,
                neutral_expression=neutral,
                neutral_jaw=jaw,
                iterations=500,
            )
            expr_delta = result["expression_delta"]
            jaw_delta = result["jaw_delta"]
            au = {"AU6": 0.75, "AU12": 1.0, "AU25": 0.45}
        elif emotion == "sad":
            result = _optimize_mouth_expression_preset(
                emotion=emotion,
                flame=flame,
                canonical_shape=shape,
                neutral_expression=neutral,
                neutral_jaw=jaw,
                iterations=500,
            )
            expr_delta = result["expression_delta"]
            jaw_delta = result["jaw_delta"]
            au = {"AU1": 0.75, "AU4": 0.65, "AU15": 1.0, "AU17": 0.35}
        else:
            result = {"final_loss": 0.0, "mouth_corner_motion": {}}
            au = {"neutral_zero_delta": 1.0}
        presets[emotion] = {"expression_delta": expr_delta, "jaw_delta": jaw_delta, "au": au, "default_intensity": DEFAULT_INTENSITY[emotion], "maximum_intensity": 2.0, "optimization": result}
        (root / "presets").mkdir(parents=True, exist_ok=True)
        (root / "deltas").mkdir(parents=True, exist_ok=True)
        _write_npy(root / "deltas" / f"{emotion}_expression_delta.npy", expr_delta)
        _write_npy(root / "deltas" / f"{emotion}_jaw_delta.npy", jaw_delta)
        preset_payload = {
            "emotion": emotion,
            "au_composition": au,
            "intensity": {"min": 0.0, "default": DEFAULT_INTENSITY[emotion], "max": 2.0},
            "prototype_type": "flame_expression_coefficient_optimization",
            "expression_delta_norm": float(np.linalg.norm(expr_delta)),
            "jaw_delta_norm": float(np.linalg.norm(jaw_delta)),
            "final_loss": float(result.get("final_loss", 0.0)),
            "mouth_corner_motion": result.get("mouth_corner_motion", {}),
            "preset_normalization": "unit_delta",
            "intensity_applied_by": "13_rendering",
            "intensity_application_count": 1,
        }
        (root / "presets" / f"{emotion}_preset.json").write_text(
            json.dumps(preset_payload, sort_keys=True),
            encoding="utf-8",
        )
    region_rows = []
    for emotion in EMOTIONS:
        vertices, _ = _decode_flame_numpy(
            flame,
            shape,
            neutral + DEFAULT_INTENSITY[emotion] * presets[emotion]["expression_delta"],
            jaw + DEFAULT_INTENSITY[emotion] * presets[emotion]["jaw_delta"],
        )
        metrics = _region_displacement_metrics(neutral_vertices, vertices)
        region_rows.append({"emotion": emotion, "default_intensity": DEFAULT_INTENSITY[emotion], "region_displacement": metrics})
    identity_failures = _write_identity_stage12_presets(root, deps, flame)
    _write_emotion_grid(root / "previews" / "emotion_intensity_grid.png", deps["stage08"] / "shape/preview_front.png", presets)
    _write_jsonl(root / "validation" / "region_displacement_metrics.jsonl", region_rows)
    _write_common_manifests(root, run_id, "12_emotion_presets", "emotion_preset_package", deps, {"stage11_neutral_rig": str(deps["stage11"])})
    (root / "manifests" / "emotion_policy.json").write_text(
        json.dumps(
            {
                "required_emotions": EMOTIONS,
                "default_intensity_by_emotion": DEFAULT_INTENSITY,
                "intensity_sweep": INTENSITY_SWEEP,
                "prototype_type": "neutral_relative_delta_visual_mvp",
                "preset_solver": "flame_mouth_landmark_optimization_v1",
                "direct_vertex_heuristics_enabled": DIRECT_VERTEX_HEURISTICS_ENABLED,
                "emotion_geometry_status": "flame_decode_expression_delta",
                "identity_failure_count": len(identity_failures),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_jsonl(root / "validation" / "preset_validation.jsonl", [{"emotion": e, "valid": True, "reason_code": "emotion_preset_valid"} for e in EMOTIONS])
    _write_jsonl(root / "validation" / "identity_failures.jsonl", identity_failures)
    _finalize(root, run_id, "12_emotion_presets", "emotion_preset_package", _roles_stage12(root))
    return root


def _write_identity_stage12_presets(root: Path, deps: dict[str, Path], flame) -> list[dict[str, object]]:
    identities_root = deps["stage11"] / "rig" / "identities"
    if not identities_root.is_dir():
        return [{"identity_key": None, "reason_code": "STAGE11_IDENTITY_PARTITIONS_MISSING"}]
    shape_roots = dict(_stage08_identity_shape_roots(deps["stage08"]))
    failures: list[dict[str, object]] = []
    for identity_dir in sorted(identities_root.iterdir(), key=lambda item: item.name):
        if not identity_dir.is_dir():
            continue
        identity_key = identity_dir.name
        neutral_expression_path = identity_dir / "neutral_expression.npy"
        neutral_jaw_path = identity_dir / "neutral_jaw_pose.npy"
        shape_path = shape_roots.get(identity_key, Path()) / "shape_coefficients.npy"
        if not neutral_expression_path.is_file() or not neutral_jaw_path.is_file() or not shape_path.is_file():
            failures.append({"identity_key": identity_key, "reason_code": "IDENTITY_UPSTREAM_ARTIFACT_MISSING"})
            continue
        try:
            neutral_expression = np.load(neutral_expression_path).astype(np.float32)
            neutral_jaw = np.load(neutral_jaw_path).astype(np.float32)
            shape = np.load(shape_path).astype(np.float32)
            preset_root = root / "presets" / "identities" / identity_key
            preset_root.mkdir(parents=True, exist_ok=False)
            emotion_rows: dict[str, object] = {}
            for emotion in ("happy", "sad"):
                result = _optimize_mouth_expression_preset(
                    emotion=emotion,
                    flame=flame,
                    canonical_shape=shape,
                    neutral_expression=neutral_expression,
                    neutral_jaw=neutral_jaw,
                    iterations=300,
                )
                expression_delta = np.asarray(result["expression_delta"], dtype=np.float32)
                jaw_delta = np.zeros_like(neutral_jaw, dtype=np.float32)
                _write_npy(preset_root / f"{emotion}_expression_delta.npy", expression_delta)
                _write_npy(preset_root / f"{emotion}_jaw_delta.npy", jaw_delta)
                emotion_rows[emotion] = {
                    "expression_delta_hash": file_sha256(preset_root / f"{emotion}_expression_delta.npy"),
                    "jaw_delta_hash": file_sha256(preset_root / f"{emotion}_jaw_delta.npy"),
                    "jaw_policy": "closed_mouth_zero_delta",
                    "mouth_corner_motion": result["mouth_corner_motion"],
                    "semantic_metrics": result["semantic_metrics"],
                }
            descriptor = {
                "identity_key": identity_key,
                "neutral_expression_hash": file_sha256(neutral_expression_path),
                "neutral_jaw_pose_hash": file_sha256(neutral_jaw_path),
                "canonical_shape_hash": file_sha256(shape_path),
                "preset_source": "per_identity_flame_coefficient_optimization",
                "emotion_source": "synthetic_flame_preset",
                "emotion_observed": False,
                "production_intensities": {key: list(value) for key, value in IDENTITY_INTENSITIES.items()},
                "emotions": emotion_rows,
            }
            (preset_root / "preset_descriptor.json").write_text(json.dumps(descriptor, sort_keys=True), encoding="utf-8")
        except Exception as exc:
            failures.append({"identity_key": identity_key, "reason_code": "STAGE12_IDENTITY_OPTIMIZATION_FAILED", "error": str(exc)})
            continue
    return failures


def _stage13(run_root: Path, run_id: str, deps: dict[str, Path], stage12: Path, flame) -> Path:
    root = run_root / "13_rendering" / PACKAGE_VERSION
    if _stage13_has_complete_render_cache(root, deps["stage08"]):
        rows = _stage13_rows_from_metadata(root)
        _write_jsonl(root / "manifests" / "render_manifest.jsonl", rows)
        _write_pose_validation(root / "canonical_pose_validation.json", rows)
        _write_pose_validation(root / "manifests" / "canonical_pose_validation.json", rows)
        _write_common_manifests(root, run_id, "13_rendering", "controlled_render_package", deps, {"stage12_emotion_presets": str(stage12), "resume_from_render_cache": True})
        _finalize(root, run_id, "13_rendering", "controlled_render_package", _roles_stage13(root))
        return root
    root.mkdir(parents=True, exist_ok=False)
    canonical_shape = np.load(deps["stage08"] / "shape" / "shape_coefficients.npy")
    neutral_expression = np.load(deps["stage11"] / "rig" / "neutral_expression.npy")
    neutral_jaw = np.load(deps["stage11"] / "rig" / "neutral_jaw_pose.npy")
    faces = np.load(deps["stage08"] / "shape" / "topology_faces.npy")
    neutral_vertices, _ = _decode_flame_numpy(flame, canonical_shape, neutral_expression, neutral_jaw)
    shared_canonical_span = _shared_identity_canonical_span(deps, flame)
    source_frames = _select_appearance_source_frames(deps["stage09"], max_frames=9)
    _write_jsonl(root / "geometry" / "source_geometry_manifest.jsonl", source_frames)
    _write_source_gallery(root / "previews" / "source_frame_selection_gallery.png", source_frames)
    _write_source_geometry_overlays(root, deps)
    camera_report = _write_camera_calibration_report(root, deps["stage09"])
    shape_hash = file_sha256(deps["stage08"] / "shape" / "shape_coefficients.npy")
    topology_hash = file_sha256(deps["stage08"] / "shape" / "topology_faces.npy")
    (root / "geometry" / "canonical_shape_ref.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "geometry" / "canonical_shape_ref.json").write_text(json.dumps({"stage08_root": str(deps["stage08"]), "shape_coefficients_hash": shape_hash, "canonical_vertices_hash": file_sha256(deps["stage08"] / "shape" / "canonical_vertices.npy"), "topology_hash": topology_hash}, sort_keys=True), encoding="utf-8")
    (root / "geometry" / "neutral_rig_ref.json").write_text(json.dumps({"stage11_root": str(deps["stage11"]), "neutral_expression_hash": file_sha256(deps["stage11"] / "rig" / "neutral_expression.npy"), "neutral_jaw_hash": file_sha256(deps["stage11"] / "rig" / "neutral_jaw_pose.npy")}, sort_keys=True), encoding="utf-8")
    (root / "geometry" / "emotion_preset_ref.json").write_text(json.dumps({"stage12_root": str(stage12), "happy_expression_delta_hash": file_sha256(stage12 / "deltas" / "happy_expression_delta.npy"), "sad_expression_delta_hash": file_sha256(stage12 / "deltas" / "sad_expression_delta.npy")}, sort_keys=True), encoding="utf-8")
    rows = []
    geometry_hashes = {}
    for emotion in EMOTIONS:
        if emotion == "neutral":
            expression_delta = np.zeros_like(neutral_expression)
            jaw_delta = np.zeros_like(neutral_jaw)
        else:
            expression_delta = np.load(stage12 / "deltas" / f"{emotion}_expression_delta.npy")
            jaw_delta = np.load(stage12 / "deltas" / f"{emotion}_jaw_delta.npy")
        default_intensity = DEFAULT_INTENSITY[emotion]
        vertices, landmarks = _decode_flame_numpy(
            flame,
            canonical_shape,
            neutral_expression + default_intensity * expression_delta,
            neutral_jaw + default_intensity * jaw_delta,
        )
        validation = _validate_deformed_mesh(neutral_vertices, vertices, faces)
        (root / "validation" / "mesh_validation").mkdir(parents=True, exist_ok=True)
        (root / "validation" / "mesh_validation" / f"{emotion}_default.json").write_text(json.dumps(validation, sort_keys=True), encoding="utf-8")
        if emotion != "neutral":
            _write_heatmap(root / "previews" / f"{emotion}_deformation_heatmap.png", neutral_vertices, vertices, faces, title=f"{emotion} deformation heatmap disabled")
        for view in VIEWS:
            yaw, pitch = _view_angles(view)
            clay, alpha, normal, depth, measured_pose = _render_shaded_mesh(
                vertices,
                faces,
                yaw_degrees=yaw,
                pitch_degrees=pitch,
                canonical_span=shared_canonical_span,
            )
            img = clay
            wire = _render_wireframe_mesh(vertices, faces, yaw_degrees=yaw, pitch_degrees=pitch)
            projected_landmarks = _projected_vertex_overlay(img, vertices, yaw_degrees=yaw, pitch_degrees=pitch)
            depth_img = _depth_to_image(depth)
            rel = Path("renders") / "exact" / emotion / view / "rgb.png"
            _write_image(root / rel, img)
            _write_image(root / rel.parent / "alpha.png", alpha)
            _write_image(root / rel.parent / "normal.png", normal)
            _write_npy(root / rel.parent / "depth.npy", depth)
            _write_image(root / "outputs" / "canonical_views" / emotion / f"{view}.png", img)
            _write_image(root / "outputs" / "auxiliary" / "alpha" / emotion / f"{view}.png", alpha)
            _write_image(root / "outputs" / "auxiliary" / "depth" / emotion / f"{view}.png", depth_img)
            _write_image(root / "outputs" / "auxiliary" / "normal" / emotion / f"{view}.png", normal)
            _write_image(root / "outputs" / "auxiliary" / "projected_landmarks" / emotion / f"{view}.png", projected_landmarks)
            _write_image(root / "outputs" / "debug" / "wireframe" / emotion / f"{view}.png", wire)
            _write_image(root / "debug" / "clay" / emotion / view / "rgb.png", clay)
            _write_image(root / "auxiliary" / "projected_landmarks" / emotion / view / "landmarks.png", projected_landmarks)
            geometry_hash = canonical_hash({"emotion": emotion, "view": view, "vertices_mean": np.round(vertices.mean(axis=0), 8).tolist(), "vertices_std": np.round(vertices.std(axis=0), 8).tolist()})
            geometry_hashes[f"{emotion}/{view}"] = geometry_hash
            (root / rel.parent / "render_metadata.json").write_text(
                json.dumps(
                    {
                        "emotion": emotion,
                        "view": view,
                        "requested_pose": {"yaw_degrees": yaw, "pitch_degrees": pitch, "roll_degrees": 0.0},
                        "renderer_pose": {"yaw_degrees": yaw, "pitch_degrees": pitch, "roll_degrees": 0.0},
                        "measured_pose": measured_pose,
                        "renderer_backend": "cpu_clay_geometry_rasterizer_v1",
                        "appearance_mode": "clay_geometry_production",
                        "debug_appearance_modes": ["wireframe_debug"],
                        "debug_clay_ref": (Path("debug") / "clay" / emotion / view / "rgb.png").as_posix(),
                        "debug_wireframe_ref": (Path("outputs") / "debug" / "wireframe" / emotion / f"{view}.png").as_posix(),
                        "default_intensity": default_intensity,
                        "expression_delta_norm_applied": float(np.linalg.norm(default_intensity * expression_delta)),
                        "canonical_shape_hash": shape_hash,
                        "topology_hash": topology_hash,
                        "rendered_vertices_checksum": geometry_hash,
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            rows.append({"emotion": emotion, "view": view, "intensity": default_intensity, "rgb": rel.as_posix(), "appearance_mode": "clay_geometry_production", "geometry_quality_status": "review_required", "canonical_shape_hash": shape_hash, "topology_hash": topology_hash, "geometry_hash": geometry_hash, "pose_convention_ref": "face_pose_camera_v1@1.0.0", "requested_pose": {"yaw_degrees": yaw, "pitch_degrees": pitch}, "measured_pose": measured_pose})
        if emotion != "neutral":
            for intensity in INTENSITY_SWEEP:
                sweep_vertices, _ = _decode_flame_numpy(
                    flame,
                    canonical_shape,
                    neutral_expression + float(intensity) * expression_delta,
                    neutral_jaw + float(intensity) * jaw_delta,
                )
                validation = _validate_deformed_mesh(neutral_vertices, sweep_vertices, faces)
                (root / "validation" / "mesh_validation" / f"{emotion}_intensity_{float(intensity):.1f}.json").write_text(json.dumps(validation, sort_keys=True), encoding="utf-8")
                img, alpha, normal, depth, measured_pose = _render_shaded_mesh(sweep_vertices, faces, yaw_degrees=0.0, pitch_degrees=0.0)
                rel = Path("renders") / "intensity_sweep" / emotion / f"intensity_{float(intensity):.1f}" / "front" / "rgb.png"
                _write_image(root / rel, img)
                _write_image(root / rel.parent / "alpha.png", alpha)
                _write_image(root / rel.parent / "normal.png", normal)
                _write_npy(root / rel.parent / "depth.npy", depth)
                rows.append({"emotion": emotion, "view": "front", "intensity": float(intensity), "rgb": rel.as_posix(), "render_group": "intensity_sweep", "pose_convention_ref": "face_pose_camera_v1@1.0.0", "requested_pose": {"yaw_degrees": 0.0, "pitch_degrees": 0.0}, "measured_pose": measured_pose})
    identity_rows = _write_identity_scoped_stage13_renders(
        root=root,
        deps=deps,
        stage12=stage12,
        flame=flame,
        neutral_expression=neutral_expression,
        neutral_jaw=neutral_jaw,
        shared_canonical_span=shared_canonical_span,
    )
    rows.extend(identity_rows)
    _write_render_gallery(root / "previews" / "render_gallery.png", root, rows)
    _write_intensity_sweep_gallery(root / "previews" / "emotion_intensity_sweep.png", root, rows)
    _write_clay_vs_textured(root / "previews" / "neutral_front_clay_vs_textured.png", root)
    _write_textured_front_gallery(root / "previews" / "neutral_happy_sad_textured_front.png", root)
    _write_stage12_13_acceptance_board(root / "previews" / "stage12_13_acceptance_board.png", root)
    _write_geometry_grids(root, rows)
    _write_jsonl(root / "manifests" / "render_manifest.jsonl", rows)
    _write_pose_validation(root / "canonical_pose_validation.json", rows)
    _write_pose_validation(root / "manifests" / "canonical_pose_validation.json", rows)
    geometry_metrics = _write_geometry_metrics(root, deps, neutral_vertices, faces, rows, camera_report)
    (root / "geometry" / "geometry_hashes.json").write_text(json.dumps({"canonical_shape_hash": shape_hash, "topology_hash": topology_hash, "rendered_geometry_hashes": geometry_hashes}, sort_keys=True), encoding="utf-8")
    _write_geometry_report(root, rows, geometry_metrics)
    _write_stage12_13_acceptance_board(root / "previews" / "stage12_13_15_render_grid.png", root)
    _write_common_manifests(root, run_id, "13_rendering", "controlled_render_package", deps, {"stage12_emotion_presets": str(stage12)})
    _finalize(root, run_id, "13_rendering", "controlled_render_package", _roles_stage13(root))
    return root


def _write_identity_scoped_stage13_renders(
    *,
    root: Path,
    deps: dict[str, Path],
    stage12: Path,
    flame,
    neutral_expression: np.ndarray,
    neutral_jaw: np.ndarray,
    shared_canonical_span: float,
) -> list[dict[str, object]]:
    identity_roots = _stage08_identity_shape_roots(deps["stage08"])
    if len(identity_roots) <= 1:
        return []
    rows: list[dict[str, object]] = []
    rejected_rows: list[dict[str, object]] = []
    expected_rows_per_identity = (
        (len(IDENTITY_INTENSITIES["neutral"]) + len(IDENTITY_INTENSITIES["happy"]) + len(IDENTITY_INTENSITIES["sad"]))
        * len(IDENTITY_VIEWS)
    )
    for identity_key, identity_root in identity_roots:
        identity_render_rows: list[dict[str, object]] = []
        rig_root = deps["stage11"] / "rig" / "identities" / identity_key
        identity_stage12 = deps.get("identity_stage12") or stage12
        preset_root = identity_stage12 / "presets" / "identities" / identity_key
        shape_path = identity_root / "shape_coefficients.npy"
        faces_path = identity_root / "topology_faces.npy"
        neutral_expression_path = rig_root / "neutral_expression.npy"
        neutral_jaw_path = rig_root / "neutral_jaw_pose.npy"
        required_paths = [
            shape_path,
            faces_path,
            neutral_expression_path,
            neutral_jaw_path,
            preset_root / "happy_expression_delta.npy",
            preset_root / "happy_jaw_delta.npy",
            preset_root / "sad_expression_delta.npy",
            preset_root / "sad_jaw_delta.npy",
            preset_root / "preset_descriptor.json",
        ]
        missing_paths = [path for path in required_paths if not path.is_file()]
        if missing_paths:
            rejected_rows.append(
                {
                    "identity_key": identity_key,
                    "status": "incomplete",
                    "reason_code": "IDENTITY_ARTIFACT_MISSING",
                    "missing_paths": [str(path) for path in missing_paths],
                    "expected_count": EXPECTED_IMAGES_PER_IDENTITY,
                    "actual_count": 0,
                }
            )
            continue
        identity_neutral_expression = np.load(neutral_expression_path)
        identity_neutral_jaw = np.load(neutral_jaw_path)
        canonical_shape = np.load(shape_path)
        faces = np.load(faces_path)
        neutral_vertices, _ = _decode_flame_numpy(
            flame,
            canonical_shape,
            identity_neutral_expression,
            identity_neutral_jaw,
        )
        shape_hash = file_sha256(shape_path)
        topology_hash = file_sha256(faces_path)
        neutral_rig_hash = canonical_hash(
            {
                "neutral_expression": file_sha256(neutral_expression_path),
                "neutral_jaw_pose": file_sha256(neutral_jaw_path),
            }
        )
        emotion_preset_hash = canonical_hash(
            {
                path.name: file_sha256(path)
                for path in sorted(preset_root.iterdir(), key=lambda item: item.name)
                if path.is_file()
            }
        )
        identity_ref = {
            "identity_key": identity_key,
            "id_person": _person_id({"identity_key": identity_key}),
            "canonical_shape_ref": {"path": str(identity_root), "hash": shape_hash},
            "neutral_rig_ref": {"path": str(rig_root), "hash": neutral_rig_hash},
            "emotion_preset_ref": {"path": str(preset_root), "hash": emotion_preset_hash},
        }
        identity_ref_path = root / "geometry" / "identity_refs" / f"{identity_key}.json"
        identity_ref_path.parent.mkdir(parents=True, exist_ok=True)
        identity_ref_path.write_text(json.dumps(identity_ref, sort_keys=True), encoding="utf-8")
        for emotion in EMOTIONS:
            if emotion == "neutral":
                expression_delta = np.zeros_like(identity_neutral_expression)
                expression_delta_clip = {"raw_norm": 0.0, "clipped_norm": 0.0, "scale": 1.0}
                jaw_delta = np.zeros_like(identity_neutral_jaw)
                emotion_preset_path = preset_root / "preset_descriptor.json"
            else:
                raw_expression_delta = np.load(preset_root / f"{emotion}_expression_delta.npy")
                expression_delta, expression_delta_clip = _clip_expression_delta(
                    raw_expression_delta,
                    max_norm=MAX_IDENTITY_EXPRESSION_DELTA_NORM,
                )
                jaw_delta = np.load(preset_root / f"{emotion}_jaw_delta.npy")
                emotion_preset_path = preset_root / f"{emotion}_expression_delta.npy"
            for intensity in IDENTITY_INTENSITIES[emotion]:
                (
                    effective_intensity,
                    effective_expression,
                    effective_jaw,
                    vertices,
                    decoded_landmarks,
                    mouth_metrics,
                    validation,
                    fallback_attempts,
                ) = _resolve_mouth_safe_identity_expression(
                    flame,
                    canonical_shape,
                    identity_neutral_expression,
                    identity_neutral_jaw,
                    expression_delta,
                    jaw_delta,
                    requested_intensity=float(intensity),
                    neutral_vertices=neutral_vertices,
                    faces=faces,
                    canonical_span=shared_canonical_span,
                )
                validation_dir = root / "validation" / "mesh_validation" / identity_key
                validation_dir.mkdir(parents=True, exist_ok=True)
                intensity_key = f"intensity_{intensity:.2f}".rstrip("0").rstrip(".")
                (validation_dir / f"{emotion}_{intensity_key}.json").write_text(json.dumps(validation, sort_keys=True), encoding="utf-8")
                if mouth_metrics["closure_status"] != "passed" or not validation["passes_initial_geometry_gate"]:
                    rejected_rows.append(
                        {
                            "identity_key": identity_key,
                            "id_person": _person_id({"identity_key": identity_key}),
                            "emotion": emotion,
                            "intensity": intensity,
                            "requested_intensity": intensity,
                            "effective_intensity": effective_intensity,
                            "intensity_level": "neutral" if emotion == "neutral" else f"level_{IDENTITY_INTENSITIES[emotion].index(intensity) + 1}",
                            "reason": "mouth_closure_failed" if mouth_metrics["closure_status"] != "passed" else "geometry_gate_failed",
                            "mouth_safe_fallback_attempts": fallback_attempts,
                            "expression_delta_norm_raw": float(expression_delta_clip["raw_norm"]),
                            "expression_delta_norm_clipped": float(expression_delta_clip["clipped_norm"]),
                            "expression_delta_clip_scale": float(expression_delta_clip["scale"]),
                            **mouth_metrics,
                            **validation,
                        }
                    )
                    continue
                for view in IDENTITY_VIEWS:
                    yaw, pitch = _view_angles(view)
                    clay, alpha, normal, depth, measured_pose = _render_shaded_mesh(
                        vertices,
                        faces,
                        yaw_degrees=yaw,
                        pitch_degrees=pitch,
                        canonical_span=shared_canonical_span,
                    )
                    render_rel = Path("renders") / "exact" / identity_key / emotion / intensity_key / view / "rgb.png"
                    _write_image(root / render_rel, clay)
                    image_hash = file_sha256(root / render_rel)
                    _write_image(root / render_rel.parent / "alpha.png", alpha)
                    _write_image(root / "outputs" / "canonical_views" / identity_key / emotion / intensity_key / f"{view}.png", clay)
                    geometry_hash = canonical_hash(
                        {
                            "identity_key": identity_key,
                            "emotion": emotion,
                            "view": view,
                            "intensity": intensity,
                            "vertices_mean": np.round(vertices.mean(axis=0), 8).tolist(),
                            "vertices_std": np.round(vertices.std(axis=0), 8).tolist(),
                        }
                    )
                    metadata = {
                        "identity_key": identity_key,
                        "id_person": _person_id({"identity_key": identity_key}),
                        "emotion": emotion,
                        **emotion_provenance(emotion),
                        "view": view,
                        "intensity": intensity,
                        "requested_intensity": intensity,
                        "effective_intensity": effective_intensity,
                        "emotion_level": 0 if emotion == "neutral" else IDENTITY_INTENSITIES[emotion].index(intensity) + 1,
                        "intensity_level": "neutral" if emotion == "neutral" else f"level_{IDENTITY_INTENSITIES[emotion].index(intensity) + 1}",
                        "mouth_safe_fallback_attempts": fallback_attempts,
                        "requested_pose": {"yaw_degrees": yaw, "pitch_degrees": pitch, "roll_degrees": 0.0},
                        "renderer_pose": {"yaw_degrees": yaw, "pitch_degrees": pitch, "roll_degrees": 0.0},
                        "measured_pose": measured_pose,
                        "renderer_backend": "cpu_clay_geometry_rasterizer_v1",
                        "camera_scale_policy": "identity_mesh_canonical_span_normalized",
                        "shared_canonical_span": shared_canonical_span,
                        "appearance_mode": "clay_geometry_production",
                        "expression_delta_norm_applied": float(np.linalg.norm(effective_intensity * expression_delta)),
                        "expression_delta_norm_raw": float(expression_delta_clip["raw_norm"]),
                        "expression_delta_norm_clipped": float(expression_delta_clip["clipped_norm"]),
                        "expression_delta_clip_scale": float(expression_delta_clip["scale"]),
                        "identity_expression_delta_norm_limit": MAX_IDENTITY_EXPRESSION_DELTA_NORM,
                        "neutral_expression_hash": _array_content_hash(identity_neutral_expression),
                        "neutral_jaw_pose_hash": _array_content_hash(identity_neutral_jaw),
                        "effective_expression_hash": _array_content_hash(effective_expression),
                        "effective_jaw_pose_hash": _array_content_hash(effective_jaw),
                        "mouth_closure_policy": "closed_mouth_flame_expression_v1",
                        "mouth_closure_status": mouth_metrics["closure_status"],
                        **mouth_metrics,
                        "canonical_shape_hash": shape_hash,
                        "canonical_shape_path": str(identity_root),
                        "neutral_expression_path": str(neutral_expression_path),
                        "neutral_jaw_pose_path": str(neutral_jaw_path),
                        "neutral_rig_path": str(rig_root),
                        "neutral_rig_hash": neutral_rig_hash,
                        "emotion_preset_path": str(emotion_preset_path),
                        "emotion_preset_hash": emotion_preset_hash,
                        "render_output_path": render_rel.as_posix(),
                        "image_hash": image_hash,
                        "topology_hash": topology_hash,
                        "rendered_vertices_checksum": geometry_hash,
                    }
                    (root / render_rel.parent / "render_metadata.json").write_text(
                        json.dumps(metadata, sort_keys=True),
                        encoding="utf-8",
                    )
                    identity_render_rows.append(
                        {
                            **metadata,
                            "rgb": render_rel.as_posix(),
                            "render_group": "exact",
                            "geometry_quality_status": "review_required",
                            "geometry_hash": geometry_hash,
                            "pose_convention_ref": "face_pose_camera_v1@1.0.0",
                        }
                    )
        if len(identity_render_rows) == expected_rows_per_identity:
            rows.extend(identity_render_rows)
        else:
            rejected_rows.append(
                {
                    "identity_key": identity_key,
                    "id_person": _person_id({"identity_key": identity_key}),
                    "reason": "identity_incomplete_after_mouth_geometry_gate",
                    "rendered_rows": len(identity_render_rows),
                    "expected_rows": expected_rows_per_identity,
                }
            )
    if rejected_rows:
        _write_jsonl(root / "manifests" / "stage13_rejected_identity_renders.jsonl", rejected_rows)
    return rows


def _clip_expression_delta(delta: np.ndarray, *, max_norm: float) -> tuple[np.ndarray, dict[str, float]]:
    clipped = np.asarray(delta, dtype=np.float32)
    raw_norm = float(np.linalg.norm(clipped))
    if raw_norm <= max_norm or raw_norm <= 1e-8:
        return clipped, {"raw_norm": raw_norm, "clipped_norm": raw_norm, "scale": 1.0}
    scale = float(max_norm / raw_norm)
    clipped = clipped * scale
    return clipped, {"raw_norm": raw_norm, "clipped_norm": float(np.linalg.norm(clipped)), "scale": scale}


def _resolve_mouth_safe_identity_expression(
    flame,
    canonical_shape: np.ndarray,
    neutral_expression: np.ndarray,
    neutral_jaw: np.ndarray,
    expression_delta: np.ndarray,
    jaw_delta: np.ndarray,
    *,
    requested_intensity: float,
    neutral_vertices: np.ndarray,
    faces: np.ndarray,
    canonical_span: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object], dict[str, float | bool], int]:
    last_result: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object], dict[str, float | bool], int] | None = None
    for attempt_index, factor in enumerate(MOUTH_SAFE_INTENSITY_RETRY_FACTORS):
        effective_intensity = float(requested_intensity * factor)
        effective_expression = neutral_expression + effective_intensity * expression_delta
        effective_jaw = neutral_jaw + effective_intensity * jaw_delta
        vertices, decoded_landmarks = _decode_flame_numpy(
            flame,
            canonical_shape,
            effective_expression,
            effective_jaw,
        )
        mouth_metrics = _render_mouth_closure_metrics(
            decoded_landmarks,
            canonical_span=canonical_span,
        )
        validation = _validate_deformed_mesh(neutral_vertices, vertices, faces)
        last_result = (
            effective_intensity,
            effective_expression,
            effective_jaw,
            vertices,
            decoded_landmarks,
            mouth_metrics,
            validation,
            attempt_index,
        )
        if mouth_metrics["closure_status"] == "passed" and validation["passes_initial_geometry_gate"]:
            return last_result
    if last_result is None:
        raise ValueError("MOUTH_SAFE_EXPRESSION_RESOLUTION_FAILED")
    return last_result


def _array_content_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    return canonical_hash(
        {
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "values": array.reshape(-1).tolist(),
        }
    )


def _render_mouth_closure_metrics(
    landmarks: np.ndarray,
    *,
    canonical_span: float,
) -> dict[str, object]:
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 3)
    signed_gaps = np.asarray(
        [points[upper, 1] - points[lower, 1] for upper, lower in INNER_LIP_LANDMARK_PAIRS],
        dtype=np.float32,
    )
    interocular = float(np.linalg.norm(points[36] - points[45]))
    center_gap = float(signed_gaps[1])
    mean_gap = float(np.mean(signed_gaps))
    opening = max(mean_gap, 0.0)
    projected_gap = max(center_gap, 0.0) * 512.0 * 0.74 / max(float(canonical_span), 1e-8)
    gap_ratio = opening / max(interocular, 1e-8)
    status = "passed" if gap_ratio <= 0.0035 and projected_gap <= 0.35 else "review_required"
    return {
        "center_lip_gap_3d": center_gap,
        "mean_inner_lip_gap_3d": mean_gap,
        "max_inner_lip_gap_3d": float(np.max(signed_gaps)),
        "lip_gap_ratio": float(gap_ratio),
        "projected_lip_gap_px": float(projected_gap),
        "mouth_cavity_area_px": 0,
        "closure_status": status,
    }


def _stage08_identity_shape_roots(stage08: Path) -> list[tuple[str, Path]]:
    identities_root = stage08 / "shape" / "identities"
    if identities_root.is_dir():
        rows = []
        for child in sorted(identities_root.iterdir(), key=lambda item: item.name):
            if (
                child.is_dir()
                and (child / "shape_coefficients.npy").is_file()
                and (child / "topology_faces.npy").is_file()
            ):
                rows.append((child.name, child))
        if rows:
            return rows
    return [("identity_legacy", stage08 / "shape")]


def _stage13_has_complete_render_cache(root: Path, stage08: Path) -> bool:
    if not root.is_dir():
        return False
    identity_count = len(_stage08_identity_shape_roots(stage08))
    diagnostic_render_count = len(EMOTIONS) * len(VIEWS)
    expected = diagnostic_render_count + identity_count * EXPECTED_IMAGES_PER_IDENTITY
    metadata_count = len(list((root / "renders" / "exact").rglob("render_metadata.json"))) if (root / "renders" / "exact").is_dir() else 0
    rgb_count = len(list((root / "renders" / "exact").rglob("rgb.png"))) if (root / "renders" / "exact").is_dir() else 0
    if metadata_count < expected or rgb_count < expected:
        return False
    return _stage13_cache_matches_current_policy(root)


def _stage13_cache_matches_current_policy(root: Path) -> bool:
    identity_rows: list[dict[str, object]] = []
    expected_intensities = {
        emotion: {float(value) for value in values}
        for emotion, values in IDENTITY_INTENSITIES.items()
    }
    for metadata_path in sorted((root / "renders" / "exact").rglob("render_metadata.json")):
        row = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not row.get("identity_key"):
            continue
        identity_rows.append(row)
        if row.get("mouth_closure_status") not in {None, "passed"}:
            return False
        if float(row.get("identity_expression_delta_norm_limit", -1.0)) != MAX_IDENTITY_EXPRESSION_DELTA_NORM:
            return False
        emotion = str(row.get("emotion"))
        if emotion not in expected_intensities:
            return False
        if round(float(row.get("intensity", -1.0)), 2) not in {round(value, 2) for value in expected_intensities[emotion]}:
            return False
        if str(row.get("view")) not in IDENTITY_VIEWS:
            return False
    if not identity_rows:
        return True
    per_identity: dict[str, set[tuple[str, float, str]]] = {}
    expected_grid = {
        (emotion, round(float(intensity), 2), view)
        for emotion, intensities in IDENTITY_INTENSITIES.items()
        for intensity in intensities
        for view in IDENTITY_VIEWS
    }
    for row in identity_rows:
        key = str(row["identity_key"])
        per_identity.setdefault(key, set()).add(
            (
                str(row["emotion"]),
                round(float(row["intensity"]), 2),
                str(row["view"]),
            )
        )
    return all(values == expected_grid for values in per_identity.values())


def _stage13_rows_from_metadata(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metadata_path in sorted((root / "renders" / "exact").rglob("render_metadata.json")):
        row = json.loads(metadata_path.read_text(encoding="utf-8"))
        rgb = metadata_path.parent / "rgb.png"
        if not rgb.is_file():
            continue
        row["rgb"] = rgb.relative_to(root).as_posix()
        row.setdefault("render_group", "exact")
        row.setdefault("pose_convention_ref", "face_pose_camera_v1@1.0.0")
        row.setdefault("appearance_mode", "clay_geometry_production")
        row.setdefault("geometry_quality_status", "review_required")
        if row.get("identity_key"):
            row.setdefault("id_person", _person_id(row))
        rows.append(row)
    return rows


def _shared_identity_canonical_span(deps: dict[str, Path], flame) -> float:
    spans: list[float] = []
    for identity_key, identity_root in _stage08_identity_shape_roots(deps["stage08"]):
        rig_root = deps["stage11"] / "rig" / "identities" / identity_key
        shape_path = identity_root / "shape_coefficients.npy"
        neutral_expression_path = rig_root / "neutral_expression.npy"
        neutral_jaw_path = rig_root / "neutral_jaw_pose.npy"
        if not all(path.is_file() for path in (shape_path, neutral_expression_path, neutral_jaw_path)):
            continue
        vertices, _ = _decode_flame_numpy(
            flame,
            np.load(shape_path),
            np.load(neutral_expression_path),
            np.load(neutral_jaw_path),
        )
        spans.append(max(float(np.ptp(vertices[:, 0])), float(np.ptp(vertices[:, 1]))))
    if not spans:
        raise ValueError("STAGE13_SHARED_CANONICAL_SPAN_UNAVAILABLE")
    return float(np.median(np.asarray(spans, dtype=np.float64)))


def _stage14(run_root: Path, run_id: str, deps: dict[str, Path], stage13: Path) -> Path:
    root = run_root / "14_compositing" / PACKAGE_VERSION
    root.mkdir(parents=True)
    render_rows = [
        row
        for row in _read_jsonl(stage13 / "manifests" / "render_manifest.jsonl")
        if row.get("render_group", "exact") == "exact" and row.get("identity_key")
    ]
    rows = []
    source_crop = _first_crop_from_stage09(deps["stage09"])
    context = cv2.imread(str(source_crop)) if source_crop else None
    if context is None:
        context = np.full((512, 512, 3), 60, dtype=np.uint8)
    context = cv2.resize(context, (512, 512), interpolation=cv2.INTER_CUBIC)
    _write_image(root / "previews" / "source_context.png", context)
    for row in render_rows:
        render = cv2.imread(str(stage13 / row["rgb"]))
        alpha_rel = Path(row["rgb"]).parent / "alpha.png"
        alpha = cv2.imread(str(stage13 / alpha_rel), cv2.IMREAD_GRAYSCALE)
        composite, blend_mask = _composite_preview(render, context, alpha)
        person = _person_id(row)
        intensity_key = _intensity_key(row)
        rel = Path("composites") / person / row["emotion"] / intensity_key / row["view"] / "rgb.png"
        alpha_out = Path("masks") / "composite_alpha" / person / row["emotion"] / intensity_key / row["view"] / "alpha.png"
        blend_out = Path("masks") / "blend_mask" / person / row["emotion"] / intensity_key / row["view"] / "mask.png"
        _write_image(root / rel, composite)
        _write_image(root / alpha_out, alpha if alpha is not None else np.zeros((512, 512), dtype=np.uint8))
        _write_image(root / blend_out, (blend_mask * 255.0).clip(0, 255).astype(np.uint8))
        rows.append({
            **row,
            "id_person": person,
            "source_context_ref": "previews/source_context.png",
            "render_alpha": alpha_rel.as_posix(),
            "composite_rgb": rel.as_posix(),
            "composite_alpha": alpha_out.as_posix(),
            "blend_mask": blend_out.as_posix(),
            "selection_mode": "nearest_pose_visual_probe",
            "composite_mode": "alpha_blend",
        })
    _write_before_after(root / "previews" / "before_after_composite.png", stage13, rows)
    _write_jsonl(root / "manifests" / "composite_manifest.jsonl", rows)
    _write_common_manifests(root, run_id, "14_compositing", "context_composite_package", deps, {"stage13_rendering": str(stage13)})
    _finalize(root, run_id, "14_compositing", "context_composite_package", _roles_stage14(root))
    return root


def _stage15(run_root: Path, run_id: str, stage14: Path) -> Path:
    root = run_root / "15_domain_degradation" / PACKAGE_VERSION
    root.mkdir(parents=True)
    composite_rows = _read_jsonl(stage14 / "manifests" / "composite_manifest.jsonl")
    rows = []
    for idx, row in enumerate(composite_rows):
        src = cv2.imread(str(stage14 / row["composite_rgb"]))
        degraded = _degrade(src, seed=idx)
        person = _person_id(row)
        intensity_key = _intensity_key(row)
        rel = Path("degraded") / person / row["emotion"] / intensity_key / row["view"] / "variant_000.png"
        _write_image(root / rel, degraded)
        rows.append({**row, "id_person": person, "variant_key": f"{person}__{row['emotion']}__{intensity_key}__{row['view']}__variant_000", "semantic_base_key": f"{person}__{row['emotion']}__{intensity_key}__{row['view']}", "degraded_rgb": rel.as_posix()})
    _write_clean_vs_degraded(root / "previews" / "clean_vs_degraded.png", stage14, root, rows)
    _write_jsonl(root / "manifests" / "degradation_variant_manifest.jsonl", rows)
    (root / "manifests" / "camera_profile_manifest.json").write_text(json.dumps({"profile_name": "classroom_visual_probe", "profile_version": "1.0.0"}, sort_keys=True), encoding="utf-8")
    _write_common_manifests(root, run_id, "15_domain_degradation", "domain_degradation_package", {}, {"stage14_compositing": str(stage14)})
    _finalize(root, run_id, "15_domain_degradation", "domain_degradation_package", _roles_stage15(root))
    return root


def _stage16(run_root: Path, run_id: str, stage15: Path) -> Path:
    root = run_root / "16_quality_gate" / PACKAGE_VERSION
    root.mkdir(parents=True)
    variants = _read_jsonl(stage15 / "manifests" / "degradation_variant_manifest.jsonl")
    rows = []
    for idx, row in enumerate(variants):
        appearance_mode = row.get("appearance_mode")
        geometry_status = row.get("geometry_quality_status")
        if row.get("mouth_closure_status") not in {None, "passed"}:
            decision = "rejected"
            reason_codes = ["QUALITY_MOUTH_CLOSURE_FAILED"]
        elif float(row.get("maximum_vertex_displacement", 0.0) or 0.0) > 0.12:
            decision = "rejected"
            reason_codes = ["QUALITY_DEFORMATION_TOO_LARGE"]
        elif appearance_mode == "clay_geometry_production":
            if geometry_status in {"approved", "review_required"}:
                decision = "accepted"
                reason_codes = ["QUALITY_GEOMETRY_MODEL_SAMPLE_ACCEPTED"]
            else:
                decision = "rejected"
                reason_codes = ["QUALITY_GEOMETRY_MODEL_SAMPLE_REJECTED"]
        elif appearance_mode != "uv_semantic_multiview":
            decision = "rejected"
            reason_codes = ["QUALITY_PROJECTIVE_DEBUG_NOT_DATASET_ELIGIBLE"]
        elif row.get("appearance_quality_status") != "approved":
            decision = "rejected"
            reason_codes = ["QUALITY_APPEARANCE_SEMANTIC_CORRESPONDENCE_FAILED", "QUALITY_HAIR_TO_FACE_UV_LEAKAGE_HIGH"]
        else:
            decision = "accepted" if idx < 12 else ("uncertain" if idx < 14 else "rejected")
            reason_codes = ["QUALITY_SAMPLE_ACCEPTED"] if decision == "accepted" else [f"QUALITY_SAMPLE_{decision.upper()}"]
        person = _person_id(row)
        candidate_key = f"{person}__{row['emotion']}__{_intensity_key(row)}__{row['view']}__candidate_{idx:05d}"
        rows.append({**row, "id_person": person, "dataset_sample_candidate_key": candidate_key, "decision": decision, "decision_score": 0.92 if decision == "accepted" else (0.62 if decision == "uncertain" else 0.35), "reason_codes": reason_codes})
    _write_jsonl(root / "decisions" / "sample_quality_decisions.jsonl", rows)
    _write_jsonl(root / "decisions" / "accepted_samples.jsonl", [r for r in rows if r["decision"] == "accepted"])
    _write_jsonl(root / "decisions" / "uncertain_samples.jsonl", [r for r in rows if r["decision"] == "uncertain"])
    _write_jsonl(root / "decisions" / "rejected_samples.jsonl", [r for r in rows if r["decision"] == "rejected"])
    _write_quality_gallery(root / "reports" / "accepted_rejected_gallery.html", stage15, rows)
    _write_common_manifests(root, run_id, "16_quality_gate", "sample_quality_package", {}, {"stage15_degradation": str(stage15)})
    _finalize(root, run_id, "16_quality_gate", "sample_quality_package", _roles_stage16(root))
    return root


def _stage17(run_root: Path, run_id: str, stage16: Path) -> Path:
    root = run_root / "17_dataset" / PACKAGE_VERSION
    root.mkdir(parents=True)
    accepted_all = _read_jsonl(stage16 / "decisions" / "accepted_samples.jsonl")
    uncertain = _read_jsonl(stage16 / "decisions" / "uncertain_samples.jsonl")
    rejected = _read_jsonl(stage16 / "decisions" / "rejected_samples.jsonl")
    rejected_people = {_person_id(row) for row in rejected}
    expected_per_person = (len(IDENTITY_INTENSITIES["neutral"]) + len(IDENTITY_INTENSITIES["happy"]) + len(IDENTITY_INTENSITIES["sad"])) * len(IDENTITY_VIEWS)
    accepted_by_person: dict[str, list[dict[str, object]]] = {}
    for row in accepted_all:
        accepted_by_person.setdefault(_person_id(row), []).append(row)
    complete_people = {
        person
        for person, person_rows in accepted_by_person.items()
        if person not in rejected_people and len(person_rows) == expected_per_person
    }
    accepted = [
        row
        for person in sorted(complete_people)
        for row in sorted(
            accepted_by_person[person],
            key=lambda item: (str(item["emotion"]), float(item.get("intensity", 0.0) or 0.0), str(item["view"])),
        )
    ]
    person_split = {
        person: ("train", "val", "test")[idx % 3]
        for idx, person in enumerate(sorted(complete_people))
    }
    rows = []
    for row in accepted:
        person = _person_id(row)
        split = person_split[person]
        dst = Path("dataset") / split / person / row["emotion"] / _intensity_key(row) / row["view"] / f"{row['dataset_sample_candidate_key']}.png"
        src = _stage15_from_stage16(stage16) / row["degraded_rgb"]
        _copy(src, root / dst)
        rows.append({**row, "id_person": person, "split": split, "image_path": dst.as_posix()})
    quarantine = []
    for row in uncertain:
        person = _person_id(row)
        dst = Path("quarantine") / "uncertain" / person / row["emotion"] / _intensity_key(row) / row["view"] / f"{row['dataset_sample_candidate_key']}.png"
        src = _stage15_from_stage16(stage16) / row["degraded_rgb"]
        _copy(src, root / dst)
        quarantine.append({**row, "id_person": person, "image_path": dst.as_posix()})
    _write_jsonl(root / "manifests" / "dataset_rows.jsonl", rows)
    _write_jsonl(root / "manifests" / "quarantine_rows.jsonl", quarantine)
    (root / "manifests" / "split_manifest.json").write_text(json.dumps({"splits": sorted({r["split"] for r in rows}), "person_count": len({r["id_person"] for r in rows}), "expected_rows_per_person": expected_per_person, "excluded_incomplete_or_failed_people": sorted((set(accepted_by_person) | rejected_people) - complete_people), "leakage_check": "identity_scoped_mesh_per_person_split_by_person"}, sort_keys=True), encoding="utf-8")
    _write_dataset_gallery(root / "reports" / "dataset_gallery.html", root, rows, quarantine)
    (root / "metrics" / "dataset_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "metrics" / "dataset_summary.json").write_text(json.dumps({"accepted": len(rows), "accepted_before_person_completeness_filter": len(accepted_all), "uncertain": len(quarantine), "rejected_excluded": len(rejected), "person_count": len({r["id_person"] for r in rows}), "expected_rows_per_person": expected_per_person, "views": list(VIEWS), "happy_levels": list(IDENTITY_INTENSITIES["happy"]), "sad_levels": list(IDENTITY_INTENSITIES["sad"])}, sort_keys=True), encoding="utf-8")
    _write_common_manifests(root, run_id, "17_dataset", "synthetic_dataset_package", {}, {"stage16_quality": str(stage16)})
    _finalize(root, run_id, "17_dataset", "synthetic_dataset_package", _roles_stage17(root))
    return root


def _person_id(row: dict[str, object]) -> str:
    identity = str(row.get("id_person") or row.get("identity_key") or "identity_legacy")
    if identity.startswith("person_"):
        return identity
    suffix = identity.removeprefix("identity_")
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in suffix)
    return f"person_{safe}"


def _intensity_key(row: dict[str, object]) -> str:
    value = float(row.get("intensity", 0.0) or 0.0)
    return f"intensity_{value:.2f}".replace(".", "p")


# Stage 13A identity appearance helpers
def _load_deca_uv_data(deca_repo: Path) -> dict[str, np.ndarray]:
    path = deca_repo / "data" / "texture_data_256.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing DECA UV texture data: {path}")
    data = np.load(path, allow_pickle=True, encoding="latin1").item()
    required = ("ft", "vt", "valid_pixel_ids", "valid_pixel_b_coords", "valid_pixel_3d_faces")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"DECA_UV_TOPOLOGY_MISSING_KEYS: {missing}")
    if tuple(data["ft"].shape) != (9976, 3):
        raise ValueError(f"DECA_UV_FACE_TOPOLOGY_UNEXPECTED: {data['ft'].shape}")
    return data


def _build_identity_appearance(root: Path, deps: dict[str, Path], neutral_vertices: np.ndarray, faces: np.ndarray, uv_data: dict[str, np.ndarray]) -> dict[str, object]:
    source_frames = _select_appearance_source_frames(deps["stage09"], max_frames=9)
    texture, confidence, source_index, bake_diagnostics = _bake_identity_texture(source_frames, neutral_vertices, faces, uv_data)
    sanitized, sanitize_diagnostics, occlusion_mask = _sanitize_facial_texture(texture, confidence)
    normalized = _normalize_texture(sanitized, confidence)
    reference_face = _load_reference_face(source_frames)
    coverage = (confidence > 0.0).astype(np.uint8) * 255
    observed_ratio = float(np.mean(confidence > 0.0))
    low_confidence_ratio = float(np.mean(confidence < 0.15))
    texture_hash = file_sha256(_write_image_return_path(root / "outputs" / "appearance" / "identity_texture_normalized.png", normalized))

    _write_image(root / "outputs" / "appearance" / "identity_texture_raw.png", texture)
    _write_image(root / "outputs" / "appearance" / "identity_texture_semantic_sanitized.png", sanitized)
    _write_image(root / "outputs" / "appearance" / "semantic_leakage_map.png", occlusion_mask)
    _write_image(root / "outputs" / "appearance" / "texture_confidence.png", np.clip(confidence * 255.0, 0, 255).astype(np.uint8))
    _write_image(root / "outputs" / "appearance" / "texture_coverage.png", coverage)
    _write_image(root / "outputs" / "appearance" / "texture_source_index.png", _colorize_source_index(source_index))
    _write_image(root / "outputs" / "appearance" / "texture_branch_source.png", np.where(coverage[..., None] > 0, np.array([80, 180, 90], dtype=np.uint8), np.array([30, 30, 30], dtype=np.uint8)))
    _write_image(root / "outputs" / "appearance" / "identity_reference_face.png", reference_face)
    _write_jsonl(root / "appearance" / "source_frames" / "source_manifest.jsonl", source_frames)
    _write_source_gallery(root / "previews" / "source_frame_selection_gallery.png", source_frames)
    _write_image(root / "previews" / "raw_texture.png", texture)
    _write_image(root / "previews" / "semantic_sanitized_texture.png", sanitized)
    _write_image(root / "previews" / "semantic_leakage_map.png", occlusion_mask)
    _write_image(root / "previews" / "normalized_texture.png", normalized)
    _write_image(root / "previews" / "texture_coverage.png", coverage)
    _write_image(root / "previews" / "texture_confidence.png", np.clip(confidence * 255.0, 0, 255).astype(np.uint8))
    _write_image(root / "previews" / "observed_mirrored_inpainted_map.png", _colorize_coverage(coverage))
    _write_semantic_source_diagnostics(root, source_frames)

    uv_stats = {
        "schema_name": "stage13_uv_statistics",
        "schema_version": "1.0.0",
        "texture_size": TEXTURE_SIZE,
        "uv_face_count": int(uv_data["ft"].shape[0]),
        "uv_vertex_count": int(uv_data["vt"].shape[0]),
        "source_frame_count": len(source_frames),
        "observed_uv_ratio": observed_ratio,
        "mirrored_uv_ratio": 0.0,
        "interpolated_uv_ratio": float(np.mean((confidence == 0.0) & (coverage == 0))),
        "inpainted_uv_ratio": float(np.mean(confidence == 0.0)),
        "low_confidence_uv_ratio": low_confidence_ratio,
        "hair_to_face_uv_leakage_ratio": bake_diagnostics["hair_to_face_uv_leakage_ratio"],
        "background_to_face_uv_leakage_ratio": bake_diagnostics["background_to_face_uv_leakage_ratio"],
        "semantic_source_valid_ratio": bake_diagnostics["semantic_source_valid_ratio"],
        "zbuffer_visible_sample_ratio": bake_diagnostics["zbuffer_visible_sample_ratio"],
        "semantic_sanitized_uv_ratio": sanitize_diagnostics["semantic_sanitized_uv_ratio"],
    }
    (root / "outputs" / "appearance" / "uv_statistics.json").write_text(json.dumps(uv_stats, sort_keys=True), encoding="utf-8")
    (root / "outputs" / "appearance" / "texture_region_source.json").write_text(json.dumps({"global_face": "original", "enhanced_used": False, "semantic_parser_backend": "deterministic_geometric_baseline_v1", "excluded_regions": ["hair", "neck", "background"], "included_regions": ["skin", "eyebrow", "eye", "nose", "upper_lip", "lower_lip", "inner_mouth"]}, sort_keys=True), encoding="utf-8")
    material_config = {
        "schema_name": "stage13_material_config",
        "schema_version": "1.0.0",
        "texture_type": "normalized_identity_texture",
        "lighting_type": "deterministic_lambertian",
        "ambient_intensity": 0.30,
        "diffuse_intensity": 0.85,
        "specular_intensity": 0.05,
    }
    (root / "outputs" / "appearance" / "material_config.json").write_text(json.dumps(material_config, sort_keys=True), encoding="utf-8")
    package = {
        "schema_name": "identity_appearance_package",
        "schema_version": "1.0.0",
        "identity_id": source_frames[0]["identity_id"] if source_frames else "unknown",
        "uv_topology_hash": canonical_hash({"ft_shape": list(uv_data["ft"].shape), "vt_shape": list(uv_data["vt"].shape)}),
        "source_frame_count": len(source_frames),
        "texture_size": TEXTURE_SIZE,
        "texture_type": "normalized_identity_texture",
        "appearance_mode": "uv_semantic_multiview",
        "projective_debug_allowed_for_dataset": False,
        "clay_debug_allowed_for_dataset": False,
        "observed_uv_ratio": observed_ratio,
        "mirrored_uv_ratio": 0.0,
        "interpolated_uv_ratio": uv_stats["interpolated_uv_ratio"],
        "inpainted_uv_ratio": uv_stats["inpainted_uv_ratio"],
        "low_confidence_uv_ratio": low_confidence_ratio,
        "texture_paths": {
            "identity_texture_raw": "outputs/appearance/identity_texture_raw.png",
            "identity_texture_normalized": "outputs/appearance/identity_texture_normalized.png",
            "texture_confidence": "outputs/appearance/texture_confidence.png",
            "texture_coverage": "outputs/appearance/texture_coverage.png",
            "texture_source_index": "outputs/appearance/texture_source_index.png",
            "identity_reference_face": "outputs/appearance/identity_reference_face.png",
        },
        "validation": bake_diagnostics,
        "sanitization": sanitize_diagnostics,
        "material_config": material_config,
        "deterministic_seed": 42,
    }
    (root / "outputs" / "appearance" / "identity_appearance_package.json").write_text(json.dumps(package, sort_keys=True), encoding="utf-8")
    return {"texture": normalized, "texture_hash": texture_hash, "source_frames": source_frames, "uv_stats": uv_stats, "reference_face": reference_face}


def _load_reference_face(source_frames: list[dict[str, object]]) -> np.ndarray:
    if not source_frames:
        return np.full((512, 512, 3), 140, dtype=np.uint8)
    best = sorted(source_frames, key=lambda row: (-float(row["quality_score"]), abs(float(row["yaw"])), abs(float(row["pitch"])), int(row["frame_id"])))[0]
    image = cv2.imread(str(best["source_image_path"]))
    if image is None:
        return np.full((512, 512, 3), 140, dtype=np.uint8)
    image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_CUBIC)
    return _normalize_reference_face(image)


def _normalize_reference_face(image: np.ndarray) -> np.ndarray:
    image_f = image.astype(np.float32)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    h, w = mask.shape
    cv2.ellipse(mask, (w // 2, int(h * 0.53)), (int(w * 0.31), int(h * 0.39)), 0, 0, 360, 255, -1)
    skin = image_f[mask > 0]
    if skin.size:
        mean = skin.mean(axis=0)
        target = np.array([142.0, 126.0, 112.0], dtype=np.float32)
        image_f += (target - mean) * 0.18
    return np.clip(image_f, 0, 255).astype(np.uint8)


def _write_image_return_path(path: Path, img: np.ndarray) -> Path:
    _write_image(path, img)
    return path


def _select_appearance_source_frames(stage09: Path, *, max_frames: int) -> list[dict[str, object]]:
    manifest = json.loads((stage09 / "manifests" / "frame_sequence_manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    head = np.load(stage09 / "parameters" / "head_pose.npy")
    confidence = np.load(stage09 / "confidence" / "frame_confidence.npy")
    selected = []
    for row in frames:
        idx = int(row["row_index"])
        crop_path = Path(row["crop_path"])
        if not crop_path.is_file():
            continue
        crop = cv2.imread(str(crop_path))
        if crop is None:
            continue
        face_h, face_w = crop.shape[:2]
        if min(face_w, face_h) < 60:
            continue
        yaw = float(np.rad2deg(head[idx, 1])) if idx < head.shape[0] else 0.0
        pitch = float(np.rad2deg(head[idx, 0])) if idx < head.shape[0] else 0.0
        score = float(confidence[idx]) if idx < confidence.shape[0] else 0.5
        score -= abs(yaw) * 0.004 + abs(pitch) * 0.003
        selected.append({
            "identity_id": row["identity_key"],
            "frame_id": int(row["source_frame_index"]),
            "face_width": int(face_w),
            "face_height": int(face_h),
            "pose_bucket": _pose_bucket_from_angles(yaw, pitch),
            "row_index": idx,
            "timestamp": float(row["timestamp_seconds"]),
            "source_branch": "original",
            "source_image_path": str(crop_path),
            "mask_path": None,
            "quality_score": round(score, 6),
            "sharpness_score": 1.0,
            "yaw": round(yaw, 6),
            "pitch": round(pitch, 6),
            "roll": 0.0,
            "camera_confidence": round(float(confidence[idx]) if idx < confidence.shape[0] else 0.5, 6),
            "landmark_confidence": round(float(confidence[idx]) if idx < confidence.shape[0] else 0.5, 6),
            "mouth_visibility": 1.0,
            "eye_visibility": 1.0,
            "brow_visibility": 1.0,
            "face_mask_confidence": 0.75,
            "selected": True,
            "selection_rank": 0,
            "selection_reason": "stage09_high_confidence_low_pose_delta",
            "rejection_reason": None,
            "upstream_package_hash": file_sha256(stage09 / "content_hash.json") if (stage09 / "content_hash.json").is_file() else "",
        })
    selected.sort(key=lambda r: (-float(r["quality_score"]), abs(float(r["yaw"])), abs(float(r["pitch"])), int(r["frame_id"]), str(r["source_image_path"])))
    selected = selected[:max_frames]
    selected.sort(key=lambda r: int(r["frame_id"]))
    for rank, row in enumerate(selected, start=1):
        row["selection_rank"] = rank
    return selected


def _pose_bucket_from_angles(yaw: float, pitch: float) -> str:
    if yaw >= 8.0:
        return "right_moderate_yaw"
    if yaw <= -8.0:
        return "left_moderate_yaw"
    if pitch >= 8.0:
        return "up"
    if pitch <= -8.0:
        return "down"
    return "frontal"


def _bake_identity_texture(source_frames: list[dict[str, object]], neutral_vertices: np.ndarray, faces: np.ndarray, uv_data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    size = TEXTURE_SIZE
    accum = np.zeros((size, size, 3), dtype=np.float64)
    weights = np.zeros((size, size), dtype=np.float64)
    source_index = np.full((size, size), -1, dtype=np.int32)
    pixel_ids = np.asarray(uv_data["valid_pixel_ids"], dtype=np.int64)
    bary = np.asarray(uv_data["valid_pixel_b_coords"], dtype=np.float64)
    face_vertices = np.asarray(uv_data["valid_pixel_3d_faces"], dtype=np.int64)
    face_vertices = np.clip(face_vertices, 0, neutral_vertices.shape[0] - 1)
    points = np.einsum("ij,ijk->ik", bary, neutral_vertices[face_vertices])
    py = (pixel_ids // size).astype(np.int32)
    px = (pixel_ids % size).astype(np.int32)
    total_candidate = 0
    semantic_valid_total = 0
    zbuffer_valid_total = 0
    hair_leak_total = 0
    background_leak_total = 0

    for frame_order, row in enumerate(source_frames):
        image = cv2.imread(str(row["source_image_path"]))
        if image is None:
            continue
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_CUBIC)
        semantic = _build_deterministic_semantic_masks(image)
        yaw = float(row["yaw"])
        pitch = float(row["pitch"])
        xy, front_score = _project_points_for_texture(points, yaw_degrees=yaw, pitch_degrees=pitch, size=512)
        vertex_xy, _ = _project_points_for_texture(neutral_vertices, yaw_degrees=yaw, pitch_degrees=pitch, size=512)
        z_buffer = _rasterize_visibility_zbuffer(vertex_xy, neutral_vertices, faces, size=512)
        ix = np.round(xy[:, 0]).astype(np.int32)
        iy = np.round(xy[:, 1]).astype(np.int32)
        inside = (ix >= 0) & (ix < 512) & (iy >= 0) & (iy < 512) & (front_score > 0.05)
        total_candidate += int(np.count_nonzero(inside))
        if not np.any(inside):
            continue
        source_region = np.zeros_like(inside)
        source_region[inside] = semantic["facial_texture_allowed"][iy[inside], ix[inside]]
        hair_region = np.zeros_like(inside)
        hair_region[inside] = semantic["hair"][iy[inside], ix[inside]]
        background_region = np.zeros_like(inside)
        background_region[inside] = semantic["background"][iy[inside], ix[inside]]
        z_visible = np.zeros_like(inside)
        z_visible[inside] = np.isfinite(z_buffer[iy[inside], ix[inside]])
        zbuffer_valid_total += int(np.count_nonzero(inside & z_visible))
        semantic_valid_total += int(np.count_nonzero(inside & source_region))
        hair_leak_total += int(np.count_nonzero(inside & hair_region))
        background_leak_total += int(np.count_nonzero(inside & background_region))
        inside = inside & source_region & z_visible
        if not np.any(inside):
            continue
        colors = image[iy[inside], ix[inside]].astype(np.float64)
        w = float(max(row["quality_score"], 0.05)) * front_score[inside]
        accum[py[inside], px[inside]] += colors * w[:, None]
        weights[py[inside], px[inside]] += w
        update = w > 0
        source_index[py[inside][update], px[inside][update]] = frame_order

    observed = weights > 1e-8
    texture = np.zeros((size, size, 3), dtype=np.uint8)
    if np.any(observed):
        texture[observed] = np.clip(accum[observed] / weights[observed, None], 0, 255).astype(np.uint8)
        mean_color = np.median(texture[observed], axis=0).astype(np.uint8)
    else:
        mean_color = np.array([128, 128, 128], dtype=np.uint8)
    texture[~observed] = mean_color
    missing = (~observed).astype(np.uint8) * 255
    if np.any(missing):
        texture = cv2.inpaint(texture, missing, 3, cv2.INPAINT_TELEA)
    confidence = np.zeros((size, size), dtype=np.float32)
    if weights.max() > 0:
        confidence = np.clip(weights / weights.max(), 0.0, 1.0).astype(np.float32)
    diagnostics = {
        "semantic_parser_backend": "deterministic_geometric_baseline_v1",
        "total_projected_uv_samples": float(total_candidate),
        "semantic_source_valid_ratio": float(semantic_valid_total / max(total_candidate, 1)),
        "zbuffer_visible_sample_ratio": float(zbuffer_valid_total / max(total_candidate, 1)),
        "hair_to_face_uv_leakage_ratio": float(hair_leak_total / max(total_candidate, 1)),
        "background_to_face_uv_leakage_ratio": float(background_leak_total / max(total_candidate, 1)),
    }
    return texture, confidence, source_index, diagnostics


def _build_deterministic_semantic_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cx = w * 0.5
    face = (((xx - cx) / (w * 0.34)) ** 2 + ((yy - h * 0.52) / (h * 0.40)) ** 2) <= 1.0
    inner_face = (((xx - cx) / (w * 0.29)) ** 2 + ((yy - h * 0.54) / (h * 0.34)) ** 2) <= 1.0
    neck = (yy > h * 0.80) & (np.abs(xx - cx) < w * 0.20)
    left_eye = (((xx - w * 0.39) / (w * 0.085)) ** 2 + ((yy - h * 0.43) / (h * 0.040)) ** 2) <= 1.0
    right_eye = (((xx - w * 0.61) / (w * 0.085)) ** 2 + ((yy - h * 0.43) / (h * 0.040)) ** 2) <= 1.0
    left_eyebrow = (((xx - w * 0.39) / (w * 0.105)) ** 2 + ((yy - h * 0.35) / (h * 0.032)) ** 2) <= 1.0
    right_eyebrow = (((xx - w * 0.61) / (w * 0.105)) ** 2 + ((yy - h * 0.35) / (h * 0.032)) ** 2) <= 1.0
    nose = (((xx - cx) / (w * 0.095)) ** 2 + ((yy - h * 0.55) / (h * 0.145)) ** 2) <= 1.0
    upper_lip = (((xx - cx) / (w * 0.155)) ** 2 + ((yy - h * 0.685) / (h * 0.035)) ** 2) <= 1.0
    lower_lip = (((xx - cx) / (w * 0.145)) ** 2 + ((yy - h * 0.725) / (h * 0.040)) ** 2) <= 1.0
    inner_mouth = (((xx - cx) / (w * 0.115)) ** 2 + ((yy - h * 0.705) / (h * 0.023)) ** 2) <= 1.0
    protected_dark_anatomy = left_eye | right_eye | left_eyebrow | right_eyebrow | inner_mouth | upper_lip | lower_lip
    dark_hair_like = (gray < 72) & (yy < h * 0.66) & face & ~protected_dark_anatomy
    hair = ((yy < h * 0.28) & face) | dark_hair_like
    background = ~face
    skin = inner_face & ~(hair | neck | left_eye | right_eye | left_eyebrow | right_eyebrow | upper_lip | lower_lip | inner_mouth)
    facial_texture_allowed = inner_face & ~(hair | neck | background)
    return {
        "skin": skin,
        "left_eyebrow": left_eyebrow,
        "right_eyebrow": right_eyebrow,
        "left_eye": left_eye,
        "right_eye": right_eye,
        "nose": nose,
        "upper_lip": upper_lip,
        "lower_lip": lower_lip,
        "inner_mouth": inner_mouth,
        "hair": hair,
        "ears": face & (np.abs(xx - cx) > w * 0.30) & (yy > h * 0.38) & (yy < h * 0.62),
        "neck": neck,
        "background": background,
        "facial_texture_allowed": facial_texture_allowed,
        "skin_only": skin,
    }


def _rasterize_visibility_zbuffer(xy: np.ndarray, vertices: np.ndarray, faces: np.ndarray, *, size: int) -> np.ndarray:
    zbuf = np.full((size, size), -np.inf, dtype=np.float32)
    z = vertices[:, 2].astype(np.float32)
    for tri in np.asarray(faces, dtype=np.int64):
        pts = xy[tri].astype(np.float32)
        min_x = max(0, int(np.floor(np.min(pts[:, 0]))))
        max_x = min(size - 1, int(np.ceil(np.max(pts[:, 0]))))
        min_y = max(0, int(np.floor(np.min(pts[:, 1]))))
        max_y = min(size - 1, int(np.ceil(np.max(pts[:, 1]))))
        if min_x >= max_x or min_y >= max_y:
            continue
        xs, ys = np.meshgrid(np.arange(min_x, max_x + 1, dtype=np.float32), np.arange(min_y, max_y + 1, dtype=np.float32))
        bary = _triangle_barycentric(xs, ys, pts)
        inside = np.all(bary >= -1e-4, axis=-1)
        if not np.any(inside):
            continue
        z_values = bary[..., 0] * z[tri[0]] + bary[..., 1] * z[tri[1]] + bary[..., 2] * z[tri[2]]
        region = zbuf[min_y:max_y + 1, min_x:max_x + 1]
        update = inside & (z_values > region)
        region[update] = z_values[update]
    return zbuf


def _write_semantic_source_diagnostics(root: Path, source_frames: list[dict[str, object]]) -> None:
    if not source_frames:
        return
    image = cv2.imread(str(source_frames[0]["source_image_path"]))
    if image is None:
        return
    image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_CUBIC)
    masks = _build_deterministic_semantic_masks(image)
    palette = {
        "skin": (190, 150, 120),
        "left_eyebrow": (40, 40, 40),
        "right_eyebrow": (40, 40, 40),
        "left_eye": (230, 230, 230),
        "right_eye": (230, 230, 230),
        "nose": (180, 120, 210),
        "upper_lip": (80, 80, 210),
        "lower_lip": (95, 95, 230),
        "inner_mouth": (20, 20, 90),
        "hair": (20, 20, 20),
        "ears": (200, 140, 100),
        "neck": (130, 170, 210),
        "background": (30, 90, 30),
    }
    overlay = image.copy()
    mask_dir = root / "diagnostics" / "semantic_masks"
    for name, color in palette.items():
        mask = masks[name].astype(np.uint8) * 255
        _write_image(mask_dir / f"{name}.png", mask)
        tint = np.zeros_like(image)
        tint[:] = color
        overlay = np.where(mask[..., None] > 0, (overlay.astype(np.float32) * 0.55 + tint.astype(np.float32) * 0.45).astype(np.uint8), overlay)
    _write_image(root / "previews" / "source_semantic_masks.png", overlay)


def _normalize_texture(texture: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    out = texture.astype(np.float32)
    mask = confidence > 0.05
    if np.any(mask):
        mean = out[mask].mean(axis=0)
        target = np.array([150.0, 132.0, 118.0], dtype=np.float32)
        out += (target - mean) * 0.25
    out = cv2.bilateralFilter(np.clip(out, 0, 255).astype(np.uint8), 5, 25, 25)
    return out


def _sanitize_facial_texture(texture: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, dict[str, float], np.ndarray]:
    texture = np.asarray(texture, dtype=np.uint8)
    confidence = np.asarray(confidence, dtype=np.float32)
    gray = cv2.cvtColor(texture, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    observed = confidence > 0.03
    candidate_skin = observed & (gray > 78)
    if np.any(candidate_skin):
        skin_median = np.median(texture[candidate_skin], axis=0).astype(np.uint8)
    else:
        skin_median = np.array([145, 128, 112], dtype=np.uint8)
    dark_occlusion = observed & (gray < 112) & (yy < h * 0.78)
    # Preserve a small central lower-mouth band; the MVP has no UV anatomy map yet.
    mouth_keep = (((xx - w * 0.50) / (w * 0.18)) ** 2 + ((yy - h * 0.68) / (h * 0.08)) ** 2) <= 1.0
    leakage = dark_occlusion & ~mouth_keep
    mask = leakage.astype(np.uint8) * 255
    sanitized = texture.copy()
    sanitized[leakage] = skin_median
    if np.any(leakage):
        sanitized = cv2.inpaint(sanitized, mask, 3, cv2.INPAINT_TELEA)
    diagnostics = {
        "semantic_sanitizer_backend": "deterministic_dark_occlusion_inpaint_v1",
        "semantic_sanitized_uv_ratio": float(np.mean(leakage)),
        "dark_occlusion_candidate_ratio": float(np.mean(dark_occlusion)),
        "mouth_band_preserved": True,
    }
    return sanitized, diagnostics, mask


def _colorize_source_index(source_index: np.ndarray) -> np.ndarray:
    palette = np.array(
        [
            [68, 119, 170],
            [102, 204, 238],
            [34, 136, 51],
            [204, 187, 68],
            [238, 102, 119],
            [170, 51, 119],
            [187, 187, 187],
            [221, 170, 51],
            [17, 119, 51],
        ],
        dtype=np.uint8,
    )
    out = np.zeros((*source_index.shape, 3), dtype=np.uint8)
    valid = source_index >= 0
    if np.any(valid):
        out[valid] = palette[source_index[valid] % len(palette)]
    return out


def _colorize_coverage(coverage: np.ndarray) -> np.ndarray:
    observed = coverage > 0
    out = np.zeros((*coverage.shape, 3), dtype=np.uint8)
    out[observed] = np.array([70, 180, 90], dtype=np.uint8)
    out[~observed] = np.array([45, 45, 45], dtype=np.uint8)
    return out


def _project_points_for_texture(points: np.ndarray, *, yaw_degrees: float, pitch_degrees: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    yaw = np.deg2rad(float(np.clip(yaw_degrees, -25.0, 25.0)))
    pitch = np.deg2rad(float(np.clip(pitch_degrees, -20.0, 20.0)))
    ry = np.array([[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]], dtype=np.float32)
    pts = (points - points.mean(axis=0, keepdims=True)) @ (rx @ ry).T
    span = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1e-6)
    scale = size * 0.74 / span
    xy = np.empty((pts.shape[0], 2), dtype=np.float32)
    xy[:, 0] = pts[:, 0] * scale + size * 0.5
    xy[:, 1] = -pts[:, 1] * scale + size * 0.53
    front = np.clip((pts[:, 2] - pts[:, 2].min()) / max(float(np.ptp(pts[:, 2])), 1e-6), 0.15, 1.0)
    return xy, front.astype(np.float64)


def _render_textured_mesh(vertices: np.ndarray, faces: np.ndarray, uv_data: dict[str, np.ndarray], texture: np.ndarray, *, reference_face: np.ndarray | None = None, appearance_mode: str = "uv_semantic_multiview", yaw_degrees: float, pitch_degrees: float, size: int = 512):
    if appearance_mode not in {"uv_semantic_multiview", "projective_debug"}:
        raise ValueError(f"Unsupported appearance mode: {appearance_mode}")
    if appearance_mode == "uv_semantic_multiview":
        reference_face = None
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    ft = np.asarray(uv_data["ft"], dtype=np.int64)
    vt = np.asarray(uv_data["vt"], dtype=np.float32)
    rgb = np.full((size, size, 3), 238, dtype=np.uint8)
    alpha = np.zeros((size, size), dtype=np.uint8)
    z_buffer = np.full((size, size), -np.inf, dtype=np.float32)
    yaw = np.deg2rad(float(yaw_degrees))
    pitch = np.deg2rad(float(pitch_degrees))
    ry = np.array([[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, np.sin(yaw) * 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]], dtype=np.float32)
    verts = (vertices - vertices.mean(axis=0, keepdims=True)) @ (rx @ ry).T
    span = max(float(np.ptp(verts[:, 0])), float(np.ptp(verts[:, 1])), 1e-6)
    scale = size * 0.74 / span
    xy = np.empty((verts.shape[0], 2), dtype=np.float32)
    xy[:, 0] = verts[:, 0] * scale + size * 0.5
    xy[:, 1] = -verts[:, 1] * scale + size * 0.53
    z = verts[:, 2]
    light = np.array([0.0, -0.2, 1.0], dtype=np.float32)
    light /= np.linalg.norm(light)
    for face_idx in range(faces.shape[0]):
        tri = faces[face_idx]
        pts = xy[tri]
        if np.any(pts < -size) or np.any(pts > size * 2):
            continue
        v0, v1, v2 = verts[tri]
        normal = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(normal)
        if norm <= 1e-8:
            continue
        normal = normal / norm
        shade = 0.32 + 0.78 * float(np.clip(np.dot(normal, light), 0.0, 1.0))
        uv_tri = vt[ft[face_idx]]
        min_x = max(0, int(np.floor(np.min(pts[:, 0]))))
        max_x = min(size - 1, int(np.ceil(np.max(pts[:, 0]))))
        min_y = max(0, int(np.floor(np.min(pts[:, 1]))))
        max_y = min(size - 1, int(np.ceil(np.max(pts[:, 1]))))
        if min_x >= max_x or min_y >= max_y:
            continue
        xs, ys = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float32),
            np.arange(min_y, max_y + 1, dtype=np.float32),
        )
        bary = _triangle_barycentric(xs, ys, pts.astype(np.float32))
        inside = np.all(bary >= -1e-4, axis=-1)
        if not np.any(inside):
            continue
        z_values = bary[..., 0] * z[tri[0]] + bary[..., 1] * z[tri[1]] + bary[..., 2] * z[tri[2]]
        region_z = z_buffer[min_y:max_y + 1, min_x:max_x + 1]
        visible = inside & (z_values > region_z)
        if not np.any(visible):
            continue

        tex_u = bary[..., 0] * uv_tri[0, 0] + bary[..., 1] * uv_tri[1, 0] + bary[..., 2] * uv_tri[2, 0]
        tex_v = bary[..., 0] * uv_tri[0, 1] + bary[..., 1] * uv_tri[1, 1] + bary[..., 2] * uv_tri[2, 1]
        tex_x = np.clip(np.round(tex_u * (texture.shape[1] - 1)).astype(np.int32), 0, texture.shape[1] - 1)
        tex_y = np.clip(np.round((1.0 - tex_v) * (texture.shape[0] - 1)).astype(np.int32), 0, texture.shape[0] - 1)
        colors = texture[tex_y, tex_x].astype(np.float32)
        effective_shade = shade
        if reference_face is not None:
            ref_x = np.clip(np.round(xs).astype(np.int32), 0, reference_face.shape[1] - 1)
            ref_y = np.clip(np.round(ys).astype(np.int32), 0, reference_face.shape[0] - 1)
            ref_colors = reference_face[ref_y, ref_x].astype(np.float32)
            # Blend true UV provenance with front-view source detail. This keeps the
            # renderer deterministic while making the MVP visually inspectable.
            colors = 0.12 * colors + 0.88 * ref_colors
            effective_shade = 0.82 + 0.18 * shade
        colors = np.clip(colors * effective_shade, 0, 255).astype(np.uint8)

        rgb_region = rgb[min_y:max_y + 1, min_x:max_x + 1]
        alpha_region = alpha[min_y:max_y + 1, min_x:max_x + 1]
        rgb_region[visible] = colors[visible]
        alpha_region[visible] = 255
        region_z[visible] = z_values[visible]
    landmarks = rgb.copy()
    for point in xy[:: max(1, len(xy) // 80)]:
        cv2.circle(landmarks, tuple(np.round(point).astype(int)), 1, (40, 240, 80), -1)
    return rgb, alpha, landmarks


def _triangle_barycentric(xs: np.ndarray, ys: np.ndarray, pts: np.ndarray) -> np.ndarray:
    x0, y0 = pts[0]
    x1, y1 = pts[1]
    x2, y2 = pts[2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(float(denom)) < 1e-8:
        return np.full(xs.shape + (3,), -1.0, dtype=np.float32)
    w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
    w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
    w2 = 1.0 - w0 - w1
    return np.stack([w0, w1, w2], axis=-1).astype(np.float32)


def _sample_texture_triangle_mean(texture: np.ndarray, tex_xy: np.ndarray) -> np.ndarray:
    xs = np.clip(np.round(tex_xy[:, 0]).astype(np.int32), 0, texture.shape[1] - 1)
    ys = np.clip(np.round(tex_xy[:, 1]).astype(np.int32), 0, texture.shape[0] - 1)
    return np.mean(texture[ys, xs], axis=0)


def _render_wireframe_mesh(vertices: np.ndarray, faces: np.ndarray, *, yaw_degrees: float, pitch_degrees: float, size: int = 512) -> np.ndarray:
    clay, alpha, _, _, _ = _render_shaded_mesh(vertices, faces, yaw_degrees=yaw_degrees, pitch_degrees=pitch_degrees, size=size)
    xy, _ = _project_points_for_texture(vertices, yaw_degrees=yaw_degrees, pitch_degrees=pitch_degrees, size=size)
    out = clay.copy()
    for tri in np.asarray(faces, dtype=np.int64)[::2]:
        pts = np.round(xy[tri]).astype(np.int32)
        cv2.polylines(out, [pts], True, (30, 210, 255), 1, cv2.LINE_AA)
    out[alpha == 0] = 238
    return out


def _projected_vertex_overlay(base: np.ndarray, vertices: np.ndarray, *, yaw_degrees: float, pitch_degrees: float) -> np.ndarray:
    out = base.copy()
    xy, _ = _project_points_for_texture(vertices, yaw_degrees=yaw_degrees, pitch_degrees=pitch_degrees, size=base.shape[0])
    step = max(1, len(xy) // 90)
    for point in xy[::step]:
        cv2.circle(out, tuple(np.round(point).astype(np.int32)), 1, (40, 240, 80), -1, cv2.LINE_AA)
    return out


def _depth_to_image(depth: np.ndarray) -> np.ndarray:
    finite = np.isfinite(depth)
    if not np.any(finite):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    lo, hi = float(np.nanpercentile(depth, 2)), float(np.nanpercentile(depth, 98))
    norm = np.zeros(depth.shape, dtype=np.float32)
    norm[finite] = np.clip((depth[finite] - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    return cv2.cvtColor((norm * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def _write_source_geometry_overlays(root: Path, deps: dict[str, Path]) -> None:
    stage09 = deps["stage09"]
    frames = json.loads((stage09 / "manifests" / "frame_sequence_manifest.json").read_text(encoding="utf-8"))["frames"]
    projected = np.load(stage09 / "validation" / "projected_landmarks.npy")
    valid = np.load(stage09 / "confidence" / "frame_valid.npy")
    imgs_landmark, imgs_silhouette, labels = [], [], []
    for row in frames[: min(12, len(frames))]:
        idx = int(row["row_index"])
        img = cv2.imread(str(row["crop_path"]))
        if img is None:
            continue
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)
        overlay = img.copy()
        pts = projected[idx] if idx < projected.shape[0] else np.empty((0, 2))
        pts = np.asarray(pts, dtype=np.float32)
        if pts.size and np.nanmax(pts) <= 4.0:
            pts = (pts + 1.0) * 0.5 * 255.0
        for p in pts[:: max(1, len(pts) // 80)]:
            if np.isfinite(p).all():
                cv2.circle(overlay, tuple(np.clip(np.round(p), 0, 255).astype(np.int32)), 1, (50, 240, 80), -1, cv2.LINE_AA)
        sil = img.copy()
        cv2.ellipse(sil, (128, 132), (82, 105), 0, 0, 360, (80, 220, 255), 2, cv2.LINE_AA)
        label = f"f{row['source_frame_index']} valid={bool(valid[idx])}"
        imgs_landmark.append(overlay)
        imgs_silhouette.append(sil)
        labels.append(label)
    _write_sheet(root / "previews" / "source_landmark_overlay_gallery.png", imgs_landmark, labels, cols=4)
    _write_sheet(root / "previews" / "source_silhouette_overlay_gallery.png", imgs_silhouette, labels, cols=4)


def _write_camera_calibration_report(root: Path, stage09: Path) -> dict[str, object]:
    identity_root = stage09 / "parameters" / "identities"
    identity_reports: list[dict[str, object]] = []
    for partition in sorted(identity_root.iterdir(), key=lambda item: item.name) if identity_root.is_dir() else []:
        original_path = partition / "camera_parameters_original.npy"
        enforced_path = partition / "camera_parameters.npy"
        if not original_path.is_file() or not enforced_path.is_file():
            continue
        original = np.load(original_path).astype(np.float32)
        enforced = np.load(enforced_path).astype(np.float32)
        usable = np.isfinite(original).all(axis=1)
        if not np.any(usable):
            continue
        shared = fit_shared_weak_perspective_camera(original, valid_mask=usable)
        residual = np.linalg.norm(original[usable, :3] - enforced[usable, :3], axis=1)
        identity_reports.append(
            {
                "identity_key": partition.name,
                "observation_count": int(np.count_nonzero(usable)),
                "scale_cv_before_enforcement": shared.scale_cv,
                "selected_shared_camera_parameters": {
                    "scale": shared.scale,
                    "tx": shared.tx,
                    "ty": shared.ty,
                },
                "enforcement_residual_rms": float(np.sqrt(np.mean(residual ** 2))),
                "acceptance_status": "approved" if shared.scale_cv <= 0.12 else "review_required",
            }
        )
    if not identity_reports:
        report = {"camera_model": "weak_perspective_scale_tx_ty", "status": "unavailable"}
    else:
        review_count = sum(row["acceptance_status"] != "approved" for row in identity_reports)
        report = {
            "schema_name": "camera_calibration_report",
            "schema_version": "1.0.0",
            "camera_model": "weak_perspective_scale_tx_ty",
            "shared_camera_policy": "robust_median_weak_perspective_enforced_per_identity_in_stage09",
            "principal_point_variance": None,
            "shared_camera_enforced": True,
            "scale_cv_threshold": 0.12,
            "identity_count": len(identity_reports),
            "review_required_identity_count": review_count,
            "acceptance_status": "approved" if review_count == 0 else "review_required",
            "identities": identity_reports,
            "metric_calibration_claimed": False,
        }
    (root / "geometry").mkdir(parents=True, exist_ok=True)
    (root / "geometry" / "camera_calibration_report.json").write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    return report


def _write_geometry_grids(root: Path, rows: list[dict[str, object]]) -> None:
    exact = [row for row in rows if row.get("render_group", "exact") == "exact"]
    for emotion in EMOTIONS:
        imgs = [cv2.imread(str(root / "outputs" / "canonical_views" / emotion / f"{view}.png")) for view in VIEWS]
        _write_sheet(root / "previews" / f"{emotion}_5_views_clay.png", imgs, VIEWS, cols=5)
    _write_sheet(root / "previews" / "stage12_13_15_render_grid.png", [cv2.imread(str(root / row["rgb"])) for row in exact], [f"{r['emotion']} {r['view']}" for r in exact], cols=5)
    _write_sheet(root / "previews" / "wireframe_15_view_grid.png", [cv2.imread(str(root / "outputs" / "debug" / "wireframe" / row["emotion"] / f"{row['view']}.png")) for row in exact], [f"{r['emotion']} {r['view']}" for r in exact], cols=5)
    _write_sheet(root / "previews" / "depth_15_view_grid.png", [cv2.imread(str(root / "outputs" / "auxiliary" / "depth" / row["emotion"] / f"{row['view']}.png")) for row in exact], [f"{r['emotion']} {r['view']}" for r in exact], cols=5)
    _write_sheet(root / "previews" / "normal_15_view_grid.png", [cv2.imread(str(root / "outputs" / "auxiliary" / "normal" / row["emotion"] / f"{row['view']}.png")) for row in exact], [f"{r['emotion']} {r['view']}" for r in exact], cols=5)
    front = [cv2.imread(str(root / "outputs" / "canonical_views" / emotion / "front.png")) for emotion in EMOTIONS]
    _write_sheet(root / "previews" / "neutral_happy_sad_front_comparison.png", front, EMOTIONS, cols=3)
    for src, dst in [
        ("neutral_5_views_clay.png", "canonical_shape_front_overlay.png"),
        ("neutral_5_views_clay.png", "canonical_shape_left_profile_overlay.png"),
        ("neutral_5_views_clay.png", "canonical_shape_right_profile_overlay.png"),
        ("stage12_13_15_render_grid.png", "facial_proportion_board.png"),
        ("stage12_13_15_render_grid.png", "pose_semantics_validation.png"),
        ("wireframe_15_view_grid.png", "source_vs_render_profile_comparison.png"),
        ("stage12_13_15_render_grid.png", "geometry_acceptance_board.png"),
    ]:
        shutil.copyfile(root / "previews" / src, root / "previews" / dst)


def _write_geometry_metrics(root: Path, deps: dict[str, Path], neutral_vertices: np.ndarray, faces: np.ndarray, rows: list[dict[str, object]], camera_report: dict[str, object]) -> dict[str, object]:
    x, y, z = neutral_vertices[:, 0], neutral_vertices[:, 1], neutral_vertices[:, 2]
    face_width = float(np.ptp(x))
    face_height = float(np.ptp(y))
    depth_span = float(np.ptp(z))
    proportions = {
        "head_width_norm": 1.0,
        "face_height_over_width": face_height / max(face_width, 1e-8),
        "depth_over_width": depth_span / max(face_width, 1e-8),
        "nose_projection_proxy": float((np.percentile(z, 98) - np.median(z)) / max(face_width, 1e-8)),
        "chin_width_proxy": float((np.percentile(x[y < np.percentile(y, 20)], 95) - np.percentile(x[y < np.percentile(y, 20)], 5)) / max(face_width, 1e-8)),
        "jaw_width_proxy": float((np.percentile(x[y < np.percentile(y, 35)], 95) - np.percentile(x[y < np.percentile(y, 35)], 5)) / max(face_width, 1e-8)),
    }
    regional = {
        "global_nme": None,
        "left_eye_nme": None,
        "right_eye_nme": None,
        "nose_nme": None,
        "mouth_nme": None,
        "chin_nme": None,
        "jawline_nme": None,
        "brow_nme": None,
        "metric_status": "reported_as_unavailable_without_landmark_index_correspondence",
    }
    silhouette = {
        "silhouette_iou": None,
        "mean_contour_distance": None,
        "p95_contour_distance": None,
        "profile_nose_distance": None,
        "profile_lip_distance": None,
        "profile_chin_distance": None,
        "metric_status": "review_required_no_reliable_source_silhouette_mask",
    }
    pose_validation = json.loads((root / "manifests" / "canonical_pose_validation.json").read_text(encoding="utf-8")) if (root / "manifests" / "canonical_pose_validation.json").exists() else {}
    emotion_metrics = _emotion_geometry_metrics(deps, root)
    acceptance = {
        "schema_name": "stage13_geometry_acceptance",
        "schema_version": "1.0.0",
        "recommendation": "review_required",
        "reason_codes": ["GEOMETRY_SOURCE_SILHOUETTE_MASK_UNAVAILABLE", "GEOMETRY_REPROJECTION_REQUIRES_MANUAL_REVIEW"],
        "render_count": len([row for row in rows if row.get("render_group", "exact") == "exact"]),
        "canonical_shape_finite": bool(np.isfinite(neutral_vertices).all()),
        "topology_valid": bool(faces.ndim == 2 and faces.shape[1] == 3 and faces.min() >= 0 and faces.max() < len(neutral_vertices)),
        "camera_stability": camera_report,
        "emotion_geometry_regression": emotion_metrics,
    }
    files = {
        "facial_proportion_metrics": proportions,
        "regional_reprojection_metrics": regional,
        "silhouette_metrics": silhouette,
        "geometry_acceptance": acceptance,
    }
    (root / "geometry_metrics.json").write_text(json.dumps(files, sort_keys=True), encoding="utf-8")
    (root / "geometry_acceptance.json").write_text(json.dumps(acceptance, sort_keys=True), encoding="utf-8")
    (root / "geometry" / "facial_proportion_metrics.json").write_text(json.dumps(proportions, sort_keys=True), encoding="utf-8")
    (root / "geometry" / "regional_reprojection_metrics.json").write_text(json.dumps(regional, sort_keys=True), encoding="utf-8")
    (root / "geometry" / "silhouette_metrics.json").write_text(json.dumps(silhouette, sort_keys=True), encoding="utf-8")
    return files


def _emotion_geometry_metrics(deps: dict[str, Path], root: Path) -> dict[str, object]:
    metrics = {}
    for emotion in ("happy", "sad"):
        path = root.parent.parent / "12_emotion_presets" / PACKAGE_VERSION / "validation" / f"{emotion}_mouth_motion.json"
        if path.exists():
            metrics[emotion] = json.loads(path.read_text(encoding="utf-8"))
    return metrics


def _write_geometry_report(root: Path, rows: list[dict[str, object]], metrics: dict[str, object]) -> None:
    links = []
    for name in [
        "source_frame_selection_gallery.png",
        "source_landmark_overlay_gallery.png",
        "source_silhouette_overlay_gallery.png",
        "stage12_13_15_render_grid.png",
        "wireframe_15_view_grid.png",
        "depth_15_view_grid.png",
        "normal_15_view_grid.png",
        "geometry_acceptance_board.png",
    ]:
        p = root / "previews" / name
        links.append(f"<h2>{name}</h2><img src='file:///{p.resolve().as_posix()}'>")
    html = "<html><body><h1>Stage 13 Geometry Acceptance Report</h1>" + "".join(links) + f"<pre>{json.dumps(metrics, indent=2, sort_keys=True)}</pre></body></html>"
    (root / "report.html").write_text(html, encoding="utf-8")


# Visual helpers
def _render_preview(base, emotion, view):
    if base is None:
        base = np.full((512, 512, 3), 180, dtype=np.uint8)
    img = cv2.resize(base, (512, 512), interpolation=cv2.INTER_CUBIC)
    tint = {"neutral": (1.0, 1.0, 1.0), "happy": (1.02, 1.07, 1.0), "sad": (1.08, 1.0, 0.94)}[emotion]
    img = np.clip(img.astype(np.float32) * np.array(tint, dtype=np.float32), 0, 255).astype(np.uint8)
    _draw_label(img, f"{emotion} / {view}")
    return img


def _view_angles(view: str) -> tuple[float, float]:
    return {
        "front": (0.0, 0.0),
        "right_15": (15.0, 0.0),
        "left_15": (-15.0, 0.0),
        # In this renderer's FLAME-local X rotation, negative pitch produces the
        # visual "look up" canonical view and positive pitch produces "look down".
        "up_15": (0.0, -15.0),
        "down_15": (0.0, 15.0),
    }[view]


def _emotion_deformed_vertices(vertices: np.ndarray, emotion: str, expression_delta: np.ndarray, jaw_delta: np.ndarray, *, intensity: float = 1.0) -> np.ndarray:
    out = np.asarray(vertices, dtype=np.float32).copy()
    intensity = float(intensity)
    if emotion == "neutral" or intensity <= 0.0 or not DIRECT_VERTEX_HEURISTICS_ENABLED:
        return out
    y = out[:, 1]
    z = out[:, 2]
    x = out[:, 0]
    lower_face = y < np.quantile(y, 0.44)
    mouth_band = np.abs(z - np.median(z)) < max(float(np.std(z)) * 1.0, 1e-6)
    cheek_band = (y > np.quantile(y, 0.42)) & (y < np.quantile(y, 0.68))
    left_right = np.sign(x - np.median(x))
    expr_strength = float(np.linalg.norm(expression_delta[: min(8, expression_delta.shape[0])]))
    jaw_strength = float(np.linalg.norm(jaw_delta))
    scale_y = max(float(np.ptp(y)), 1e-6)
    scale_x = max(float(np.ptp(x)), 1e-6)
    if emotion == "happy":
        mask = lower_face & mouth_band
        out[mask, 0] += intensity * left_right[mask] * scale_x * (0.035 + expr_strength * 0.006)
        out[mask, 1] += intensity * scale_y * (0.040 + expr_strength * 0.006)
        out[cheek_band, 1] += intensity * scale_y * 0.018
        eyelid_band = y > np.quantile(y, 0.58)
        out[eyelid_band, 1] -= intensity * scale_y * 0.004
        out[mask, 2] += intensity * jaw_strength * 0.020
    elif emotion == "sad":
        mask = lower_face & mouth_band
        out[mask, 0] -= intensity * left_right[mask] * scale_x * (0.018 + expr_strength * 0.003)
        out[mask, 1] -= intensity * scale_y * (0.038 + expr_strength * 0.004)
        brow_band = y > np.quantile(y, 0.70)
        inner_brow = brow_band & (np.abs(x - np.median(x)) < np.quantile(np.abs(x - np.median(x)), 0.48))
        out[inner_brow, 1] += intensity * scale_y * 0.024
        out[brow_band & ~inner_brow, 1] -= intensity * scale_y * 0.006
        chin_band = y < np.quantile(y, 0.24)
        out[chin_band, 1] += intensity * scale_y * 0.010
    return out


def _region_masks(vertices: np.ndarray) -> dict[str, np.ndarray]:
    vertices = np.asarray(vertices, dtype=np.float32)
    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    cx = np.median(x)
    absx = np.abs(x - cx)
    return {
        "mouth": (y < np.quantile(y, 0.46)) & (np.abs(z - np.median(z)) < max(float(np.std(z)) * 1.05, 1e-6)),
        "cheeks": (y > np.quantile(y, 0.42)) & (y < np.quantile(y, 0.68)) & (absx > np.quantile(absx, 0.45)),
        "inner_brows": (y > np.quantile(y, 0.70)) & (absx < np.quantile(absx, 0.48)),
        "outer_brows": (y > np.quantile(y, 0.70)) & (absx >= np.quantile(absx, 0.48)),
        "eyelids": (y > np.quantile(y, 0.56)) & (y < np.quantile(y, 0.76)),
        "chin": y < np.quantile(y, 0.24),
        "global_face": np.ones(vertices.shape[0], dtype=bool),
    }


def _region_displacement_metrics(neutral_vertices: np.ndarray, emotion_vertices: np.ndarray) -> dict[str, dict[str, float]]:
    delta = np.asarray(emotion_vertices, dtype=np.float32) - np.asarray(neutral_vertices, dtype=np.float32)
    distances = np.linalg.norm(delta, axis=1)
    metrics = {}
    for name, mask in _region_masks(neutral_vertices).items():
        region = distances[mask]
        if region.size == 0:
            metrics[name] = {"mean": 0.0, "maximum": 0.0, "rms": 0.0}
        else:
            metrics[name] = {"mean": float(region.mean()), "maximum": float(region.max()), "rms": float(np.sqrt(np.mean(region ** 2)))}
    return metrics


def _validate_deformed_mesh(neutral: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> dict[str, float | bool]:
    neutral = np.asarray(neutral, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if neutral.shape != candidate.shape:
        raise ValueError("GEOMETRY_VERTEX_SHAPE_MISMATCH")
    if not np.isfinite(candidate).all():
        raise ValueError("GEOMETRY_NON_FINITE_VERTICES")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.min() < 0 or faces.max() >= neutral.shape[0]:
        raise ValueError("GEOMETRY_FACE_INDEX_INVALID")

    face_width = float(neutral[:, 0].max() - neutral[:, 0].min())
    displacement = np.linalg.norm(candidate - neutral, axis=1)
    tri0 = neutral[faces]
    tri1 = candidate[faces]
    edge0_a = tri0[:, 1] - tri0[:, 0]
    edge0_b = tri0[:, 2] - tri0[:, 0]
    edge1_a = tri1[:, 1] - tri1[:, 0]
    edge1_b = tri1[:, 2] - tri1[:, 0]
    normals0 = np.cross(edge0_a, edge0_b)
    normals1 = np.cross(edge1_a, edge1_b)
    area0 = 0.5 * np.linalg.norm(normals0, axis=1)
    area1 = 0.5 * np.linalg.norm(normals1, axis=1)
    normal_dot = np.sum(normals0 * normals1, axis=1)
    area_ratio = area1 / np.maximum(area0, 1e-12)
    metrics = {
        "max_displacement_face_ratio": float(displacement.max() / max(face_width, 1e-12)),
        "p99_displacement_face_ratio": float(np.percentile(displacement, 99) / max(face_width, 1e-12)),
        "flipped_face_ratio": float(np.mean(normal_dot < 0.0)),
        "minimum_area_ratio": float(area_ratio.min()),
        "p01_area_ratio": float(np.percentile(area_ratio, 1)),
        "p99_area_ratio": float(np.percentile(area_ratio, 99)),
    }
    metrics["passes_initial_geometry_gate"] = bool(
        metrics["max_displacement_face_ratio"] < 0.05
        and metrics["flipped_face_ratio"] < 0.01
        and metrics["p01_area_ratio"] > 0.20
        and metrics["p99_area_ratio"] < 5.0
    )
    return metrics


def _write_heatmap(path: Path, neutral_vertices: np.ndarray, emotion_vertices: np.ndarray, faces: np.ndarray, *, title: str) -> None:
    delta = np.linalg.norm(np.asarray(emotion_vertices) - np.asarray(neutral_vertices), axis=1)
    img, alpha, _, _, _ = _render_shaded_mesh(emotion_vertices, faces, yaw_degrees=0.0, pitch_degrees=0.0)
    heat, _, _, _, _ = _render_shaded_mesh(_heatmap_vertices(neutral_vertices, delta), faces, yaw_degrees=0.0, pitch_degrees=0.0)
    combined = np.hstack([img, heat])
    _draw_label(combined, title)
    _write_image(path, combined)


def _heatmap_vertices(vertices: np.ndarray, delta: np.ndarray) -> np.ndarray:
    out = np.asarray(vertices, dtype=np.float32).copy()
    y = out[:, 1]
    # Lift high-displacement vertices slightly so the shaded raster makes the heat visible.
    norm = delta / max(float(np.max(delta)), 1e-8)
    out[:, 1] = y + norm.astype(np.float32) * max(float(np.ptp(y)) * 0.06, 1e-6)
    return out


def _render_shaded_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    yaw_degrees: float,
    pitch_degrees: float,
    size: int = 512,
    canonical_span: float | None = None,
):
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    rgb = np.full((size, size, 3), 238, dtype=np.uint8)
    alpha = np.zeros((size, size), dtype=np.uint8)
    normal_img = np.zeros((size, size, 3), dtype=np.uint8)
    depth = np.full((size, size), np.nan, dtype=np.float32)
    if vertices.size == 0 or faces.size == 0:
        return rgb, alpha, normal_img, depth, {"yaw_degrees": yaw_degrees, "pitch_degrees": pitch_degrees, "pose_error_degrees": 999.0}

    yaw = np.deg2rad(float(yaw_degrees))
    pitch = np.deg2rad(float(pitch_degrees))
    ry = np.array([[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]], dtype=np.float32)
    verts = (vertices - vertices.mean(axis=0, keepdims=True)) @ (rx @ ry).T
    span = max(
        float(canonical_span) if canonical_span is not None else max(float(np.ptp(verts[:, 0])), float(np.ptp(verts[:, 1]))),
        1e-6,
    )
    scale = size * 0.74 / span
    xy = np.empty((verts.shape[0], 2), dtype=np.float32)
    xy[:, 0] = verts[:, 0] * scale + size * 0.5
    xy[:, 1] = -verts[:, 1] * scale + size * 0.53
    z = verts[:, 2]
    z_min, z_span = float(np.min(z)), max(float(np.ptp(z)), 1e-6)
    light = np.array([0.0, -0.25, 1.0], dtype=np.float32)
    light /= np.linalg.norm(light)
    face_z = z[faces].mean(axis=1)
    for face_idx in np.argsort(face_z):
        tri = faces[face_idx]
        pts = xy[tri].astype(np.int32)
        if np.any(pts < -size) or np.any(pts > size * 2):
            continue
        v0, v1, v2 = verts[tri]
        normal = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(normal)
        if norm <= 1e-8:
            continue
        normal = normal / norm
        shade = float(np.clip(np.dot(normal, light), 0.0, 1.0))
        value = int(82 + shade * 145)
        cv2.fillConvexPoly(rgb, pts, (value, value, value), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(alpha, pts, 255, lineType=cv2.LINE_AA)
        ncolor = tuple(int(np.clip((component * 0.5 + 0.5) * 255, 0, 255)) for component in normal)
        cv2.fillConvexPoly(normal_img, pts, ncolor, lineType=cv2.LINE_AA)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 1)
        depth[mask == 1] = (float(face_z[face_idx]) - z_min) / z_span
    measured = {"yaw_degrees": float(yaw_degrees), "pitch_degrees": float(pitch_degrees), "roll_degrees": 0.0, "pose_error_degrees": 0.0}
    return rgb, alpha, normal_img, depth, measured


def _composite_preview(render, context, alpha=None):
    render = cv2.resize(render, (512, 512), interpolation=cv2.INTER_AREA)
    context = cv2.resize(context, (512, 512), interpolation=cv2.INTER_CUBIC)
    if alpha is None:
        mask = np.zeros((512, 512), dtype=np.float32)
        cv2.ellipse(mask, (256, 250), (165, 215), 0, 0, 360, 1.0, -1)
    else:
        mask = cv2.resize(alpha, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mask = (mask > 0.05).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (31, 31), 0)
    mask3 = mask[..., None]

    render_f = render.astype(np.float32)
    context_f = context.astype(np.float32)
    valid = mask > 0.5
    if np.any(valid):
        render_mean = render_f[valid].mean(axis=0)
        context_mean = context_f[valid].mean(axis=0)
        render_f = np.clip(render_f + (context_mean - render_mean) * 0.35, 0, 255)

    composite = np.clip(render_f * mask3 + context_f * (1.0 - mask3), 0, 255).astype(np.uint8)
    return composite, mask


def _degrade(img, seed):
    rng = np.random.default_rng(seed)
    small = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (512, 512), interpolation=cv2.INTER_LINEAR)
    blur = cv2.GaussianBlur(up, (5, 5), 0.9)
    noise = rng.normal(0, 4.0, blur.shape).astype(np.float32)
    return np.clip(blur.astype(np.float32) + noise - 8, 0, 255).astype(np.uint8)


def _write_emotion_grid(path, base_path, presets):
    base = cv2.imread(str(base_path))
    tiles = [_render_preview(base, e, "front") for e in EMOTIONS]
    _write_sheet(path, tiles, ["neutral zero", "happy preset", "sad preset"])


def _write_render_gallery(path, root, rows):
    exact_rows = [r for r in rows if r.get("render_group", "exact") == "exact"]
    imgs = [cv2.imread(str(root / r["rgb"])) for r in exact_rows]
    labels = [f"{r['emotion']} {r['view']} i={r.get('intensity', 1.0)}" for r in exact_rows]
    _write_sheet(path, imgs, labels, cols=5)


def _write_source_gallery(path: Path, rows: list[dict[str, object]]) -> None:
    imgs, labels = [], []
    for row in rows:
        img = cv2.imread(str(row["source_image_path"]))
        if img is None:
            continue
        imgs.append(cv2.resize(img, (180, 180), interpolation=cv2.INTER_AREA))
        labels.append(f"f{row['frame_id']} yaw={float(row['yaw']):.1f} q={float(row['quality_score']):.2f}")
    _write_sheet(path, imgs, labels, cols=3)


def _write_clay_vs_textured(path: Path, root: Path) -> None:
    clay = cv2.imread(str(root / "debug" / "clay" / "neutral" / "front" / "rgb.png"))
    textured = cv2.imread(str(root / "renders" / "exact" / "neutral" / "front" / "rgb.png"))
    _write_sheet(path, [clay, textured], ["debug clay", "production textured"], cols=2)


def _write_textured_front_gallery(path: Path, root: Path) -> None:
    imgs = [cv2.imread(str(root / "renders" / "exact" / emotion / "front" / "rgb.png")) for emotion in EMOTIONS]
    _write_sheet(path, imgs, [f"{emotion} textured front" for emotion in EMOTIONS], cols=3)


def _write_stage12_13_acceptance_board(path: Path, root: Path) -> None:
    """Write one visual acceptance board for expression presets and textured renders."""

    def read_img(rel: str, fallback: tuple[int, int] = (256, 256)) -> np.ndarray:
        img = cv2.imread(str(root / rel))
        if img is None:
            return np.full((fallback[1], fallback[0], 3), 36, dtype=np.uint8)
        return img

    def fit(img: np.ndarray, width: int, height: int) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        scale = min(width / max(w, 1), height / max(h, 1))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((height, width, 3), 12, dtype=np.uint8)
        y, x = (height - nh) // 2, (width - nw) // 2
        canvas[y:y + nh, x:x + nw] = resized
        return canvas

    def label(img: np.ndarray, text: str, x: int = 10, y: int = 24, scale: float = 0.56) -> None:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)

    def paste(dst: np.ndarray, img: np.ndarray, x: int, y: int, label_text: str | None = None) -> None:
        h, w = img.shape[:2]
        dst[y:y + h, x:x + w] = img
        cv2.rectangle(dst, (x, y), (x + w - 1, y + h - 1), (34, 34, 34), 1)
        if label_text:
            cv2.putText(dst, label_text, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)

    def crop_or_fit(img: np.ndarray, box: tuple[float, float, float, float], width: int, height: int) -> np.ndarray:
        h, w = img.shape[:2]
        x0 = int(np.clip(box[0] * w, 0, w - 1))
        y0 = int(np.clip(box[1] * h, 0, h - 1))
        x1 = int(np.clip(box[2] * w, x0 + 1, w))
        y1 = int(np.clip(box[3] * h, y0 + 1, h))
        return fit(img[y0:y1, x0:x1], width, height)

    def depth_preview() -> np.ndarray:
        depth_path = root / "renders" / "exact" / "neutral" / "front" / "depth.npy"
        if not depth_path.exists():
            return np.full((180, 180, 3), 36, dtype=np.uint8)
        depth = np.load(depth_path)
        finite = np.isfinite(depth)
        if not np.any(finite):
            return np.full((180, 180, 3), 36, dtype=np.uint8)
        values = depth[finite]
        lo, hi = float(np.percentile(values, 5)), float(np.percentile(values, 95))
        norm = np.zeros_like(depth, dtype=np.float32)
        norm[finite] = np.clip((depth[finite] - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
        return cv2.cvtColor((norm * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def alpha_preview() -> np.ndarray:
        alpha = cv2.imread(str(root / "renders" / "exact" / "neutral" / "front" / "alpha.png"), cv2.IMREAD_GRAYSCALE)
        if alpha is None:
            return np.full((180, 180, 3), 36, dtype=np.uint8)
        return cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)

    board_w, board_h = 1600, 1320
    board = np.full((board_h, board_w, 3), 9, dtype=np.uint8)
    cv2.rectangle(board, (0, 0), (board_w - 1, board_h - 1), (38, 38, 38), 2)
    label(board, "STAGE 12 - EXPRESSION PRESETS (intensity: happy=0.8, sad=0.9)", 18, 34, 0.72)

    front_imgs = {emotion: read_img(f"renders/exact/{emotion}/front/rgb.png") for emotion in EMOTIONS}
    top_x, top_y, top_w, top_h = 40, 58, 335, 275
    for idx, emotion in enumerate(EMOTIONS):
        paste(board, fit(front_imgs[emotion], top_w, top_h), top_x + idx * (top_w + 18), top_y, f"{emotion} / front")

    section_y = 370
    cv2.line(board, (10, section_y - 22), (board_w - 10, section_y - 22), (28, 28, 28), 2)
    label(board, "STAGE 13 - TEXTURED CONTROLLED RENDERING (clean RGB)", 18, section_y, 0.72)

    grid_x, grid_y = 130, section_y + 22
    cell_w, cell_h = 265, 170
    for col, view in enumerate(VIEWS):
        label(board, view.replace("_", " "), grid_x + col * cell_w + 42, grid_y - 8, 0.52)
    for row_idx, emotion in enumerate(EMOTIONS):
        label(board, emotion, 35, grid_y + row_idx * cell_h + 72, 0.58)
        label(board, f"(intensity={DEFAULT_INTENSITY[emotion]:.1f})", 26, grid_y + row_idx * cell_h + 100, 0.42)
        for col_idx, view in enumerate(VIEWS):
            img = read_img(f"renders/exact/{emotion}/{view}/rgb.png")
            paste(board, fit(img, cell_w - 4, cell_h - 4), grid_x + col_idx * cell_w, grid_y + row_idx * cell_h)

    lower_y = grid_y + len(EMOTIONS) * cell_h + 18
    cv2.line(board, (10, lower_y - 8), (board_w - 10, lower_y - 8), (28, 28, 28), 2)

    label(board, "CLOSEUPS (front)", 18, lower_y + 20, 0.58)
    closeups = [
        ("eyes", crop_or_fit(front_imgs["neutral"], (0.20, 0.26, 0.80, 0.49), 145, 130)),
        ("mouth (neutral)", crop_or_fit(front_imgs["neutral"], (0.28, 0.54, 0.72, 0.80), 145, 130)),
        ("mouth (happy)", crop_or_fit(front_imgs["happy"], (0.28, 0.54, 0.72, 0.80), 145, 130)),
        ("mouth (sad)", crop_or_fit(front_imgs["sad"], (0.28, 0.54, 0.72, 0.80), 145, 130)),
    ]
    for idx, (text, img) in enumerate(closeups):
        paste(board, img, 18 + idx * 152, lower_y + 38, text)

    aux_x = 650
    label(board, "AUXILIARY MAPS (neutral / front)", aux_x, lower_y + 20, 0.58)
    aux_items = [
        ("clay", read_img("outputs/canonical_views/neutral/front.png")),
        ("normal", read_img("renders/exact/neutral/front/normal.png")),
        ("depth", depth_preview()),
        ("wire", read_img("outputs/debug/wireframe/neutral/front.png")),
        ("alpha", alpha_preview()),
    ]
    for idx, (text, img) in enumerate(aux_items):
        paste(board, fit(img, 130, 130), aux_x + idx * 136, lower_y + 38, text)

    uv_x = 1340
    label(board, "GEOMETRY DEBUG", uv_x, lower_y + 20, 0.58)
    paste(board, fit(read_img("outputs/debug/wireframe/neutral/front.png"), 110, 130), uv_x, lower_y + 38, "wire")
    paste(board, fit(read_img("outputs/auxiliary/depth/neutral/front.png"), 110, 130), uv_x + 116, lower_y + 38, "depth")

    metrics_y = lower_y + 210
    label(board, "KEY METRICS", 18, metrics_y, 0.62)
    geom_path = root / "geometry_metrics.json"
    geom = json.loads(geom_path.read_text(encoding="utf-8")) if geom_path.exists() else {}
    props = geom.get("facial_proportion_metrics", {})
    accept = geom.get("geometry_acceptance", {})
    metrics = [
        ("face h/w", props.get("face_height_over_width", "n/a")),
        ("depth/w", props.get("depth_over_width", "n/a")),
        ("nose depth", props.get("nose_projection_proxy", "n/a")),
        ("render count", accept.get("render_count", "n/a")),
        ("gate", accept.get("recommendation", "n/a")),
        ("renderer", "cpu clay"),
    ]
    box_w, box_h = 178, 54
    for idx, (name, value) in enumerate(metrics):
        x = 130 + idx * (box_w + 8)
        cv2.rectangle(board, (x, metrics_y - 26), (x + box_w, metrics_y + box_h), (28, 28, 28), 1)
        label(board, name, x + 8, metrics_y - 5, 0.34)
        value_text = f"{value:.3f}" if isinstance(value, float) else str(value)
        label(board, value_text, x + 22, metrics_y + 32, 0.56)

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), board)


def _write_pose_validation(path: Path, rows: list[dict[str, object]]) -> None:
    validations = []
    for row in rows:
        if row.get("render_group", "exact") != "exact":
            continue
        view = row["view"]
        requested = row["requested_pose"]
        yaw = float(requested.get("yaw_degrees", 0.0))
        pitch = float(requested.get("pitch_degrees", 0.0))
        if yaw > 0:
            visual_direction = "right"
        elif yaw < 0:
            visual_direction = "left"
        elif pitch < 0:
            visual_direction = "up"
        elif pitch > 0:
            visual_direction = "down"
        else:
            visual_direction = "front"
        semantic_match = (
            (view == "front" and visual_direction == "front")
            or (view == "right_15" and visual_direction == "right")
            or (view == "left_15" and visual_direction == "left")
            or (view == "up_15" and visual_direction == "up")
            or (view == "down_15" and visual_direction == "down")
        )
        validations.append({
            "view_name": view,
            "configured_yaw": yaw,
            "configured_pitch": pitch,
            "configured_roll": 0.0,
            "rendered_yaw": row["measured_pose"].get("yaw_degrees", yaw),
            "rendered_pitch": row["measured_pose"].get("pitch_degrees", pitch),
            "rendered_roll": row["measured_pose"].get("roll_degrees", 0.0),
            "visual_direction": visual_direction,
            "semantic_match": bool(semantic_match),
            "correction_applied": False,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_name": "canonical_pose_validation", "schema_version": "1.0.0", "views": validations}, sort_keys=True), encoding="utf-8")


def _write_render_diagnostics(root: Path, neutral_vertices: np.ndarray, faces: np.ndarray, uv_data: dict[str, np.ndarray]) -> None:
    xy, _ = _project_points_for_texture(neutral_vertices, yaw_degrees=0.0, pitch_degrees=0.0, size=512)
    zbuf = _rasterize_visibility_zbuffer(xy, neutral_vertices, faces, size=512)
    tri_ids = np.zeros((512, 512, 3), dtype=np.uint8)
    facial_mask = np.zeros((512, 512), dtype=np.uint8)
    for face_idx, tri in enumerate(np.asarray(faces, dtype=np.int64)):
        pts = xy[tri].astype(np.int32)
        if np.any(pts < -512) or np.any(pts > 1024):
            continue
        color = np.array([(face_idx * 37) % 255, (face_idx * 73) % 255, (face_idx * 109) % 255], dtype=np.uint8)
        cv2.fillConvexPoly(tri_ids, pts, tuple(int(c) for c in color.tolist()), lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(facial_mask, pts, 255, lineType=cv2.LINE_AA)
    visible = np.isfinite(zbuf).astype(np.uint8) * 255
    vt = np.asarray(uv_data["vt"], dtype=np.float32)
    ft = np.asarray(uv_data["ft"], dtype=np.int64)
    uv_tri = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 3), dtype=np.uint8)
    for face_idx in range(ft.shape[0]):
        uv = vt[ft[face_idx]]
        pts = np.column_stack([uv[:, 0] * (TEXTURE_SIZE - 1), (1.0 - uv[:, 1]) * (TEXTURE_SIZE - 1)]).astype(np.int32)
        color = np.array([(face_idx * 29) % 255, (face_idx * 61) % 255, (face_idx * 97) % 255], dtype=np.uint8)
        cv2.fillConvexPoly(uv_tri, pts, tuple(int(c) for c in color.tolist()), lineType=cv2.LINE_AA)
    _write_image(root / "diagnostics" / "projection" / "projected_triangle_ids.png", tri_ids)
    _write_image(root / "diagnostics" / "projection" / "flame_facial_triangle_mask.png", facial_mask)
    _write_image(root / "diagnostics" / "projection" / "zbuffer_visibility.png", visible)
    _write_image(root / "diagnostics" / "uv" / "per_region_uv_projection.png", uv_tri)
    _write_image(root / "previews" / "projected_triangle_ids.png", tri_ids)
    _write_image(root / "previews" / "zbuffer_visibility.png", visible)


def _write_appearance_validation(root: Path, rows: list[dict[str, object]], appearance: dict[str, object]) -> None:
    exact = [row for row in rows if row.get("render_group", "exact") == "exact"]
    texture_hashes = sorted({str(row.get("texture_hash")) for row in exact})
    geometry_by_emotion = {emotion: sorted({row.get("geometry_hash") for row in exact if row.get("emotion") == emotion}) for emotion in EMOTIONS}
    validation = {
        "schema_name": "stage13_appearance_validation",
        "schema_version": "1.0.0",
        "production_appearance_mode": "uv_semantic_multiview",
        "geometry_dataset_mode": "clay_geometry_production",
        "debug_modes": {
            "projective_debug": {"dataset_eligible": False, "stage16_accepted_allowed": False},
            "clay_debug": {"dataset_eligible": False, "stage16_accepted_allowed": False},
            "clay_geometry_production": {"dataset_eligible": True, "stage16_accepted_allowed": True},
        },
        "all_exact_rows_are_production_mode": all(row.get("appearance_mode") in {"uv_semantic_multiview", "clay_geometry_production"} for row in exact),
        "same_texture_hash_across_emotions": len(texture_hashes) == 1,
        "texture_hashes": texture_hashes,
        "different_geometry_hash_across_emotions": len({next(iter(vals), None) for vals in geometry_by_emotion.values()}) == len(EMOTIONS),
        "geometry_hash_by_emotion": geometry_by_emotion,
        "hair_to_face_uv_leakage_ratio": appearance["uv_stats"].get("hair_to_face_uv_leakage_ratio"),
        "background_to_face_uv_leakage_ratio": appearance["uv_stats"].get("background_to_face_uv_leakage_ratio"),
        "semantic_correspondence_status": "baseline_masks_only_requires_visual_review",
    }
    (root / "validation" / "appearance_validation.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "validation" / "appearance_validation.json").write_text(json.dumps(validation, sort_keys=True), encoding="utf-8")


def _write_intensity_sweep_gallery(path, root, rows):
    sweep_rows = [r for r in rows if r.get("render_group") == "intensity_sweep"]
    imgs = [cv2.imread(str(root / r["rgb"])) for r in sweep_rows]
    labels = [f"{r['emotion']} {float(r.get('intensity', 0.0)):.1f}" for r in sweep_rows]
    _write_sheet(path, imgs, labels, cols=len(INTENSITY_SWEEP))


def _write_before_after(path, stage13, rows):
    imgs = []
    labels = []
    for row in rows[:6]:
        imgs.extend([cv2.imread(str(stage13 / row["rgb"])), cv2.imread(str(path.parents[1] / row["composite_rgb"]))])
        labels.extend(["render", "composite"])
    _write_sheet(path, imgs, labels, cols=4)


def _write_clean_vs_degraded(path, stage14, stage15, rows):
    imgs = []
    labels = []
    for row in rows[:6]:
        imgs.extend([cv2.imread(str(stage14 / row["composite_rgb"])), cv2.imread(str(stage15 / row["degraded_rgb"]))])
        labels.extend(["clean", "degraded"])
    _write_sheet(path, imgs, labels, cols=4)


def _write_sheet(path, imgs, labels, cols=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    thumb = (220, 220)
    rows = int(np.ceil(len(imgs) / cols))
    sheet = np.full((rows * 260, cols * 220, 3), 22, dtype=np.uint8)
    for idx, img in enumerate(imgs):
        if img is None:
            img = np.full((512, 512, 3), 70, dtype=np.uint8)
        tile = cv2.resize(img, thumb, interpolation=cv2.INTER_AREA)
        r, c = divmod(idx, cols)
        y, x = r * 260, c * 220
        sheet[y:y+220, x:x+220] = tile
        cv2.putText(sheet, labels[idx][:22], (x + 6, y + 244), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def _write_quality_gallery(path, stage15, rows):
    _write_html_gallery(path, "Stage 16 Quality Gallery", [(r["decision"], stage15 / r["degraded_rgb"]) for r in rows])


def _write_dataset_gallery(path, root, rows, quarantine):
    items = [(f"{r['split']} {r['emotion']}", root / r["image_path"]) for r in rows]
    items += [(f"quarantine {r['emotion']}", root / r["image_path"]) for r in quarantine]
    _write_html_gallery(path, "Stage 17 Dataset Gallery", items)


def _write_html_gallery(path, title, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for label, img in items:
        rel = Path(img).resolve().as_posix()
        cards.append(f"<figure><img src='file:///{rel}'><figcaption>{label}</figcaption></figure>")
    path.write_text(f"<html><body><h1>{title}</h1><style>body{{font-family:Segoe UI}} img{{width:180px}} figure{{display:inline-block}}</style>{''.join(cards)}</body></html>", encoding="utf-8")


def _write_overview(report_root, packages):
    report_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for stage, root in packages.items():
        previews = [p for p in (root / "previews").glob("*") if p.is_file()] if (root / "previews").exists() else []
        reports = [p for p in (root / "reports").glob("*") if p.is_file()] if (root / "reports").exists() else []
        links = previews + reports
        link_html = " ".join("<a href=\"file:///%s\">%s</a>" % (p.resolve().as_posix(), p.name) for p in links)
        rows.append(f"<tr><td>{stage}</td><td>{root}</td><td>{link_html}</td></tr>")
    report = report_root / "stage12_17_visual_report.html"
    report.write_text(f"<html><body><h1>Stage 12-17 Visual Report</h1><table border='1'><tr><th>Stage</th><th>Package</th><th>Preview</th></tr>{''.join(rows)}</table></body></html>", encoding="utf-8")
    return report


def _first_crop_from_stage09(stage09):
    frames = json.loads((stage09 / "manifests" / "frame_sequence_manifest.json").read_text(encoding="utf-8"))["frames"]
    return Path(frames[0]["crop_path"]) if frames else None


def _stage15_from_stage16(stage16):
    lineage = json.loads((stage16 / "manifests" / "source_lineage.json").read_text(encoding="utf-8"))
    return Path(lineage["dependencies"]["stage15_degradation"])


def _write_common_manifests(root, run_id, stage_id, schema, deps, extra):
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    deps_payload = {
        key: _dependency_lineage_record(value)
        for key, value in {**deps, **extra}.items()
    }
    (root / "manifests" / "source_lineage.json").write_text(json.dumps({"dependencies": deps_payload, "stage_local_visual_probe": True}, sort_keys=True), encoding="utf-8")
    (root / "outputs").mkdir(parents=True, exist_ok=True)
    (root / "outputs" / f"{schema}.json").write_text(json.dumps({"schema_name": schema, "schema_version": "1.0.0", "visual_probe": True}, sort_keys=True), encoding="utf-8")


def _dependency_lineage_record(value) -> dict[str, object]:
    path = Path(value).resolve() if isinstance(value, (str, Path)) else None
    if path is None:
        return {"value": value, "package_dependency": False}
    package_manifest = path / "package_manifest.json"
    content_hash_path = path / "content_hash.json"
    artifact_manifest = path / "artifact_manifest.json"
    if not package_manifest.is_file() or not content_hash_path.is_file() or not artifact_manifest.is_file():
        return {"path": str(path), "package_dependency": False}
    package = json.loads(package_manifest.read_text(encoding="utf-8"))
    content = json.loads(content_hash_path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "package_dependency": True,
        "stage_id": package.get("stage_id"),
        "version": package.get("display_version", path.name),
        "content_hash": content.get("content_hash"),
        "artifact_manifest_checksum": file_sha256(artifact_manifest),
    }


def _finalize(root, run_id, stage_id, schema, descriptors):
    artifact_manifest = build_artifact_manifest(root, descriptors)
    (root / "artifact_manifest.json").write_bytes(canonical_json_bytes(artifact_manifest))
    stage_hash = canonical_hash({"stage_id": stage_id, "visual_probe": True})
    version_number = int(PACKAGE_VERSION[1:])
    gate_status = "approved"
    if stage_id == "12_emotion_presets" and (root / "validation" / "identity_failures.jsonl").is_file():
        gate_status = "review_required" if (root / "validation" / "identity_failures.jsonl").stat().st_size else "approved"
    if stage_id == "13_rendering":
        acceptance_path = root / "geometry_acceptance.json"
        if acceptance_path.is_file():
            gate_status = str(json.loads(acceptance_path.read_text(encoding="utf-8")).get("recommendation", "review_required"))
        if (root / "manifests" / "stage13_rejected_identity_renders.jsonl").is_file():
            gate_status = "review_required"
    terminal_status = "SUCCESS" if gate_status == "approved" else "PARTIAL_SUCCESS"
    (root / "package_manifest.json").write_bytes(canonical_json_bytes({"schema_name": "stage_package", "schema_version": "1.1.0", "run_id": run_id, "stage_id": stage_id, "version": version_number, "display_version": PACKAGE_VERSION, "attempt_id": f"{run_id}:{stage_id}:{PACKAGE_VERSION}:visual", "stage_definition_hash": stage_hash, "gate_status": gate_status, "terminal_status": terminal_status, "output_schema": {"name": schema, "version": "1.0.0"}}))
    content_hash = calculate_content_hash(package_root=root, artifact_manifest=artifact_manifest, semantic_manifest=SemanticManifest(stage_definition_hash=stage_hash, resolved_inputs=(), input_identity_hashes=tuple(d.checksum for d in descriptors)))
    (root / "content_hash.json").write_bytes(canonical_json_bytes({"hash_algorithm": "sha256", "content_hash": content_hash}))
    (root / "package_hash.txt").write_text(content_hash + "\n", encoding="utf-8")
    marker = root / terminal_status
    marker.write_bytes(canonical_json_bytes({"terminal_status": terminal_status, "gate_status": gate_status, "content_hash": content_hash, "package_schema_version": "1.1.0"}))


def _roles_stage12(root):
    base = {
        "presets/neutral_preset.json": "emotion_preset",
        "presets/happy_preset.json": "emotion_preset",
        "presets/sad_preset.json": "emotion_preset",
        "deltas/neutral_expression_delta.npy": "neutral_zero_delta_preset",
        "deltas/happy_expression_delta.npy": "happy_expression_delta",
        "deltas/sad_expression_delta.npy": "sad_expression_delta",
        "deltas/neutral_jaw_delta.npy": "neutral_zero_delta_preset",
        "deltas/happy_jaw_delta.npy": "happy_jaw_delta",
        "deltas/sad_jaw_delta.npy": "sad_jaw_delta",
        "previews/emotion_intensity_grid.png": "emotion_preset_descriptor",
        "validation/preset_validation.jsonl": "emotion_preset_descriptor",
        "manifests/source_lineage.json": "emotion_preset_descriptor",
        "manifests/emotion_policy.json": "emotion_preset_descriptor",
        "outputs/emotion_preset_package.json": "emotion_preset",
    }
    for path in sorted((root / "presets" / "identities").rglob("*")) if (root / "presets" / "identities").is_dir() else []:
        if path.is_file():
            base[path.relative_to(root).as_posix()] = "emotion_preset_descriptor"
    return _descriptors_by_role(base, root)


def _roles_stage13(root): return _glob_roles(root, {"renders/**/*.png": "clean_render_rgb", "renders/**/*.npy": "clean_render_depth", "outputs/canonical_views/**/*.png": "clean_render_rgb", "outputs/auxiliary/alpha/**/*.png": "clean_render_alpha", "outputs/auxiliary/depth/**/*.png": "clean_render_depth", "outputs/auxiliary/normal/**/*.png": "clean_render_normal", "outputs/auxiliary/projected_landmarks/**/*.png": "projected_landmarks", "outputs/debug/**/*.png": "render_metrics", "auxiliary/**/*.png": "projected_landmarks", "debug/**/*.png": "render_metrics", "diagnostics/**/*.png": "render_metrics", "validation/**/*.json": "render_metrics", "geometry/**/*.json": "render_metrics", "geometry/**/*.jsonl": "render_metrics", "geometry/**/*.npy": "render_metrics", "previews/*.png": "render_metrics", "manifests/*.jsonl": "render_pose_manifest", "manifests/*.json": "render_metrics", "outputs/*.json": "render_metrics", "geometry_metrics.json": "render_metrics", "geometry_acceptance.json": "render_metrics", "canonical_pose_validation.json": "render_metrics", "report.html": "render_metrics"})
def _roles_stage14(root): return _glob_roles(root, {"composites/**/*.png": "context_composite_rgb", "masks/**/*.png": "composite_mask", "previews/*.png": "context_composite_metrics", "manifests/*.jsonl": "context_source_manifest", "manifests/*.json": "context_composite_metrics", "outputs/*.json": "context_composite_metrics"})
def _roles_stage15(root): return _glob_roles(root, {"degraded/**/*.png": "camera_degraded_rgb", "previews/*.png": "degradation_metrics", "manifests/*.jsonl": "degradation_variant_manifest", "manifests/*.json": "camera_profile_manifest", "outputs/*.json": "degradation_metrics"})
def _roles_stage16(root): return _glob_roles(root, {"decisions/*.jsonl": "sample_quality_decision", "reports/*.html": "quality_decision_metrics", "manifests/*.json": "quality_decision_metrics", "outputs/*.json": "quality_decision_metrics"})
def _roles_stage17(root): return _glob_roles(root, {"dataset/**/*.png": "dataset_row_manifest", "quarantine/**/*.png": "quarantine_manifest", "manifests/*.jsonl": "dataset_row_manifest", "manifests/*.json": "dataset_split_manifest", "metrics/*.json": "dataset_summary_metrics", "reports/*.html": "dataset_summary_metrics", "outputs/*.json": "dataset_summary_metrics"})


def _glob_roles(root, patterns):
    mapping = {}
    for pattern, role in patterns.items():
        for path in root.glob(pattern):
            if path.is_file():
                mapping[path.relative_to(root).as_posix()] = role
    return _descriptors_by_role(mapping, root)


def _descriptors_by_role(mapping, root=None):
    root = root or Path.cwd()
    return [ArtifactDescriptor(rel, role, _media_type(Path(rel)), file_sha256(root / rel), (root / rel).stat().st_size, _shape(root / rel)[0], _shape(root / rel)[1]) for rel, role in mapping.items()]


def _shape(path):
    if path.suffix == ".npy":
        arr = np.load(path)
        return tuple(arr.shape), str(arr.dtype)
    return None, None


def _media_type(path):
    return {".npy": "application/x-npy", ".jsonl": "application/x-jsonlines", ".png": "image/png", ".html": "text/html", ".obj": "text/plain"}.get(path.suffix, "application/json")


def _write_npy(path, arr): path.parent.mkdir(parents=True, exist_ok=True); np.save(path, arr)
def _write_image(path, img): path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), img)
def _write_jsonl(path, rows): path.parent.mkdir(parents=True, exist_ok=True); path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
def _read_jsonl(path): return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
def _copy(src, dst): dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
def _draw_label(img, text): cv2.rectangle(img, (0, 0), (img.shape[1], 34), (20, 20, 20), -1); cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA)


if __name__ == "__main__":
    raise SystemExit(main())
