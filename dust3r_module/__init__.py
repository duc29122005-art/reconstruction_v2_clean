"""
DUSt3R pipeline wrappers.

Directory renamed from 'dust3r/' to 'dust3r_module/' to avoid
Python namespace collision with the installed 'dust3r' package.

To replace DUSt3R with MASt3R, implement the StereoModel Protocol
defined in infer_pair.py and update GlobalAligner in global_alignment.py.
"""
from dust3r_module.pair_generator import PairGenerator, FramePair
from dust3r_module.infer_pair import DUSt3RInference, PairResult
from dust3r_module.pointmap import PointMapProcessor, ProcessedPointMap
from dust3r_module.global_alignment import GlobalAligner, GlobalAlignmentResult
from dust3r_module.camera import CameraParameters, extract_camera_parameters

__all__ = [
    "PairGenerator",
    "FramePair",
    "DUSt3RInference",
    "PairResult",
    "PointMapProcessor",
    "ProcessedPointMap",
    "GlobalAligner",
    "GlobalAlignmentResult",
    "CameraParameters",
    "extract_camera_parameters",
]
