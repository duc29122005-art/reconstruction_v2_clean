"""
Face analysis wrappers for InsightFace.

Directory renamed from 'insightface/' to 'face_analysis/' to avoid
Python namespace collision with the installed 'insightface' package.
"""
from face_analysis.detector import FaceDetector, FaceDetection
from face_analysis.align import FaceAligner, AlignedFace
from face_analysis.embedding import FaceEmbedder
from face_analysis.tracker import FaceTracker, TrackedIdentity
from face_analysis.quality import FaceQualityFilter, QualityResult

__all__ = [
    "FaceDetector",
    "FaceDetection",
    "FaceAligner",
    "AlignedFace",
    "FaceEmbedder",
    "FaceTracker",
    "TrackedIdentity",
    "FaceQualityFilter",
    "QualityResult",
]
