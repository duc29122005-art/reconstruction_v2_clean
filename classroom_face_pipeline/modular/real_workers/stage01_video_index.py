from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from classroom_face_pipeline.modular.adapters.video_decoder import (
    OpenCvVideoDecoderAdapter,
    VideoDecoderAdapter,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


class RealStage01VideoIndexWorker:
    worker_name = "real_stage01_video_index"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(self, decoder: VideoDecoderAdapter | None = None) -> None:
        self.decoder = decoder or OpenCvVideoDecoderAdapter()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        run = context.resolved_input.run
        video_path = Path(run.primary_video.source_uri)
        source_checksum = file_sha256(video_path)
        if source_checksum != run.primary_video.checksum:
            raise ValueError("LINEAGE_CONTENT_HASH_MISMATCH: source video checksum changed")

        metadata = self.decoder.inspect(video_path)
        use_metadata_index = int(metadata.frame_count or 0) > 1000 and hasattr(self.decoder, "iterate_frame_index_info")
        if use_metadata_index:
            frames = [asdict(frame) for frame in self.decoder.iterate_frame_index_info(video_path)]  # type: ignore[attr-defined]
            frame_access_mode = "source_video_metadata_index"
        else:
            frames = [asdict(frame) for frame in self.decoder.iterate_frame_info(video_path)]
            frame_access_mode = "source_video_decode"
        timestamps = [float(frame["timestamp_seconds"]) for frame in frames if frame["decode_status"] == "decoded"]
        vfr_status = _vfr_status(timestamps)
        payload = {
            "schema_name": "video_index_package",
            "schema_version": "1.0.0",
            "fixture_only": False,
            "execution_profile": context.execution_profile.value,
            "publication_eligible": True,
            "source_video": {
                "uri": run.primary_video.source_uri,
                "checksum": source_checksum,
                "media_type": run.primary_video.media_type,
                "size_bytes": run.primary_video.size_bytes,
            },
            "stream_metadata": asdict(metadata),
            "vfr_cfr_information": vfr_status,
            "frames": frames,
            "frame_access": {
                "mode": frame_access_mode,
                "decoder_adapter": self.decoder.adapter_name,
                "decoder_version": self.decoder.adapter_version,
                "frame_checksums_available": not use_metadata_index,
            },
        }
        package_path = context.workspace_capability.write_text(
            "outputs/video_index_package.json",
            json.dumps(payload, sort_keys=True),
        )
        manifest_path = context.workspace_capability.write_text(
            "outputs/frame_manifest.json",
            json.dumps(
                {
                    "schema_name": "ordered_frame_manifest",
                    "schema_version": "1.0.0",
                    "frame_count": len(frames),
                    "frames": frames,
                },
                sort_keys=True,
            ),
        )
        descriptors = (
            ArtifactDescriptor(
                relative_path=package_path.relative_to(context.workspace_capability.root_path).as_posix(),
                semantic_role="video_index_package",
                media_type="application/json",
                checksum=file_sha256(package_path),
                size_bytes=package_path.stat().st_size,
            ),
            ArtifactDescriptor(
                relative_path=manifest_path.relative_to(context.workspace_capability.root_path).as_posix(),
                semantic_role="frame_manifest",
                media_type="application/json",
                checksum=file_sha256(manifest_path),
                size_bytes=manifest_path.stat().st_size,
            ),
        )
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(
                {
                    "source_video_checksum": source_checksum,
                    "decoder_adapter": self.decoder.adapter_name,
                    "decoder_version": self.decoder.adapter_version,
                },
            ),
            input_identity_hashes=(source_checksum,),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
                "frame_count": len(frames),
                "decode_failures": sum(1 for frame in frames if frame["decode_status"] != "decoded"),
                "vfr_cfr_information": vfr_status,
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="video_index_package",
        )


def _vfr_status(timestamps: list[float]) -> dict[str, object]:
    if len(timestamps) < 3:
        return {"classification": "unknown", "forced_constant_rate": False}
    deltas = [round(timestamps[idx + 1] - timestamps[idx], 6) for idx in range(len(timestamps) - 1)]
    return {
        "classification": "constant_rate" if len(set(deltas)) == 1 else "variable_rate",
        "forced_constant_rate": False,
        "timestamp_deltas": deltas,
    }
