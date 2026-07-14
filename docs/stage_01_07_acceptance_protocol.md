# Stage 01-07 Evidence Pipeline Acceptance Protocol

Status: draft acceptance protocol  
Scope: Milestone 4.6  

## Purpose

This protocol validates the reconstruction-input evidence branch before Stage 08.
It does not validate FLAME/EMOCA reconstruction quality, neutral rig quality,
synthetic rendering quality, or classifier utility.

Pipeline range:

```text
01_video_index
→ 02_detection
→ 03_tracking
→ 04_context_crops
→ 05_quality_selection
→ 06_original_branch
→ 07_enhancement optional
```

## Acceptance status fields

Acceptance reports should keep these decisions separate:

```json
{
  "lifecycle_acceptance": "passed | failed",
  "model_execution_acceptance": "passed | failed | not_run",
  "evidence_quality_acceptance": "passed | warning | failed | not_run"
}
```

## Automated lifecycle acceptance

Default suite marker: none.

The automated suite uses deterministic non-fixture adapters and verifies:

- one external input: the run primary video;
- Stage 02-07 consume immutable PackageRefs;
- packages finalize with `SUCCESS`, `content_hash`, and `archive_hash`;
- Stage 06 consumes the frozen `reconstruction_selection_hash`;
- Stage 07 preserves the Stage 06 `ordered_frame_manifest_hash`;
- Stage 07 enhanced evidence never replaces Stage 06 original evidence;
- source-video, selection, and sequence tampering are detected;
- Stage 07 absence or unusable output does not block original-only Stage 08 resolution.

## Real GPU/model/video acceptance

Markers:

```bash
pytest -q -m real_gpu_acceptance
pytest -q -m real_video_acceptance
```

These tests are intentionally excluded from the default deterministic suite.
They require a governed acceptance video and approved preview access.

### Acceptance video requirements

The controlled video should include:

- at least two people;
- faces around 40-100 px, with the target case near 60 px;
- mild head motion;
- one crossing/occlusion segment;
- short blur segment;
- eye or mouth occlusion;
- exposure variation;
- a person leaving and re-entering;
- some frames without faces.

The video must have consent, retention, and preview policies recorded outside
the package payload. Do not commit raw crops, embeddings, or previews.

## Manual review rubric

Rubric version: `stage_01_07_manual_review_v1`

Each item is scored as `pass`, `warn`, `fail`, or `not_applicable`.

Detection:

- missed face;
- false detection;
- bbox alignment;
- small-face retention around 60 px.

Tracking:

- fragmentation;
- identity merge;
- ID switch;
- gap recovery;
- crossing ambiguity.

Crops:

- face alignment;
- hair/ear/neck/shoulder context support;
- padding mask correctness;
- transform round-trip sanity.

Original evidence:

- landmark stability;
- face/video coordinate round-trip;
- visibility behavior;
- regional confidence;
- temporal motion availability.

Enhancement:

- detail hallucination;
- landmark drift;
- flicker;
- region rejection;
- original fallback correctness.

## Acceptance report shape

Acceptance should be recorded as a separate report/package, not by mutating
Stage 01-07 packages:

```json
{
  "schema_name": "stage_01_07_acceptance_report",
  "schema_version": "1.0.0",
  "pipeline_range": ["01_video_index", "07_enhancement"],
  "source_video_checksum": "sha256:...",
  "package_refs": [],
  "model_resource_hashes": {},
  "execution_profile": "production",
  "cuda_environment": {},
  "stage_results": {},
  "identity_results": {},
  "manual_review_summary": {},
  "known_limitations": [],
  "lifecycle_acceptance": "passed",
  "model_execution_acceptance": "not_run",
  "evidence_quality_acceptance": "not_run"
}
```

## Non-goals

Milestone 4.6 does not implement or validate:

- FLAME shape fitting;
- EMOCA reconstruction;
- canonical shape packages;
- neutral rig construction;
- emotion presets;
- synthetic rendering;
- synthetic data classifier benefit.

