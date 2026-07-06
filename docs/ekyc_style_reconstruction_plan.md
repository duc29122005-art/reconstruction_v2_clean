# eKYC-style Multi-observation Reconstruction Plan

Status: implementation plan, created before code changes after the current baseline was pushed to GitHub.

## Goal

Rebuild the reconstruction unit from "one selected face sequence" into "one identity with many observations". The input is unconstrained video, not clean eKYC capture: many people, tiny faces around 60x60 px, blur, occlusion, changing viewpoints, and discontinuous appearances.

## Non-goals

- Do not assume high-resolution frontal face video.
- Do not reconstruct final geometry independently from each frame.
- Do not treat generative face restoration as ground-truth geometry.
- Do not hard-code DUSt3R, FLAME, MICA, DECA, 3DDFA, or MediaPipe into `main.py`.

## Phase 1 - Data Model Foundation

1. Add a `FaceObservation` data model that keeps all reconstruction-relevant metadata per detected face:
   frame index, timestamp, source, bbox, crop, aligned crop, landmarks, embedding, pose, quality, detection score, crop size, region ID, and provenance.
2. Add an `IdentityTrack` model that stores all observations for one identity and aggregates quality, pose coverage, embedding centroid, and completeness metadata.
3. Add an `IdentityObservationStore` to manage many identities in one video.

## Phase 2 - Multi-identity Association

1. Replace single largest-face tracking with a multi-identity association layer.
2. Match detections by embedding similarity, temporal proximity, bbox IoU/motion, source camera, and optional region constraints.
3. Avoid aggressive reference drift for tiny faces by using slow centroid updates and outlier rejection.
4. Preserve every candidate observation with rejection/quality metadata for audit.

## Phase 3 - Coverage-aware Selection

1. Replace yaw-only selection with per-identity coverage-aware selection.
2. Score frames by sharpness, face size, detection score, landmark stability, illumination proxy, pose, occlusion proxy, and near-duplicate distance.
3. Select keyframes to cover semantic regions:
   frontal/nose, left cheek, right cheek, chin/mouth, forehead/upper face, and profile-side evidence.
4. Keep aligned crops for texture and landmarks, but keep projective ROI crops and transforms for geometry.

## Phase 4 - Persistent Geometry Fusion State

1. Add a per-identity geometry state over a stable template topology.
2. Store per-vertex position, normal, confidence, variance, visibility count, last update frame, source observation list, and semantic region.
3. Convert each frame's observed geometry into canonical neutral space before updating identity geometry.
4. Update vertices with robust confidence-weighted residuals, mostly along the vertex normal and weakly along tangent directions.
5. Reject updates by occlusion, poor view angle, high residual, temporal inconsistency, or neighborhood disagreement.

## Phase 5 - Backend Adapters

1. Keep DUSt3R as geometry/depth/camera prior, not final topology.
2. Add a backend interface for future MASt3R/VGGT without changing the identity pipeline.
3. Add a face-model interface for future FLAME/MICA/DECA/EMOCA/3DDFA/MediaPipe backends.
4. Keep the current analytic template as a fallback backend.

### Phase 5 implementation note - MICA adapter

Status: adapter foundation added.

- `face_template/mica_adapter.py` wraps the official external MICA repository
  instead of vendoring or rewriting MICA.
- `face_model.backend: mica` lets `TemplateFusionPostProcessor` request a MICA
  neutral identity template before DUSt3R residual fusion.
- Required external assets remain explicit: local `Zielon/MICA` clone,
  `mica.tar`, and FLAME2020 files.
- The adapter aggregates multiple MICA mesh outputs by vertex-wise median, then
  returns a `CanonicalFaceTemplate` so the rest of the pipeline stays unchanged.
- This is not yet full eKYC-style reconstruction. The next step is to run MICA
  on coverage-selected observations per identity and carry region-level
  confidence into the final quality report.

## Phase 6 - Quality Report

1. Report observed-vs-template-prior coverage per identity.
2. Report coverage per semantic region.
3. Report confidence, variance, pose coverage, texture coverage, and reconstruction readiness.
4. Make output explicit when regions are template-filled rather than observed.

## Initial Implementation Scope

The first implementation pass should be intentionally conservative:

1. Add the data models and store.
2. Add a coverage-aware selector that can operate on observations without replacing the current CLI path yet.
3. Add a persistent template geometry state abstraction.
4. Add focused unit tests for association, selection, and fusion-state updates.
5. Document the new modules in `README.md` and `CLAUDE.md`.
