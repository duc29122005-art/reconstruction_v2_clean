# Production V2 Architecture Design

Status: accepted design  
Date: 2026-07-14  
Source: `master_prompt_3d_face_emotion_pipeline_v2.md`

## 1. Objective and acceptance boundary

Build a modular, deterministic, GPU-first pipeline that turns classroom video
with small faces into traceable neutral, happy, and sad PNG samples at five
canonical views. Every stage runs independently and publishes an immutable,
versioned package. Execution success, quality approval, model publication, and
scientific utility are separate decisions.

The implementation proceeds in two tracks:

1. contract and control-plane correctness;
2. production model integration and visual/scientific validation.

Fixture success may establish `contract-ready` or `integration-ready`; it must
never be reported as production visual quality.

## 2. Assumptions and non-goals

- Baseline deployment is an offline Windows workstation with NVIDIA CUDA.
- Typical scale is hundreds to thousands of frames per identity/tracklet.
- Python and existing dependencies remain the baseline implementation stack.
- External models are integrated through validated adapters. Missing weights or
  runtimes fail explicitly; placeholders cannot be production-capable.
- Face data, previews, embeddings, landmarks, and derived biometric artifacts
  are governed data.
- Reconstruction need not be biometrically perfect, but pose, emotion, lineage,
  ownership, and uncertainty must be measurable.
- Stage 20 does not adapt the emotion classifier in the baseline contract. It is
  limited to adapters/heads owned by Stages 08-10.

## 3. Control plane

`classroom_face_pipeline/modular` is the only control plane. CLI and future APIs
are thin clients of `ControlPlaneApplicationService`.

### 3.0 Run-level external input boundary

The core pipeline has exactly one user-provided external input: an immutable
`RunDefinition.primary_video` containing source URI, SHA-256 checksum, media
type, and optional size. Video is run metadata, not a `DependencySpec`.

Stage 01 is the sole external-input boundary and declares
`accepts_primary_video=true`. It publishes `video_index_package`; Stages 02-17
receive only resolved, hash-verified PackageRef artifacts. They must never open
the original video through an independently supplied path. The default
`synthetic_png_generation` mode spans Stage 01 through Stage 17. Stages 18-20
are optional extensions and their real-data/training inputs are not part of the
core PNG-generation contract.

### 3.1 State machines

Execution status at stage and subject scope:

```text
pending | running | succeeded | failed | skipped
```

Quality gate status:

```text
not_evaluated | approved | review_required | rejected
```

An execution failure always has gate `not_evaluated`. A stage may be
`succeeded` with local identity failures when it finalized a valid package and
records `has_identity_failures=true`. Stage-level `failed` is reserved for
system errors that prevent valid package finalization.

Stage 16 sample decisions are business outputs:

```text
accepted | uncertain | rejected
```

They are not control-plane gates. Stage 19 scientific conclusions are likewise
separate:

```text
beneficial | neutral | harmful | inconclusive
```

### 3.2 Definitions and dependencies

`StageDefinition` is immutable, versioned, and hashed. It declares execution
mode (`per_identity`, `global`, or `map_reduce`), GPU policy, failure policy,
schemas, ownership rules, and structured `DependencySpec` entries.

A dependency specifies whether it is required, its supported schema range,
accepted gate statuses, artifact selector, and missing policy. Missing or
unapproved required dependencies skip the affected subject; corrupt resolved
inputs fail it. Optional evidence is used only when package, schema, hash, gate,
and governance checks pass.

### 3.3 Worker boundary

Workers receive only immutable `ResolvedArtifact` handles, normalized config,
`DeterministicContext`, allocated `DeviceContext`, and a restricted
`WorkspaceCapability`. They return a data-only `StageExecutionResult` with
produced artifact declarations, metrics, validation evidence, reason records,
checkpoint state, and a recommended gate.

Workers and adapters cannot choose versions, resolve dependencies, write state,
write gates, alter manifests, finalize packages, update registries, or write
outside their allocated workspace. Runtime validates paths against traversal,
absolute paths, symlink escape, and Windows junction escape.

### 3.4 Package lifecycle

```text
allocate vNNN.inprogress atomically
resolve immutable dependency references
validate schema, hashes, governance, and resources
snapshot config/model/code/schema/definition
execute isolated subjects
validate outputs and evaluate gates
freeze map snapshot when applicable
build artifact manifest and content hash
atomic rename to vNNN on the same volume
write terminal marker as the final package mutation
calculate archive hash
register immutable PackageRef
```

`content_hash` covers scientific content and lineage using canonical JSON,
relative POSIX paths, normalized Unicode/LF, stable traversal, and artifact
hashes. Logs, timestamps, active checkpoints, and temporary files are excluded.
`archive_hash` covers the complete finalized physical package and is stored in
the control-plane registry, not written back into the package.

Active attempts use leases with monotonic fencing tokens. Stale workers cannot
commit checkpoints or results. A finalized package that was not registered is
`finalized_unregistered` internal recovery state; reconciliation verifies it,
calculates the archive hash, and registers it without package mutation.

## 4. Contract framework

Every contract has a versioned envelope containing producer, immutable input
PackageRefs, subject, parent references, artifact descriptors, metrics, and
scientific provenance. Subject is general:

```json
{"type": "video|frame|detection|tracklet|identity|global", "key": "..."}
```

Spatial artifact descriptors include checksum, size, tensor shape/dtype, axis
semantics, coordinate system, units, and transform-chain reference. Pose uses a
single versioned descriptor across Stages 09-14, including handedness, rotation
order, angle units, sign conventions, and whether transforms represent head or
camera motion.

Schema ranges are checked before workers run. Explicit, versioned migrations
live in `ContractMigrationRegistry`; lossy migrations are never implicit.
Ownership validators use semantic roles and schema fields rather than file
names and enforce both required and forbidden outputs.

Reason records contain catalog version, stable code, namespace, scope, severity,
retry semantics, summary, artifact references, diagnostic reference, and causes.
Raw exceptions remain diagnostic-only. Scientific configuration changes always
create a new package version.

## 5. Stage ownership and data flow

### 5.1 Stages 01-07: source evidence

- Stage 01 owns video metadata, timebase, frame index/checksums, decode status,
  rotation/color space, and lazy access descriptors.
- Stage 02 owns detections, landmarks, confidence, raw crop references, and
  embedding validity. A detection is not an identity.
- Stage 03 owns version-local immutable track membership, aggregate embedding,
  merge/split evidence, ID-switch risk, and temporal span.
- Stage 04 owns face/context crops, masks, and invertible transforms. Optional
  masks do not fail an identity unless config marks them required.
- Stage 05 publishes hashed immutable `reconstruction_selection` and
  `context_selection` manifests with source checksums, metrics, rank, reasons,
  transforms, coverage, missing pose buckets, and selection confidence.
- Stage 06 publishes required original landmarks, visibility, motion/flow,
  head-pose evidence, confidence, and failure masks.
- Stage 07 requires CUDA when run but is optional to Stage 08. It publishes
  enhanced evidence availability (`accepted`, `rejected`, `unavailable`) per
  frame and region with drift evidence.

Original evidence always has priority. Enhanced evidence can supplement an
accepted frame/region but never replace or overwrite the original source.

### 5.2 Stages 08-12: reconstruction and rigging

- Stage 08 publishes only canonical shape coefficients, model/basis/topology
  descriptors and hashes, shape-only mesh, optional geometry priors,
  aggregation, agreement/availability, and geometry uncertainty. It cannot
  publish neutral or emotion semantics.
- Stage 09 consumes an immutable ordered frame manifest and publishes aligned
  expression, jaw/head pose, camera, confidence/failure sequences, temporal
  metrics, and pose convention. All tensors reference the same manifest hash
  and sequence length.
- Stage 10 publishes proposed refinement delta/expression, effective refined
  expression, rollback scope/mask, and regional confidence. Rollback is
  frame-level or declared parameter-group level and never mutates Stage 09.
- Stage 11 is the only producer of an approved neutral rig. It references Stage
  08 shape, selects traceable sequence candidates, aggregates neutral expression
  and jaw, records fallback, calibrated regional uncertainty, restrictions,
  validation evidence, and previews. It cannot re-estimate shape. Runtime writes
  its gate. Machine-readable degraded mode forbids `approved` but still permits
  `rejected`.
- Stage 12 publishes a zero-delta neutral preset referencing Stage 11 and
  rig-calibrated happy/sad deltas. Each preset has execution/validation status,
  enabled flag, reason codes, intensity range, and regional dependencies. The
  package may approve only when configurable minimum valid presets exist.

An override grants a scoped consumption capability and never changes the source
gate. Consuming review-required lineage marks the consumer degraded and prevents
automatic approval unless an explicit trust-recovery policy exists.

### 5.3 Stages 13-17: samples and dataset

- Stage 13 directly resolves Stage 11 neutral rig, Stage 12 presets, and Stage
  09 pose convention. It publishes exact canonical and separate augmentation
  renders with RGB, alpha, depth, normal, landmarks, visibility, explicit
  appearance source, and requested/analytic/independently measured pose.
- Stage 14 uses a versioned deterministic context cost function and complete
  candidate manifest. Modes are nearest pose, small warp, face-only fallback,
  or transparent fallback. Context mismatch is never hidden by forced compositing.
- Stage 15 resolves or fits a versioned camera profile at video/camera/domain
  scope, then maps ordered degradation operation graphs. Clean artifacts remain
  referenced and immutable. Semantic base keys and variant keys are distinct.
- Stage 16 evaluates immutable samples and lineage with versioned teacher/model
  evidence and sample-decision policy. Threshold-only reruns create a new stage
  version and may reuse fixed teacher outputs and metrics.
- Stage 17 maps accepted samples, quarantines uncertain samples by policy, and
  reduces a frozen map snapshot into deterministic identity/tracklet-family
  splits. Dataset and variant keys are unique; semantic base keys may repeat for
  valid variants, all of which remain in the same split. Leakage and
  near-duplicate checks are mandatory.

For every approved rig, the required 15 canonical PNGs must decode and meet
size/color, independently measured pose, emotion, alpha, geometry integrity,
lineage, preset, neutral-rig, and regional-restriction policies. Valid fallback
mode is allowed and recorded; dummy files never satisfy acceptance.

### 5.4 Stages 18-20: training, evaluation, adaptation

- Stage 18 separates the complete training run from the selected inference
  artifact. Its feature contract locks modalities, preprocessing, dimensions,
  sequence and missing-frame semantics, FLAME/pose versions, masks, and label
  ordering. Real train/validation/test manifests are independent and leakage
  checked; test is unavailable for checkpoint selection. Gate approval does not
  imply promotion. Publication eligibility is `eligible`, `research_only`, or
  `blocked`.
- Stage 19 never trains models implicitly. It consumes immutable Stage 18 runs
  under a preregistered evaluation protocol with fixed split hashes, seeds,
  metrics, confidence-interval method, repetitions, subgroup policies, and
  decision rules. Scientific conclusion is separate from package gate. Trusted
  and degraded lineage cohorts are reported separately.
- Stage 20 only adapts declared Stage 08-10 roles after versioned readiness
  evidence. Buffers encode governance, target provenance, confidence, split,
  priority, and sampling weight. Rejected rows are diagnostic by default.
  Adaptation declares new/replay ratios, trainable/frozen parameters,
  regularization, fixed regression suite, and rollback reference. It produces a
  candidate recommendation, never updates the registry itself.

The model registry lifecycle is independent:

```text
candidate -> validated -> promoted -> retired
```

Promotion and rollback are atomic audited control-plane actions. There is one
active champion per model role/domain/feature/label/major-compatibility scope.

## 6. Model adapters, resources, and determinism

Adapters declare name/version, model/checkpoint hashes, input/output schemas,
device and precision support, deterministic guarantee, VRAM/batch limits,
coordinate convention, and governance/license metadata. Their normalized output
is validated for dtype, shape, finite values, ranges, topology, sequence length,
coordinate system, confidence, and provenance before use.

Fixture adapters are marked `fixture_only` and `not_production_capable`; a
production config using one fails with `MODEL_FIXTURE_ADAPTER_FORBIDDEN`.

Resource scheduling belongs to the control plane. Workers receive allocated
device, precision, allocation ID, and VRAM budget and cannot silently change
device, model, batch semantics, precision, or modalities. Seeds are derived
stably from global seed, stage ID, and subject key, independent of worker order.

## 7. Governance, security, and previews

Preflight policies check consent, retention, purpose, export rights, preview
rights, and subject access before execution. Governance denial skips the subject
with `not_evaluated`. Retention expiry during execution invokes cleanup policy
and prevents normal finalization.

Preview generation, view, export, and retention are separately authorized.
Preview audits record actor, package hash, subject, action, timestamp, and
purpose. Preview data never enters operational telemetry.

Security tests cover malicious descriptors, traversal, checksum substitution,
schema spoofing, symlink/junction escape, stale fencing, unauthorized override
or promotion, secret leakage, consent, and retention. Worker subprocesses use
least filesystem privilege, timeouts, resource limits, and lease cancellation.

Consent revocation or deletion requests trace through dataset, buffer, training
run, and model lineage. Policy distinguishes artifact deletion, future training
exclusion, affected-model marking, promotion blocking, and required retraining.

## 8. Deployment and recovery

Baseline topology:

```text
Windows workstation
|- Control Plane Service + CLI/API
|- SQLite Registry (WAL, foreign keys, busy timeout, single logical writer)
|- Local immutable package store
|- GPU execution backend with worker subprocesses
`- Governance-protected preview store
```

Logical roots are separate: `workspaces/`, `packages/`, `previews/`, `registry/`,
`logs/`, and `model_store/`. Internal paths are relative POSIX paths. Workspace
and final package live on the same volume for atomic rename.

Registry tables cover runs, attempts, identity executions/gates, PackageRefs,
leases, audit, override capabilities, model entries, and transitions. Unique
constraints protect version allocation, paths, leases, PackageRefs, and one
champion per registry scope.

Recovery tests cover all transaction boundaries, especially renamed packages
without terminal markers, finalized-unregistered packages, duplicate
registration, and stale workers. Backup/restore covers registry, manifests,
model registry, and audit. Integrity scanning, orphan reconciliation, checkpoint
cleanup, and retention cleanup are operational requirements. Artifacts are
classified as authoritative, reproducible, cache, or temporary.

## 9. Observability and reports

Operational metrics (duration, queue, allocation, VRAM, retries, crashes,
leases, finalization, hashing) are separate from scientific metrics (detection,
tracking, uncertainty, stability, neutral support, preset validity, pose,
teacher agreement, compositing, acceptance). Telemetry excludes pixels,
thumbnails, embeddings, detailed landmarks, expression vectors, and personal
paths; it uses pseudonymous keys, buckets, aggregates, and reason codes.

Reports are generated only from manifests, metrics, reason/gate records,
lineage, and declared preview artifacts. Templates are versioned and never rerun
models or recompute scientific evidence.

## 10. Verification strategy

1. Unit and property-based tests for hashing, canonical paths, seeds, selectors,
   state invariants, policies, and immutability.
2. Positive and negative contract/ownership tests, including renamed forbidden
   semantic roles.
3. Adapter conformance tests using normalized, recorded, and live tiers.
4. Lifecycle integration and crash-recovery tests at every transaction boundary.
5. Backward-compatibility and explicit migration tests.
6. Live CUDA/checkpoint acceptance tests.
7. Visual and scientific validation for pose, emotion, facial integrity,
   context, utility, and versioned manual review rubric.

Windows junction security is an OS-dependent acceptance test: the rejection
implementation is present, but local execution may skip when the host cannot
create junctions. It must pass on a Windows CI/acceptance host with junction
creation permission before `production-validated` may be declared.

Core invariants include: approved implies succeeded; failed implies
not-evaluated; stable input/config/model/seed yields stable content hash; package
finalization forbids mutation; enumeration and worker order do not change hashes
or seeds.

## 11. Acceptance levels

`contract-ready` requires all StageDefinitions, schemas, ownership validators,
reason catalogs, policies, conventions, and unit/contract/migration tests.

`integration-ready` additionally requires independent Stage 01-20 fixture
lifecycle, dependency and identity isolation, map snapshot, override/audit,
atomic finalization, reconciliation, compatibility, and immutability tests.

`production-validated` requires real CUDA/models/video, small-face validation,
manual gates and governed previews, 15 validated PNGs per approved rig, measured
pose/emotion/context quality, complete lineage, leakage-free Stage 17, and locked
real-data Stage 18-19 evaluation.

Production validation publishes two independent outcomes:

```text
system_validation_status: passed | failed
synthetic_utility_status: beneficial | neutral | harmful | inconclusive
```

A correct system does not prove useful synthetic data. `harmful` blocks use in
production training; `neutral` requires an explicit utility policy.

Manual review uses a versioned rubric for identity/shape consistency, emotion,
mouth, eyes, brows, pose, silhouette, context/hairline, color, artifacts, and
overall usability, with pass/warning/fail/not-applicable plus reviewer audit.

## 12. Implementation milestones

1. Control plane foundation: definitions, PackageRef, SQLite registry,
   workspace, lease/fencing, hashing, state, finalization, reasons, service/CLI.
2. Contract framework: envelope, descriptors, schemas, ownership, coordinate
   conventions, migrations, and gate policies.
3. Fixture workers Stage 01-20, lifecycle, map-reduce, override, reconciliation,
   and reports. Exit target: `integration-ready`.
4. Real Stage 01-07 evidence pipeline.
5. Real Stage 08-12 reconstruction, neutral rig, and presets.
6. Real Stage 13-17 rendering, compositing, degradation, sample gate, dataset.
7. Stage 18-19 classifier and fixed real-data utility evaluation.
8. Stage 20 only after readiness policy passes.

## 13. Decision log

1. Upgrade the existing codebase incrementally; do not create a competing V2
   namespace.
2. Packages are immutable lineage units; workers never own lifecycle state.
3. Execution, gate, sample decision, scientific conclusion, publication
   eligibility, and registry lifecycle are distinct state machines.
4. Dependencies are resolved and authorized per subject using immutable hashes.
5. Overrides grant scoped capabilities and preserve degraded lineage.
6. Content and archive hashes have different purposes; finalization is atomic.
7. Checkpoints belong only to active attempts; fencing prevents stale commits.
8. Contracts include coordinate and model/topology semantics; migrations are
   explicit and versioned.
9. Ownership is enforced by semantic role, including forbidden outputs.
10. Original evidence outranks enhanced evidence, which is optional by region.
11. Stage 11 is the sole approved-neutral source; Stage 12 neutral is zero delta.
12. Requested, analytic, and measured pose are distinct.
13. Sample decisions and scientific conclusions never masquerade as gates.
14. Stage 19 evaluates immutable Stage 18 runs and never trains implicitly.
15. Stage 20 only recommends candidates and cannot promote models.
16. Fixture and GPU execution success do not establish visual or scientific
    quality.
17. Windows/SQLite workstation is the baseline, with abstractions retained for
    future distribution.
18. Governance and preview controls are enforced before processing and audited.
19. System validation and synthetic utility are reported independently.
20. Implementation follows milestones; Stage 20 is last.

## External Input Boundary

Core synthetic-generation pipeline có đúng một external data input:

- video lớp học

Stage 01 là stage duy nhất trực tiếp tiêu thụ external video input.

Stage 02–17 không nhận đường dẫn dữ liệu bên ngoài. Các stage này chỉ nhận
immutable PackageRef do control plane resolve từ các stage upstream.

Model checkpoints, FLAME assets, configs và policies là runtime resources,
không được coi là primary data input.

Stage 18–20 thuộc optional training/evaluation extension và có thể yêu cầu
real train/validation/test manifests ngoài video nguồn
