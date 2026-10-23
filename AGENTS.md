# Canonical Workspace

This repository is the canonical reconstruction workspace:

`D:\congviec\reconstruction_v2_stage10_clean`

All implementation, tests, configuration, and Stage 01-13 pipeline runs must
use this repository as their root. Resolve project paths from the repository
root; do not hard-code or write new outputs into
`D:\congviec\reconstruction_v2`.

The older `D:\congviec\reconstruction_v2` repository is reference-only. Do
not delete or modify it unless the user explicitly requests that operation.

The production entry point is:

`python run_pipeline.py --input-video <video> --output-root <output> --device cuda --assemble-stage13-dataset`

Production DECA assets default to `external\repos\deca` inside this repository.
Published package versions are immutable and must never be overwritten.
