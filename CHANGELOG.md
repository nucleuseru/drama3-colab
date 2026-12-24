# Changelog

All notable changes to `drama3-colab` will be documented in this file.

## [0.1.0] - 2026-12-24

### Added
- Local `drama3` CLI offloading Fish Audio Drama 3 GPU inference to Google Colab GPUs (`L4` default; supports `T4`, `A100`, `H100`, `G4`) via `google-colab-cli`.
- Automated Colab bootstrap using prebuilt `audio.cpp` CUDA binaries (`sm_75..sm_90`) with SHA-256 verification and automatic CUDA 12 runtime library resolution.
- Full Fish Audio Drama 3 command suite:
  - `up`, `down`, `status`, `logs`, `doctor`, `models`, `syntax`, `config`, `proxy`
  - `speak`, `clone`, `dialogue` (up to 16 speakers), `edit`, `revise`, `continue`, `batch`
  - `voice` (local reusable 10-codebook VQ voice profiles), `take` (local acoustic-token history), `lora` (tower adapter upload & switching)
- Unit and mocked end-to-end CLI test suite (`pytest`).
