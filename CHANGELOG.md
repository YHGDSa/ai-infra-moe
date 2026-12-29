# Changelog

## 0.2.0

- Add native BF16 expert weight storage with FP32 activations and compute for Granite Triton.
- Add an opt-in loader, runner and CLI flag with FP32 expert storage and fill-on defaults.

## 0.1.0

- Add opt-in offline Granite FP32 generation via Triton StaticCache Eager and CUDA Graph.
- Add the fixed two-kernel BP1 decode GEMV, grouped projections and expert histogram.
- Add explicit Triton and deterministic runtime setup. Generation keeps fill-on and grouped Triton as defaults.
- Expose migration status separately from project evidence. The BF16 trajectory command reports `not_migrated`.
- Add Apache-2.0 licensing and CPU, packaging and manual CUDA CI jobs.

## 0.1.0a2

- Migrate the PyTorch CPU reference core and verify an offline wheel in fresh environments.
- Separate historical validation from package implementation and expose bounded archive failure exit codes.
