# AI use: code generation (for the declaration appendix)

Only prompts that produced code are listed, with what each produced.
Tool: Claude Opus 5.5 (claude.ai).

## 2026-12-07: supporting code and tests

Prompt (after sharing the project brief): asked Claude to generate supporting
code and unit tests, leaving the DFT matrix, cost/gradient functions and
optimiser as empty stubs for me to implement.

Produced (as now in the repo):
- `common.py`: `fft1c` as given in the brief, plus the matching `ifft1c`,
  `fft2c`, `ifft2c`; the brief's 1D test signal; `angio.mat` loading;
  `vec`/`unvec` reshaping; `matrix_op` (wraps a matrix as forward/adjoint functions)
- `test_recon.py`, `test_common.py`: property tests (agreement with the FFT,
  finite-difference gradient checks, monotone cost, recovery of the test signal)
- `report/main.tex`: section headings and declaration page only

## My own work

`recon.py` (DFT matrices, cost, Huber, gradients, optimisers), all experiment
scripts and plots, validation, interpretation and report text.

## Later code-generation prompts

-
