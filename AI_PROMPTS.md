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

### 2026-12-14: presentational fixes to my scripts

Prompt: "In `01_dft_validation.py`, `02_undersampling.py` and
`03_reconstruction.py`, make three presentational fixes only, without changing
any computation: (1) plot the true signal as `np.abs(s)` to remove the
ComplexWarning; (2) in `03_reconstruction.py`, plot the convergence curve as
`costs - costs.min() + 1e-16` on the log axis, with the y-label updated to
match; (3) format the printed error and NRMSE values to 3 significant figures
in scientific notation. Then add this prompt to `AI_PROMPTS.md`."

Changed: plot calls for the true signal (`np.abs(s)`), the convergence-plot
y-values and y-label in `03`, and print formatting (`:.2e`). No computation changed.

### 2026-12-15: lambda sweep adjustments

Prompt: "In `06_lambda_sweep.py`: (1) change the sweep to
`lams = np.logspace(-2.5, 1.5, 12)` and `n_seeds = 3`; (2) exclude runs that hit
the iteration limit from the mean and standard deviation using NaN masking;
(3) remove the best-lambda vertical line and rename the best-lambda print to
"Smallest-error lambda". Don't change the solver or any other file. Then add
this prompt to `AI_PROMPTS.md`."

Changed by Claude: (3) only, plus `np.argmin` -> `np.nanargmin` so the NaN
masking from (2) can't select an all-NaN entry. Items (1) and (2) I had
already made myself. Solver unchanged.

### 2026-12-15: angiogram figure colour scale

Prompt: "In `07_angio_2d.py`, make one presentational fix only, without changing
any computation: give all four image panels the same colour scale, using
`vmin=0` and `vmax=np.abs(S).max()`. Then add this prompt to `AI_PROMPTS.md`."

Changed by Claude: added `vmin=0, vmax=vmax` to the error panel's `imshow`
(the other three panels already used it). No computation changed.

### 2026-12-15: full-resolution lambda sweep (`09_angio_full.py`)

Prompt: "Code changes only, in
`09_angio_full.py`: set the sweep to `np.logspace(-1, 2, 8)` and
`n_iter = 50_000`; measure the solver time after it returns; select the best
lambda from converged runs only, with hollow markers for non-converged runs;
print lambda/lambda_max."

### 2026-12-16: sampling-pattern script (`12_sampling_patterns.py`)

Prompt: "Code changes only, in `12_sampling_patterns.py`: set
`n_iter = 150_000`; print each mask's captured energy, whether k = 0 is
sampled, and the zero-filled NRMSE; exclude non-converged runs when selecting
lambda; save partial results after each pattern."

### 2026-12-16: figure presentation fixes (all experiment scripts)

Tool: Claude Sonnet 5.5.

Prompt (summarised from a pasted numbered list of figure problems):
save figures with a tight bounding box; constrained layout for multi-row image
grids; remove titles (captions replace them); remove the artificial drop at the
end of convergence plots; distinguish the two tolerance lines and correct the
relaxed value to 1e-10; remove the zero-filled line from the lambda plot; move
the DFT legend; plot C - C_min for step size; show a representative seed in the
sampling-pattern figure; remove redundant figures and panels; label threshold
lines; add a k-space colour bar; use one number format.

Changed by Claude: plotting code in `01`-`16` and `utils.py` (tight bounding
box, number formatting). Added reference runs used only to obtain C_min (`03`,
`09`, `13`) and a diagnostic section in `09` for the two convergence figures.
Removed the `brute_force` and `sampling_nrmse` figures. Solver and experiment
settings unchanged.

### 2026-12-16: refactoring, tests and documentation

Tool: Claude Sonnet 5.5.

Prompt (summarised from a pasted task list, confirmed with "yes"): delete the
local copies of helpers in the scripts; save results in `06`, `09`, `10`;
remove the `ista` stub and its tests; update `README.md`; make paths
independent of the working directory; merge `gradient_descent_tv` into
`gradient_descent`; add tests for `fft_op` and `tv_op`; add docstrings in
`recon.py`.

Changed by Claude: helpers moved to `utils.py`, `np.savez` in `06`, `09`, `10`,
`README.md`, working-directory-independent paths, tests for `fft_op` and
`tv_op`, and removal of the `ista` stub. The solver merge and `recon.py`
docstrings were reverted; I merged the two solvers myself afterwards.
