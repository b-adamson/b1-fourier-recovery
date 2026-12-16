# B1 mini-project: signal recovery from undersampled Fourier components

Deadline: Wednesday noon, Week 1 Hilary Term, via Inspera (4 pages + AI declaration page).

## Who wrote what

| File | Author |
|---|---|
| `common.py` | AI-assisted (declared): brief's fft1c, test signal, data loading, reshaping, matrix wrapper |
| `test_recon.py`, `test_common.py` | AI-assisted (declared): property tests only, no implementation |
| `recon.py` | me (solver merge written by me, using the interface from an AI version I reverted; declared) |
| `utils.py` | my metrics and sampling masks; AI added figure settings, number formatting and paths (declared) |
| experiment scripts | me; AI made presentation fixes and refactoring (declared, see `../AI_PROMPTS.md`) |

## Layout

| File | Contents |
|---|---|
| `recon.py` | DFT matrices, cost, Huber smoothing, gradient descent, FFT and total-variation operators |
| `utils.py` | NRMSE, SSIM, sampling masks, output folders, figure settings |
| `01`-`05` | DFT validation, undersampling, reconstruction, BFGS comparison, Huber parameter |
| `06`-`09` | lambda sweep, 2D angiogram, FFT operator, full-resolution angiogram |
| `10`-`11` | noise, 1D and 2D |
| `12`, `14`, `15` | sampling patterns, SSIM, undersampling factor |
| `13`, `16` | step size, total variation |

Figures are written to `../report/figs` and saved results to `../report/data`,
whichever folder a script is run from. `14` reads the results saved by `12`.
The sweeps in `09`, `10`, `12` and `15` take several minutes or more.

## Setup (Windows)

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -v
.venv\Scripts\python 01_dft_validation.py
```
